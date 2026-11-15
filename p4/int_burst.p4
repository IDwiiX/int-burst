/* -*- P4_16 -*- */
// IPv4 forwarding plus INT hop insertion for UDP probes (dport 5000).
// Probe payload on the wire, version 2 (SPEC.md, "Wire format v2"):
//   int_shim {count, version = 2} | probe {seq, send_ns} | hop[count] (newest first) | rest
// A hop carries the probe's own queueing data and two things the probe did
// not experience itself: arr_cnt, the non-probe packets that entered ingress
// toward its egress port (read at the probe's ingress), and the queueing data
// of the last non-probe packet that left that port (read at its egress).
// Probes of any other version (0 = Milestones 1-3) are forwarded untouched.
// With --priority-queues 2 and register probe_prio = 1, probes take queue 1,
// which is served before queue 0; probe_prio = 0 (the default) is plain FIFO.
#include <core.p4>
#include <v1model.p4>

#define MAX_HOPS 4

const bit<16> TYPE_IPV4 = 0x0800;
const bit<8>  PROTO_UDP = 17;
const bit<16> INT_PORT  = 5000;
const bit<16> INT_VERSION = 2;
const bit<16> HOP_BYTES = 32;
const bit<32> PORTS     = 512;     // per-port registers, indexed by egress port

typedef bit<9>  egressSpec_t;
typedef bit<48> macAddr_t;
typedef bit<32> ip4Addr_t;

header ethernet_t {
    macAddr_t dstAddr;
    macAddr_t srcAddr;
    bit<16>   etherType;
}

header ipv4_t {
    bit<4>    version;
    bit<4>    ihl;
    bit<8>    diffserv;
    bit<16>   totalLen;
    bit<16>   identification;
    bit<3>    flags;
    bit<13>   fragOffset;
    bit<8>    ttl;
    bit<8>    protocol;
    bit<16>   hdrChecksum;
    ip4Addr_t srcAddr;
    ip4Addr_t dstAddr;
}

header udp_t {
    bit<16> srcPort;
    bit<16> dstPort;
    bit<16> length;
    bit<16> checksum;
}

header int_shim_t {
    bit<16> count;
    bit<16> version;
}

header probe_t {
    bit<32> seq;
    bit<64> send_ns;    // sender CLOCK_MONOTONIC, ns
}

// 32 bytes. "own" = of this probe; "last_data" = of the last non-probe packet
// that left the same egress port.
header hop_t {
    bit<8>  swid;
    bit<8>  flags;             // bit 0: own queue (1 = priority queue)
    bit<16> qdepth;            // own deq_qdepth, packets
    bit<32> qtime;             // own deq_timedelta, us
    bit<32> egress_ts;         // own egress_global_timestamp[31:0], us
    bit<32> ingress_ts;        // own ingress_global_timestamp[31:0], us
    bit<32> arr_cnt;           // non-probe arrivals toward the egress port
    bit<16> last_data_qdepth;  // deq_qdepth, packets
    bit<16> spare;
    bit<32> last_data_qtime;   // deq_timedelta, us
    bit<32> last_data_ts;      // egress_global_timestamp[31:0], us
}

struct headers {
    ethernet_t      ethernet;
    ipv4_t          ipv4;
    udp_t           udp;
    int_shim_t      int_shim;
    probe_t         probe;
    hop_t[MAX_HOPS] hops;
}

struct metadata {
    bit<16> remaining;
    bit<32> arr_cnt;     // read at ingress, written into the hop at egress
    bit<32> ingress_ts;
}

parser MyParser(packet_in packet,
                out headers hdr,
                inout metadata meta,
                inout standard_metadata_t standard_metadata) {

    state start {
        packet.extract(hdr.ethernet);
        transition select(hdr.ethernet.etherType) {
            TYPE_IPV4: parse_ipv4;
            default: accept;
        }
    }

    // No IPv4 options on this network, so UDP follows a 20-byte header.
    // Packets with options are forwarded but never get INT.
    state parse_ipv4 {
        packet.extract(hdr.ipv4);
        transition select(hdr.ipv4.ihl, hdr.ipv4.protocol) {
            (5, PROTO_UDP): parse_udp;
            default: accept;
        }
    }

    state parse_udp {
        packet.extract(hdr.udp);
        transition select(hdr.udp.dstPort) {
            INT_PORT: parse_int;
            default: accept;
        }
    }

    // Every UDP packet to INT_PORT is a probe (hdr.int_shim valid); only
    // version 2 has a layout this program can extend (hdr.probe valid).
    state parse_int {
        packet.extract(hdr.int_shim);
        transition select(hdr.int_shim.version) {
            INT_VERSION: parse_probe;
            default: accept;
        }
    }

    state parse_probe {
        packet.extract(hdr.probe);
        meta.remaining = hdr.int_shim.count;
        transition select(meta.remaining) {
            0: accept;
            default: parse_hop;
        }
    }

    // Extract the hops already on the packet so the deparser re-emits them
    // behind the new one. A count above MAX_HOPS overflows the stack; the
    // parser error is ignored by v1model and egress stops adding hops.
    state parse_hop {
        packet.extract(hdr.hops.next);
        meta.remaining = meta.remaining - 1;
        transition select(meta.remaining) {
            0: accept;
            default: parse_hop;
        }
    }
}

control MyVerifyChecksum(inout headers hdr, inout metadata meta) {
    apply { }
}

control MyIngress(inout headers hdr,
                  inout metadata meta,
                  inout standard_metadata_t standard_metadata) {

    action drop() {
        mark_to_drop(standard_metadata);
    }

    action ipv4_forward(macAddr_t dstAddr, egressSpec_t port) {
        standard_metadata.egress_spec = port;
        hdr.ethernet.srcAddr = hdr.ethernet.dstAddr;
        hdr.ethernet.dstAddr = dstAddr;
        hdr.ipv4.ttl = hdr.ipv4.ttl - 1;
    }

    table ipv4_lpm {
        key = {
            hdr.ipv4.dstAddr: lpm;
        }
        actions = {
            ipv4_forward;
            drop;
            NoAction;
        }
        size = 1024;
        default_action = drop();
    }

    // Arrival-side sensing. Counters wrap at 2^32; the analysis takes differences.
    register<bit<32>>(PORTS) arr_cnt;     // non-probe packets toward each egress port
    register<bit<32>>(PORTS) probe_in;    // probes toward each egress port
    register<bit<8>>(1) probe_prio;       // 0 = FIFO, 1 = probes in priority queue 1

    action count_data() {
        bit<32> n;
        arr_cnt.read(n, (bit<32>)standard_metadata.egress_spec);
        arr_cnt.write((bit<32>)standard_metadata.egress_spec, n + 1);
    }

    action sense_arrivals() {
        bit<32> n;
        bit<8> prio;
        arr_cnt.read(meta.arr_cnt, (bit<32>)standard_metadata.egress_spec);
        meta.ingress_ts = (bit<32>)standard_metadata.ingress_global_timestamp;
        probe_in.read(n, (bit<32>)standard_metadata.egress_spec);
        probe_in.write((bit<32>)standard_metadata.egress_spec, n + 1);
        probe_prio.read(prio, 0);
        standard_metadata.priority = (bit<3>)(prio & 1);
    }

    apply {
        if (hdr.ipv4.isValid()) {
            switch (ipv4_lpm.apply().action_run) {
                ipv4_forward: {
                    if (hdr.int_shim.isValid()) {
                        sense_arrivals();
                    } else {
                        count_data();
                    }
                }
            }
        }
    }
}

control MyEgress(inout headers hdr,
                 inout metadata meta,
                 inout standard_metadata_t standard_metadata) {

    // Queue-side sensing: what the last non-probe packet out of each port saw.
    register<bit<32>>(PORTS) last_data_qdepth;
    register<bit<32>>(PORTS) last_data_qtime;
    register<bit<32>>(PORTS) last_data_ts;
    register<bit<32>>(PORTS) data_out;    // non-probe packets dequeued per port
    register<bit<32>>(PORTS) probe_out;   // probes dequeued per port
    // Per port, arr_cnt - data_out and probe_in - probe_out are the packets
    // dropped by a full queue once the queues are empty.

    action note_data() {
        bit<32> n;
        last_data_qdepth.write((bit<32>)standard_metadata.egress_port,
                               (bit<32>)standard_metadata.deq_qdepth);
        last_data_qtime.write((bit<32>)standard_metadata.egress_port,
                              standard_metadata.deq_timedelta);
        last_data_ts.write((bit<32>)standard_metadata.egress_port,
                           (bit<32>)standard_metadata.egress_global_timestamp);
        data_out.read(n, (bit<32>)standard_metadata.egress_port);
        data_out.write((bit<32>)standard_metadata.egress_port, n + 1);
    }

    action count_probe() {
        bit<32> n;
        probe_out.read(n, (bit<32>)standard_metadata.egress_port);
        probe_out.write((bit<32>)standard_metadata.egress_port, n + 1);
    }

    // swid comes from the control plane as this table's default action.
    // Depths are bit<19> in BMv2; the 16-bit fields saturate.
    action add_hop(bit<32> swid) {
        bit<32> d;
        last_data_qdepth.read(d, (bit<32>)standard_metadata.egress_port);
        hdr.hops.push_front(1);
        hdr.hops[0].setValid();
        hdr.hops[0].swid = (bit<8>)swid;
        hdr.hops[0].flags = (bit<8>)standard_metadata.priority;
        hdr.hops[0].qdepth = standard_metadata.deq_qdepth > 65535
            ? 16w65535 : (bit<16>)standard_metadata.deq_qdepth;
        hdr.hops[0].qtime = standard_metadata.deq_timedelta;
        hdr.hops[0].egress_ts = (bit<32>)standard_metadata.egress_global_timestamp;
        hdr.hops[0].ingress_ts = meta.ingress_ts;
        hdr.hops[0].arr_cnt = meta.arr_cnt;
        hdr.hops[0].last_data_qdepth = d > 65535 ? 16w65535 : (bit<16>)d;
        hdr.hops[0].spare = 0;
        last_data_qtime.read(hdr.hops[0].last_data_qtime,
                             (bit<32>)standard_metadata.egress_port);
        last_data_ts.read(hdr.hops[0].last_data_ts,
                          (bit<32>)standard_metadata.egress_port);

        hdr.int_shim.count = hdr.int_shim.count + 1;
        hdr.ipv4.totalLen = hdr.ipv4.totalLen + HOP_BYTES;
        hdr.udp.length = hdr.udp.length + HOP_BYTES;
        // Recomputing the UDP checksum over the payload is not worth it here;
        // 0 means "no checksum" for UDP over IPv4.
        hdr.udp.checksum = 0;
    }

    table swid {
        actions = {
            add_hop;
            NoAction;
        }
        default_action = NoAction();
    }

    apply {
        if (hdr.int_shim.isValid()) {
            count_probe();
            if (hdr.probe.isValid() && hdr.int_shim.count < MAX_HOPS) {
                swid.apply();
            }
        } else if (hdr.ipv4.isValid()) {
            note_data();
        }
    }
}

control MyComputeChecksum(inout headers hdr, inout metadata meta) {
    apply {
        update_checksum(
            hdr.ipv4.isValid(),
            { hdr.ipv4.version,
              hdr.ipv4.ihl,
              hdr.ipv4.diffserv,
              hdr.ipv4.totalLen,
              hdr.ipv4.identification,
              hdr.ipv4.flags,
              hdr.ipv4.fragOffset,
              hdr.ipv4.ttl,
              hdr.ipv4.protocol,
              hdr.ipv4.srcAddr,
              hdr.ipv4.dstAddr },
            hdr.ipv4.hdrChecksum,
            HashAlgorithm.csum16);
    }
}

control MyDeparser(packet_out packet, in headers hdr) {
    apply {
        packet.emit(hdr.ethernet);
        packet.emit(hdr.ipv4);
        packet.emit(hdr.udp);
        packet.emit(hdr.int_shim);
        packet.emit(hdr.probe);
        packet.emit(hdr.hops);
    }
}

V1Switch(
    MyParser(),
    MyVerifyChecksum(),
    MyIngress(),
    MyEgress(),
    MyComputeChecksum(),
    MyDeparser()
) main;
