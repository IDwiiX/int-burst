/* -*- P4_16 -*- */
// IPv4 forwarding plus INT hop insertion for UDP probes (dport 5000).
// Probe payload on the wire:
//   int_shim {count, rsvd} | probe {seq} | hop[count] (newest first) | rest
#include <core.p4>
#include <v1model.p4>

#define MAX_HOPS 4

const bit<16> TYPE_IPV4 = 0x0800;
const bit<8>  PROTO_UDP = 17;
const bit<16> INT_PORT  = 5000;
const bit<16> HOP_BYTES = 16;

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
    bit<16> rsvd;
}

header probe_t {
    bit<32> seq;
}

header hop_t {
    bit<32> swid;
    bit<32> qdepth;     // deq_qdepth, packets
    bit<32> qtime;      // deq_timedelta, us
    bit<32> egress_ts;  // egress_global_timestamp[31:0], us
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

    state parse_int {
        packet.extract(hdr.int_shim);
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

    apply {
        if (hdr.ipv4.isValid()) {
            ipv4_lpm.apply();
        }
    }
}

control MyEgress(inout headers hdr,
                 inout metadata meta,
                 inout standard_metadata_t standard_metadata) {

    // swid comes from the control plane as this table's default action.
    action add_hop(bit<32> swid) {
        hdr.hops.push_front(1);
        hdr.hops[0].setValid();
        hdr.hops[0].swid = swid;
        hdr.hops[0].qdepth = (bit<32>)standard_metadata.deq_qdepth;
        hdr.hops[0].qtime = standard_metadata.deq_timedelta;
        hdr.hops[0].egress_ts = (bit<32>)standard_metadata.egress_global_timestamp;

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
        if (hdr.int_shim.isValid() && hdr.int_shim.count < MAX_HOPS) {
            swid.apply();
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
