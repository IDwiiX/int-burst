// SPDX-License-Identifier: GPL-2.0
/* INT sink on h2: turn each probe's hop stack into ring-buffer records. */
#include <linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/in.h>
#include <linux/ip.h>
#include <linux/udp.h>
#include <bpf/bpf_endian.h>
#include <bpf/bpf_helpers.h>

#include "int_sink.h"

/* Wire format written by p4/int_burst.p4, all fields big-endian. */
struct int_shim {
	__be16 count;
	__be16 rsvd;
};

struct int_probe {
	__be32 seq;
};

struct int_hop {
	__be32 swid;
	__be32 qdepth;
	__be32 qtime;
	__be32 egress_ts;
};

/* Set by the collector before load. 1 = let INT packets reach the stack. */
const volatile __u8 pass_int = 0;

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 1 << 22);
} events SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, CNT_MAX);
	__type(key, __u32);
	__type(value, __u64);
} counters SEC(".maps");

static __always_inline void inc(__u32 idx)
{
	__u64 *v = bpf_map_lookup_elem(&counters, &idx);

	if (v)
		(*v)++;
}

SEC("xdp")
int int_sink(struct xdp_md *ctx)
{
	void *data = (void *)(long)ctx->data;
	void *data_end = (void *)(long)ctx->data_end;
	struct ethhdr *eth = data;
	struct iphdr *ip;
	struct udphdr *udp;
	struct int_shim *shim;
	struct int_probe *probe;
	struct int_hop *hop;
	__u32 ihl, count, seq, i;
	__u64 now;

	inc(CNT_PKTS);

	if ((void *)(eth + 1) > data_end || eth->h_proto != bpf_htons(ETH_P_IP))
		return XDP_PASS;

	ip = (void *)(eth + 1);
	if ((void *)(ip + 1) > data_end || ip->protocol != IPPROTO_UDP)
		return XDP_PASS;
	ihl = ip->ihl * 4;
	if (ihl < sizeof(*ip))
		return XDP_PASS;

	udp = (void *)ip + ihl;
	if ((void *)(udp + 1) > data_end || udp->dest != bpf_htons(INT_PORT))
		return XDP_PASS;

	shim = (void *)(udp + 1);
	probe = (void *)(shim + 1);
	if ((void *)(probe + 1) > data_end)
		return XDP_PASS;

	inc(CNT_INT_PKTS);
	count = bpf_ntohs(shim->count);
	seq = bpf_ntohl(probe->seq);
	now = bpf_ktime_get_ns();
	hop = (void *)(probe + 1);

	/* Switches push_front their hop, so the wire order is newest first:
	 * hop[0] is the last switch. hop_index flips it back to path order. */
	for (i = 0; i < MAX_HOPS; i++) {
		struct hop_rec *r;

		if (i >= count || (void *)(hop + i + 1) > data_end)
			break;

		r = bpf_ringbuf_reserve(&events, sizeof(*r), 0);
		if (!r) {
			inc(CNT_RB_FAIL);
			continue;
		}
		r->ktime_ns = now;
		r->seq = seq;
		r->hop_index = count - 1 - i;
		r->swid = bpf_ntohl(hop[i].swid);
		r->qdepth = bpf_ntohl(hop[i].qdepth);
		r->qtime_us = bpf_ntohl(hop[i].qtime);
		r->egress_ts_us = bpf_ntohl(hop[i].egress_ts);
		bpf_ringbuf_submit(r, 0);
		inc(CNT_RECORDS);
	}

	return pass_int ? XDP_PASS : XDP_DROP;
}

char LICENSE[] SEC("license") = "GPL";
