// SPDX-License-Identifier: GPL-2.0
/* INT sink on h2: turn each probe's hop stack into ring-buffer records.
 * Parses both probe formats (int_sink.h): v1 from Milestones 1-3 and v2. */
#include <linux/bpf.h>
#include <linux/if_ether.h>
#include <linux/in.h>
#include <linux/ip.h>
#include <linux/udp.h>
#include <bpf/bpf_endian.h>
#include <bpf/bpf_helpers.h>

#include "int_sink.h"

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
	__u32 ihl, count, version, i;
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
	if ((void *)(shim + 1) > data_end)
		return XDP_PASS;
	count = bpf_ntohs(shim->count);
	version = bpf_ntohs(shim->version);
	now = bpf_ktime_get_ns();

	/* Switches push_front their hop, so the wire order is newest first:
	 * hop[0] is the last switch. hop_index flips it back to path order.
	 * The two formats differ in the probe header and the hop size, so each
	 * has its own loop with constant sizes for the verifier. */
	if (version == INT_V2) {
		struct int_probe_v2 *probe = (void *)(shim + 1);
		struct int_hop_v2 *hop = (void *)(probe + 1);
		__u64 send_ns;
		__u32 seq;

		if ((void *)(probe + 1) > data_end)
			return XDP_PASS;
		inc(CNT_INT_PKTS);
		seq = bpf_ntohl(probe->seq);
		send_ns = bpf_be64_to_cpu(probe->send_ns);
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
			r->send_ns = send_ns;
			r->seq = seq;
			r->hop_index = count - 1 - i;
			r->swid = hop[i].swid;
			r->qdepth = bpf_ntohs(hop[i].qdepth);
			r->qtime_us = bpf_ntohl(hop[i].qtime);
			r->egress_ts_us = bpf_ntohl(hop[i].egress_ts);
			r->ingress_ts_us = bpf_ntohl(hop[i].ingress_ts);
			r->arr_cnt = bpf_ntohl(hop[i].arr_cnt);
			r->last_data_qdepth = bpf_ntohs(hop[i].last_data_qdepth);
			r->last_data_qtime_us = bpf_ntohl(hop[i].last_data_qtime);
			r->last_data_ts_us = bpf_ntohl(hop[i].last_data_ts);
			r->version = INT_V2;
			r->flags = hop[i].flags;
			r->arr_since = bpf_ntohs(hop[i].arr_since);
			bpf_ringbuf_submit(r, 0);
			inc(CNT_RECORDS);
		}
	} else if (version == INT_V1) {
		struct int_probe_v1 *probe = (void *)(shim + 1);
		struct int_hop_v1 *hop = (void *)(probe + 1);
		__u32 seq;

		if ((void *)(probe + 1) > data_end)
			return XDP_PASS;
		inc(CNT_INT_PKTS);
		seq = bpf_ntohl(probe->seq);
		for (i = 0; i < MAX_HOPS; i++) {
			struct hop_rec *r;

			if (i >= count || (void *)(hop + i + 1) > data_end)
				break;
			r = bpf_ringbuf_reserve(&events, sizeof(*r), 0);
			if (!r) {
				inc(CNT_RB_FAIL);
				continue;
			}
			__builtin_memset(r, 0, sizeof(*r));
			r->ktime_ns = now;
			r->seq = seq;
			r->hop_index = count - 1 - i;
			r->swid = bpf_ntohl(hop[i].swid);
			r->qdepth = bpf_ntohl(hop[i].qdepth);
			r->qtime_us = bpf_ntohl(hop[i].qtime);
			r->egress_ts_us = bpf_ntohl(hop[i].egress_ts);
			r->version = INT_V1;
			bpf_ringbuf_submit(r, 0);
			inc(CNT_RECORDS);
		}
	} else {
		/* Unknown format: not ours to parse. */
		return XDP_PASS;
	}
	return pass_int ? XDP_PASS : XDP_DROP;
}

char LICENSE[] SEC("license") = "GPL";
