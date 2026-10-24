/* Layout shared by the XDP program and the collector. */
#ifndef INT_SINK_H
#define INT_SINK_H

#include <linux/types.h>

#define INT_PORT 5000
#define MAX_HOPS 4

enum {
	CNT_PKTS,	/* every packet seen on the interface */
	CNT_INT_PKTS,	/* UDP dport 5000 with shim + seq present */
	CNT_RECORDS,	/* hop records submitted to the ring buffer */
	CNT_RB_FAIL,	/* bpf_ringbuf_reserve failures (record lost) */
	CNT_MAX,
};

/* One ring-buffer record per hop. hop_index is path order: 0 = first switch. */
struct hop_rec {
	__u64 ktime_ns;
	__u32 seq;
	__u32 hop_index;
	__u32 swid;
	__u32 qdepth;
	__u32 qtime_us;
	__u32 egress_ts_us;
};

#endif
