/* Layout shared by the XDP program and the collector. */
#ifndef INT_SINK_H
#define INT_SINK_H

#include <linux/types.h>

#define INT_PORT 5000
#define MAX_HOPS 4

/* Probe format, in the shim's second field. SPEC.md, "Wire format v2". */
#define INT_V1 0	/* Milestones 1-3: u32 seq, 16-byte hops */
#define INT_V2 2	/* Milestone 4: u32 seq + u64 send time, 32-byte hops */

enum {
	CNT_PKTS,	/* every packet seen on the interface */
	CNT_INT_PKTS,	/* UDP dport 5000 with shim + probe header present */
	CNT_RECORDS,	/* hop records submitted to the ring buffer */
	CNT_RB_FAIL,	/* bpf_ringbuf_reserve failures (record lost) */
	CNT_MAX,
};

/* Wire format, all fields big-endian. */
struct int_shim {
	__be16 count;
	__be16 version;
};

struct int_probe_v1 {
	__be32 seq;
};

struct int_hop_v1 {
	__be32 swid;
	__be32 qdepth;
	__be32 qtime;
	__be32 egress_ts;
};

struct int_probe_v2 {
	__be32 seq;
	__be64 send_ns;		/* sender CLOCK_MONOTONIC */
} __attribute__((packed));

/* "own" = of the probe; "last_data" = of the last non-probe packet that left
 * the same egress port. */
struct int_hop_v2 {
	__u8 swid;
	__u8 flags;		/* bit 0: own queue (1 = priority queue) */
	__be16 qdepth;		/* own deq_qdepth */
	__be32 qtime;		/* own deq_timedelta, us */
	__be32 egress_ts;	/* own egress timestamp, us */
	__be32 ingress_ts;	/* own ingress timestamp, us */
	__be32 arr_cnt;		/* non-probe arrivals toward the egress port */
	__be16 last_data_qdepth;
	__be16 arr_since;	/* non-probe arrivals between own ingress and egress
				 * (Milestone 5 variant); the Milestone 4 program
				 * writes 0 here (its spare field) */
	__be32 last_data_qtime;	/* us */
	__be32 last_data_ts;	/* us */
};

_Static_assert(sizeof(struct int_probe_v2) == 12, "probe v2 is 12 bytes");
_Static_assert(sizeof(struct int_hop_v1) == 16, "hop v1 is 16 bytes");
_Static_assert(sizeof(struct int_hop_v2) == 32, "hop v2 is 32 bytes");

/* One ring-buffer record per hop, host byte order. hop_index is path order:
 * 0 = first switch. A v1 hop has only the fields up to egress_ts_us; send_ns,
 * the fields from ingress_ts_us to last_data_ts_us, arr_since and flags are
 * then 0. */
struct hop_rec {
	__u64 ktime_ns;		/* arrival at the sink, CLOCK_MONOTONIC */
	__u64 send_ns;
	__u32 seq;
	__u32 hop_index;
	__u32 swid;
	__u32 qdepth;
	__u32 qtime_us;
	__u32 egress_ts_us;
	__u32 ingress_ts_us;
	__u32 arr_cnt;
	__u32 last_data_qdepth;
	__u32 last_data_qtime_us;
	__u32 last_data_ts_us;
	__u16 arr_since;
	__u8 version;
	__u8 flags;
};

_Static_assert(sizeof(struct hop_rec) == 64, "hop_rec is 64 bytes, no holes");

#endif
