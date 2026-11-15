/* Stand-in for libbpf's bpf_helpers.h so xdp/int_sink.bpf.c compiles as an
 * ordinary program for tests/parse_harness.c. The helpers are plain functions
 * defined by the harness; SEC() and the map macros only need to parse. */
#ifndef STUB_BPF_HELPERS_H
#define STUB_BPF_HELPERS_H

#include <linux/types.h>

#define SEC(name)
#define __uint(name, val) int (*name)[val]
#define __type(name, val) typeof(val) *name
#ifndef __always_inline
#define __always_inline inline __attribute__((always_inline))
#endif

void *bpf_map_lookup_elem(void *map, const void *key);
__u64 bpf_ktime_get_ns(void);
void *bpf_ringbuf_reserve(void *ringbuf, __u64 size, __u64 flags);
void bpf_ringbuf_submit(void *data, __u64 flags);

#endif
