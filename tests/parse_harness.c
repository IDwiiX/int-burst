// SPDX-License-Identifier: GPL-2.0
/* Runs the real XDP program (xdp/int_sink.bpf.c) and the collector's CSV
 * writer (collector/csv_row.h) on frames from stdin, with no kernel involved.
 *   stdin:  repeated { u32 length (host order), frame bytes }
 *   stdout: the CSV the collector would write
 *   stderr: "verdict=<XDP action>" per frame, then the four counters
 * Each frame is placed so that it ends at a page boundary followed by an
 * unreadable page: a read past data_end crashes instead of passing unnoticed.
 * Ring-buffer slots are pre-filled with 0xAA, so a field the program forgets
 * to set shows up in the CSV. RB_FAIL_AT=n makes the n-th reserve fail.
 * Built by "make build/parse_harness"; driven by tests/test_parser.py. */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "int_sink.bpf.c"
#include "csv_row.h"

static __u64 cnt[CNT_MAX];
static __u64 fake_now;
static struct hop_rec slot;
static long reserves, fail_at = -1;

void *bpf_map_lookup_elem(void *map, const void *key)
{
	__u32 k = *(const __u32 *)key;

	(void)map;
	return k < CNT_MAX ? &cnt[k] : NULL;
}

__u64 bpf_ktime_get_ns(void)
{
	return fake_now;
}

void *bpf_ringbuf_reserve(void *ringbuf, __u64 size, __u64 flags)
{
	(void)ringbuf;
	(void)flags;
	if (size != sizeof(slot) || ++reserves == fail_at)
		return NULL;
	memset(&slot, 0xAA, sizeof(slot));
	return &slot;
}

void bpf_ringbuf_submit(void *data, __u64 flags)
{
	(void)flags;
	csv_row(stdout, data);
}

int main(void)
{
	long page = sysconf(_SC_PAGESIZE);
	/* struct xdp_md holds 32-bit addresses, so map below 4 GB. */
	unsigned char *base = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
				   MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
	__u32 len;

	if (base == MAP_FAILED || mprotect(base + page, page, PROT_NONE)) {
		perror("mmap");
		return 1;
	}
	if (getenv("RB_FAIL_AT"))
		fail_at = atol(getenv("RB_FAIL_AT"));
	fputs(CSV_HEADER, stdout);
	while (fread(&len, sizeof(len), 1, stdin) == 1) {
		struct xdp_md ctx = { 0 };
		unsigned char *pkt = base + page - len;

		if (len > page || fread(pkt, 1, len, stdin) != len) {
			fprintf(stderr, "bad input frame\n");
			return 1;
		}
		fake_now += 1000;	/* frame n arrives at n microseconds */
		ctx.data = (__u32)(uintptr_t)pkt;
		ctx.data_end = (__u32)(uintptr_t)(base + page);
		fprintf(stderr, "verdict=%d\n", int_sink(&ctx));
	}
	fprintf(stderr, "pkts=%llu int_pkts=%llu records=%llu rb_fail=%llu\n",
		(unsigned long long)cnt[CNT_PKTS], (unsigned long long)cnt[CNT_INT_PKTS],
		(unsigned long long)cnt[CNT_RECORDS], (unsigned long long)cnt[CNT_RB_FAIL]);
	return 0;
}
