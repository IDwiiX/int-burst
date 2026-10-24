// SPDX-License-Identifier: GPL-2.0
/* Load int_sink on an interface, drain the ring buffer to CSV, print the
 * counters on SIGINT/SIGTERM. Must run inside h2's netns:
 *   sudo scripts/inns.sh h2 build/collector -i eth0 -o data/r1.csv
 */
#include <errno.h>
#include <net/if.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <linux/if_link.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>

#include "int_sink.h"
#include "int_sink.skel.h"

static const char *cnt_names[CNT_MAX] = {
	[CNT_PKTS] = "pkts",
	[CNT_INT_PKTS] = "int_pkts",
	[CNT_RECORDS] = "records",
	[CNT_RB_FAIL] = "rb_fail",
};

static volatile sig_atomic_t stop;
static FILE *csv;
static __u64 rows, last_ktime, non_monotonic;

static void on_signal(int sig)
{
	(void)sig;
	stop = 1;
}

static __u64 now_ns(clockid_t clk)
{
	struct timespec ts;

	clock_gettime(clk, &ts);
	return (__u64)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static int on_record(void *ctx, void *data, size_t len)
{
	const struct hop_rec *r = data;

	(void)ctx;
	if (len < sizeof(*r))
		return 0;
	if (r->ktime_ns < last_ktime)
		non_monotonic++;
	last_ktime = r->ktime_ns;
	fprintf(csv, "%llu,%u,%u,%u,%u,%u,%u\n", (unsigned long long)r->ktime_ns,
		r->seq, r->hop_index, r->swid, r->qdepth, r->qtime_us, r->egress_ts_us);
	rows++;
	return 0;
}

static void read_counters(int map_fd, __u64 *out)
{
	int ncpu = libbpf_num_possible_cpus();
	__u64 *vals = calloc(ncpu, sizeof(*vals));

	for (__u32 k = 0; k < CNT_MAX; k++) {
		out[k] = 0;
		if (!vals || bpf_map_lookup_elem(map_fd, &k, vals))
			continue;
		for (int c = 0; c < ncpu; c++)
			out[k] += vals[c];
	}
	free(vals);
}

static void usage(const char *prog)
{
	fprintf(stderr, "usage: %s -i IFACE -o OUT.csv [-p] [-g]\n"
		"  -p  XDP_PASS INT packets instead of dropping them (debug)\n"
		"  -g  attach in generic (skb) mode instead of trying native first\n",
		prog);
	exit(2);
}

int main(int argc, char **argv)
{
	const char *ifname = NULL, *out = NULL, *mode;
	int opt, pass = 0, generic = 0, ifindex, link_fd = -1, err;
	struct int_sink *skel = NULL;
	struct ring_buffer *rb = NULL;
	char meta_path[512];
	__u64 cnt[CNT_MAX], t_start, t_start_real, t_end, last_flush;
	FILE *meta;

	while ((opt = getopt(argc, argv, "i:o:pg")) != -1) {
		switch (opt) {
		case 'i': ifname = optarg; break;
		case 'o': out = optarg; break;
		case 'p': pass = 1; break;
		case 'g': generic = 1; break;
		default: usage(argv[0]);
		}
	}
	if (!ifname || !out)
		usage(argv[0]);

	ifindex = if_nametoindex(ifname);
	if (!ifindex) {
		fprintf(stderr, "no interface %s in this netns: %s\n", ifname, strerror(errno));
		return 1;
	}

	/* out.csv -> out.meta */
	snprintf(meta_path, sizeof(meta_path), "%s", out);
	char *dot = strrchr(meta_path, '.');
	if (dot && !strchr(dot, '/'))
		*dot = '\0';
	strncat(meta_path, ".meta", sizeof(meta_path) - strlen(meta_path) - 1);

	skel = int_sink__open();
	if (!skel) {
		fprintf(stderr, "skeleton open failed\n");
		return 1;
	}
	skel->rodata->pass_int = pass;
	err = int_sink__load(skel);
	if (err) {
		fprintf(stderr, "load failed (verifier log above): %s\n", strerror(-err));
		goto out;
	}

	/* BPF link instead of a netlink attach: the program is detached when
	 * this process exits, even on a crash, so h2 never keeps a stale hook. */
	int prog_fd = bpf_program__fd(skel->progs.int_sink);
	LIBBPF_OPTS(bpf_link_create_opts, lopts, .flags = XDP_FLAGS_DRV_MODE);
	if (!generic) {
		link_fd = bpf_link_create(prog_fd, ifindex, BPF_XDP, &lopts);
		if (link_fd < 0)
			fprintf(stderr, "native XDP attach on %s failed (%s), trying generic\n",
				ifname, strerror(errno));
	}
	if (link_fd < 0) {
		lopts.flags = XDP_FLAGS_SKB_MODE;
		link_fd = bpf_link_create(prog_fd, ifindex, BPF_XDP, &lopts);
		if (link_fd < 0) {
			err = -errno;
			fprintf(stderr, "generic XDP attach on %s failed: %s\n", ifname, strerror(errno));
			goto out;
		}
	}

	/* Ask the kernel which mode it actually used rather than trusting the flag. */
	LIBBPF_OPTS(bpf_xdp_query_opts, qopts);
	mode = "unknown";
	if (!bpf_xdp_query(ifindex, 0, &qopts)) {
		if (qopts.attach_mode == XDP_ATTACHED_DRV)
			mode = "native";
		else if (qopts.attach_mode == XDP_ATTACHED_SKB)
			mode = "generic";
	}

	csv = fopen(out, "w");
	if (!csv) {
		err = -errno;
		fprintf(stderr, "open %s: %s\n", out, strerror(errno));
		goto out;
	}
	setvbuf(csv, NULL, _IOFBF, 1 << 20);
	fprintf(csv, "ktime_ns,probe_seq,hop_index,swid,qdepth,qtime_us,egress_ts_us\n");

	rb = ring_buffer__new(bpf_map__fd(skel->maps.events), on_record, NULL, NULL);
	if (!rb) {
		err = -errno;
		fprintf(stderr, "ring buffer setup failed\n");
		goto out;
	}

	signal(SIGINT, on_signal);
	signal(SIGTERM, on_signal);
	t_start = now_ns(CLOCK_MONOTONIC);
	t_start_real = now_ns(CLOCK_REALTIME);
	last_flush = t_start;
	fprintf(stderr, "attached to %s (ifindex %d) in %s mode, INT packets: %s, writing %s\n",
		ifname, ifindex, mode, pass ? "XDP_PASS" : "XDP_DROP", out);

	while (!stop) {
		err = ring_buffer__poll(rb, 100);
		if (err < 0 && err != -EINTR) {
			fprintf(stderr, "ring_buffer__poll: %s\n", strerror(-err));
			break;
		}
		__u64 t = now_ns(CLOCK_MONOTONIC);
		if (t - last_flush > 1000000000ull) {
			fflush(csv);
			last_flush = t;
		}
	}
	ring_buffer__consume(rb);
	t_end = now_ns(CLOCK_MONOTONIC);
	fflush(csv);
	err = 0;

	read_counters(bpf_map__fd(skel->maps.counters), cnt);
	fprintf(stderr, "\n");
	for (int k = 0; k < CNT_MAX; k++)
		fprintf(stderr, "%-9s %llu\n", cnt_names[k], (unsigned long long)cnt[k]);
	fprintf(stderr, "csv_rows  %llu\nnon_monotonic %llu\nxdp_mode  %s\n",
		(unsigned long long)rows, (unsigned long long)non_monotonic, mode);

	meta = fopen(meta_path, "w");
	if (meta) {
		fprintf(meta, "iface=%s\nxdp_mode=%s\npass_int=%d\n", ifname, mode, pass);
		fprintf(meta, "t_start_mono_ns=%llu\nt_start_real_ns=%llu\nt_end_mono_ns=%llu\n",
			(unsigned long long)t_start, (unsigned long long)t_start_real,
			(unsigned long long)t_end);
		for (int k = 0; k < CNT_MAX; k++)
			fprintf(meta, "%s=%llu\n", cnt_names[k], (unsigned long long)cnt[k]);
		fprintf(meta, "csv_rows=%llu\nnon_monotonic=%llu\n",
			(unsigned long long)rows, (unsigned long long)non_monotonic);
		fclose(meta);
	}

out:
	ring_buffer__free(rb);
	if (csv)
		fclose(csv);
	if (link_fd >= 0)
		close(link_fd);
	int_sink__destroy(skel);
	return err ? 1 : 0;
}
