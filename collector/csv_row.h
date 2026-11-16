/* CSV layout written by the collector: one row per hop record.
 * The first seven columns are the Milestone 1-3 layout, so older readers keep
 * working. The v2 columns are empty for a v1 hop (version 0), which did not
 * carry them. arr_since (Milestone 5) is the last column: the layout before
 * it is the Milestone 4 one. */
#ifndef CSV_ROW_H
#define CSV_ROW_H

#include <stdio.h>

#include "int_sink.h"

#define CSV_HEADER \
	"ktime_ns,probe_seq,hop_index,swid,qdepth,qtime_us,egress_ts_us," \
	"version,flags,send_ns,ingress_ts_us,arr_cnt," \
	"last_data_qdepth,last_data_qtime_us,last_data_ts_us,arr_since\n"

static inline void csv_row(FILE *f, const struct hop_rec *r)
{
	fprintf(f, "%llu,%u,%u,%u,%u,%u,%u,%u,", (unsigned long long)r->ktime_ns,
		r->seq, r->hop_index, r->swid, r->qdepth, r->qtime_us, r->egress_ts_us,
		r->version);
	if (r->version == INT_V2)
		fprintf(f, "%u,%llu,%u,%u,%u,%u,%u,%u\n", r->flags,
			(unsigned long long)r->send_ns, r->ingress_ts_us, r->arr_cnt,
			r->last_data_qdepth, r->last_data_qtime_us, r->last_data_ts_us,
			r->arr_since);
	else
		fputs(",,,,,,,\n", f);
}

#endif
