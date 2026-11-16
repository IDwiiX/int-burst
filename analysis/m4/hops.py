#!/usr/bin/env python3
# Reads a collector CSV of either format into one frame layout.
#   v1 (Milestones 1-3): ktime_ns, probe_seq, hop_index, swid, qdepth, qtime_us,
#                        egress_ts_us
#   v2 (Milestone 4):    the same seven columns, then version, flags, send_ns,
#                        ingress_ts_us, arr_cnt, last_data_qdepth,
#                        last_data_qtime_us, last_data_ts_us
#   Milestone 5:         the v2 layout plus arr_since as the last column (data
#                        arrivals between the probe's ingress and egress; 0
#                        from the Milestone 4 program). Kept when the file
#                        has it; files without it get no such column.
# The first seven columns mean the same in both (qdepth and qtime_us are the
# probe's own), so analyze.py, check_csv.py and analysis/ml read v2 files as
# they are. read_hops() adds the v2 columns to a v1 file as missing values and
# version 0, for code that handles both.
import pandas as pd

V1_COLS = ['ktime_ns', 'probe_seq', 'hop_index', 'swid', 'qdepth', 'qtime_us', 'egress_ts_us']
V2_COLS = ['version', 'flags', 'send_ns', 'ingress_ts_us', 'arr_cnt', 'last_data_qdepth',
           'last_data_qtime_us', 'last_data_ts_us']
OPT_COLS = ['arr_since']


def read_hops(path):
    """Collector CSV -> DataFrame with V1_COLS + V2_COLS. The v2 columns are
    nullable integers: <NA> where the hop was v1 (version 0)."""
    # Read the v2 columns as integers from the start: with empty cells pandas
    # would go through float64 and round send_ns.
    df = pd.read_csv(path, dtype={c: 'Int64' for c in V2_COLS[1:] + OPT_COLS})
    missing = [c for c in V1_COLS if c not in df.columns]
    if missing:
        raise ValueError('%s: not a collector CSV, missing %s' % (path, ', '.join(missing)))
    if 'version' not in df.columns:
        df['version'] = 0
    for c in V2_COLS[1:]:
        if c not in df.columns:
            df[c] = pd.NA
        df[c] = df[c].astype('Int64')
    df['version'] = df['version'].astype('int64')
    return df[V1_COLS + V2_COLS + [c for c in OPT_COLS if c in df.columns]]


def summary(df):
    """One line per hop of a run: enough to see that a v2 recording is sane."""
    out = ['%d rows, versions %s' % (len(df), sorted(int(v) for v in df['version'].unique()))]
    for hop, g in df[df['version'] == 2].groupby('hop_index'):
        g = g.sort_values('probe_seq')
        delay_ms = (g['ktime_ns'] - g['send_ns'].astype('int64')) / 1e6
        out.append('hop %d (swid %s): %d probes; own qdepth max %d, own qtime median %d us; '
                   'arr_cnt %d -> %d; last_data_qdepth max %d, last_data_qtime max %d us; '
                   'flags %s; send -> sink delay median %.3f ms' % (
                       hop, sorted(int(v) for v in g['swid'].unique()), len(g),
                       g['qdepth'].max(), g['qtime_us'].median(), g['arr_cnt'].iloc[0],
                       g['arr_cnt'].iloc[-1], g['last_data_qdepth'].max(),
                       g['last_data_qtime_us'].max(), sorted(int(v) for v in g['flags'].unique()),
                       delay_ms.median()))
    return out


if __name__ == '__main__':
    import sys
    for p in sys.argv[1:]:
        print('%s: %s' % (p, '\n  '.join(summary(read_hops(p)))))
