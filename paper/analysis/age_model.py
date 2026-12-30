#!/usr/bin/env python3
# Paper, Phase 1, item 1 (paper/ANALYSIS_PLAN.md): the age model. Exploratory;
# changes no registered verdict.
#   .venv/bin/python paper/analysis/age_model.py      # paper/results/age_model.json
#
# Per burst (onset o on s1's clock, offset bound b), j = the newest probe whose
# report is in hand before the onset (collector receive time k_j < o + off_b):
#   R = (o + off_b) - k_j      time since that report arrived
#   d = k_j - off_b - e_j      s1's egress to in hand: the path delay
#   W = e_j - i_j              the probe's stay at s1 (ingress to egress stamp)
#   S = e_j - ld_j             (prio) how old the last data departure was
# A reading taken at egress is d old in hand and R + d at the onset; one taken
# at ingress is W + d in hand and R + d + W at the onset; PQ's reading
# (last_data_ts) R + d + S. These are identities per burst.
#
# The prediction uses no onset-conditioned value: d^ = median d over all
# received probes, R^ = period / 2 = 1 ms, W^ = Q / mu = 20 / 750 pkt/s in
# FIFO (closed form) or the median stay of probes whose own reading is Q - 1
# (near Q), the median stay of all probes in prio, S^ = 1 / (2 x 250 pkt/s).
#
# A second prediction of the FIFO wait (plan, item 10; added after the first one
# missed): a probe that leaves D packets behind waited while they arrived, so
# W = D / lambda, lambda = the total arrival rate during its wait. lambda is
# estimated at the onsets of the 27 Milestone 4 FIFO seeds, D^ = Q - 1, and only
# Milestone 5's ages are predicted with it: on the same onsets it is an identity.
#
# The send-time anchor: an alarm from probe j sent at s_j is in hand at
# s_j + L_j, L_j = a_j + W_j + d_j (a = sender to s1's ingress). The registered
# scorer counts it for onset o only if o - s_j <= h x period and s_j + L_j < o,
# so it needs L_j < h x period: about W + d < h x period. h* = (a + W + d) /
# period is the horizon from which the model lets a probe warn in time.
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
from common import C  # noqa: E402
from truth import offset_bounds, switch_times, truth  # noqa: E402

Q = C.Q
MU_FIFO = 750.0                     # pkt/s, s1's port: the FIFO queue's service rate
MU_DATA = C.SERVICE_PPS             # 250 pkt/s, the data queue's service rate in prio
R_HAT = K.PERIOD_MS / 2             # ms
S_HAT = 1000.0 / (2 * MU_DATA)      # ms
W_CLOSED = 1000.0 * Q / MU_FIFO     # ms
D_HAT = Q - 1                       # packets left behind by the last probe below Q
WINDOWS = (10, 25)                  # h, samples


def _cols(g):
    eg, ing, ld = switch_times(g)
    return eg, ing, ld, g['ktime_ns'].to_numpy(dtype=np.int64), g['send_ns'].to_numpy(dtype=np.int64)


def per_burst(g, mode=None):
    """{'mode', 'bursts', bound: {R, d, W, S, age_egress, age_ingress,
    age_queue}} in ms, over the bursts that have a probe in hand before the
    onset. age_queue is the cell's queue-side reading: egress in fifo,
    last_data_ts in prio. q: that probe's own queue reading (packets)."""
    tr = truth(g, mode)
    eg, ing, ld, kt, _ = _cols(g)
    assert np.all(np.diff(kt) >= 0), 'reports do not reach the collector in send order'
    on = tr['onsets_us'].astype(np.int64)
    out = {'mode': tr['mode'], 'bursts': int(len(on))}
    for b, off in zip(C.BOUNDS, offset_bounds(g)):
        j = np.searchsorted(kt, 1000 * on + off, side='left') - 1
        ok = j >= 0
        j, o = j[ok], on[ok]
        q_read = eg if tr['mode'] == 'fifo' else ld
        out[b] = {'R': (1000 * o + off - kt[j]) / 1e6, 'd': (kt[j] - off - 1000 * eg[j]) / 1e6,
                  'W': (eg[j] - ing[j]) / 1e3, 'S': (eg[j] - ld[j]) / 1e3,
                  'age_egress': (o - eg[j]) / 1e3, 'age_ingress': (o - ing[j]) / 1e3,
                  'age_queue': (o - q_read[j]) / 1e3,
                  'q': g['qdepth'].to_numpy(dtype=np.int64)[j]}
    return out


def per_probe(g):
    """Per received probe, ms: d and a per bound, the stay W, S, the lag L =
    receive - send, and the probe's own reading."""
    eg, ing, ld, kt, send = _cols(g)
    out = {'W': (eg - ing) / 1e3, 'S': (eg - ld) / 1e3, 'L': (kt - send) / 1e6,
           'qdepth': g['qdepth'].to_numpy(dtype=np.int64)}
    for b, off in zip(C.BOUNDS, offset_bounds(g)):
        out[b] = {'d': (kt - off - 1000 * eg) / 1e6, 'a': (1000 * ing + off - send) / 1e6}
    return out


def near_q_wait(gs, q=Q):
    """Median stay at s1 of the FIFO probes whose own reading is q - 1."""
    w = np.concatenate([per_probe(g)['W'][g['qdepth'].to_numpy() == q - 1] for g in gs])
    return float(np.median(w)) if len(w) else None


def arrival_rate(bursts):
    """Per bound, the total arrival rate (pkt/s) while the probe in hand at an
    onset waited: the packets it left behind over its stay, over all bursts."""
    out = {}
    for b in C.BOUNDS:
        D, W = (np.concatenate([x[b][k] for x in bursts]) for k in ('q', 'W'))
        ok = (D > 0) & (W > 0)
        out[b] = q(1000.0 * D[ok] / W[ok])
    return out


def wait_from_rate(lam):
    return 1000.0 * D_HAT / lam     # ms


def predict(t):
    """Predicted median age at the onset per cell from a-priori terms:
    t = {d, W_closed, W_emp, W_prio, W_rate} in ms."""
    base = t['d'] + R_HAT
    out = {'FQ': base, 'FA-egress': base, 'PQ': base + S_HAT, 'FA (Q/mu)': base + t['W_closed']}
    if t.get('W_prio') is not None:
        out['PA'] = base + t['W_prio']
    if t.get('W_emp') is not None:
        out['FA (near Q)'] = base + t['W_emp']
    if t.get('W_rate') is not None:
        out['FA (D/lambda)'] = base + t['W_rate']
    return out


def h_star(a, w, d, period_ms=K.PERIOD_MS):
    return (a + w + d) / period_ms


def window(g, h, mode=None):
    """The probes sent in the h-window before each onset, on the collector
    clock (the send-time anchor's window), per bound: how many, their lag L
    and path delay d, and the bursts for which one of them is in hand before
    the onset."""
    tr = truth(g, mode)
    eg, ing, ld, kt, send = _cols(g)
    on = tr['onsets_us'].astype(np.int64)
    out = {}
    for b, off in zip(C.BOUNDS, offset_bounds(g)):
        L, d, n_in, n = [], [], 0, 0
        for o in 1000 * on + off:
            w = (send >= o - h * K.PERIOD_MS * 1e6) & (send < o)
            n += int(w.sum())
            L += list((kt[w] - send[w]) / 1e6)
            d += list((kt[w] - off - 1000 * eg[w]) / 1e6)
            n_in += bool(np.any(kt[w] < o))
        out[b] = {'bursts': int(len(on)), 'probes': n, 'bursts_in_time': n_in, 'L': L, 'd': d,
                  'L_median': float(np.median(L)) if L else None, 'd_median': float(np.median(d)) if d else None}
    return out


# ---- the seed sets -----------------------------------------------------------

def q(x):
    x = np.asarray(x, dtype=float)
    return {'n': int(len(x)), 'median': float(np.median(x)), 'p10': float(np.percentile(x, 10)),
            'p90': float(np.percentile(x, 90))} if len(x) else {'n': 0}


def rows(prefixes, seeds, mode):
    from check_csv import read_kv
    out = []
    for s in seeds:
        p = K.prefix(prefixes, mode, s)
        out.append(K.S.trimmed(C.s1_rows(p + '.csv'), int(read_kv(p + '.sent')['sent'])))
    return out


def analyse(prefixes, seeds, cells, rate=None):
    """rate: arrival_rate of other seeds, for the second wait prediction."""
    res = {'seeds': seeds, 'modes': {}, 'cells': {}}
    for mode in ('fifo', 'prio'):
        gs = rows(prefixes, seeds, mode)
        K.log('%s: %d runs read' % (mode, len(gs)))
        bursts = [per_burst(g, mode) for g in gs]
        probes = [per_probe(g) for g in gs]
        m = {'bursts': sum(b['bursts'] for b in bursts), 'by_bound': {}}
        for b in C.BOUNDS:
            cat = lambda k: np.concatenate([x[b][k] for x in bursts])
            d_all = np.concatenate([p[b]['d'] for p in probes])
            a_all = np.concatenate([p[b]['a'] for p in probes])
            w_all = np.concatenate([p['W'] for p in probes])
            terms = {'d': float(np.median(d_all)), 'a': float(np.median(a_all)), 'W_closed': W_CLOSED,
                     'W_emp': near_q_wait(gs) if mode == 'fifo' else None,
                     'W_prio': float(np.median(w_all)) if mode == 'prio' else None}
            if rate is not None and mode == 'fifo':
                terms['W_rate'] = wait_from_rate(rate[b]['median'])
            wins = {str(h): [window(g, h, mode)[b] for g in gs] for h in WINDOWS}
            m['by_bound'][b] = {
                'a_priori': terms,
                'at_onsets': {k: q(cat(k)) for k in ('R', 'd', 'W', 'S', 'q', 'age_egress', 'age_ingress', 'age_queue')},
                'all_probes': {'d': q(d_all), 'a': q(a_all), 'W': q(w_all)},
                'window': {h: {'bursts': sum(x['bursts'] for x in ws), 'bursts_in_time': sum(x['bursts_in_time'] for x in ws),
                               'L': q([v for x in ws for v in x['L']]), 'd': q([v for x in ws for v in x['d']])}
                           for h, ws in wins.items()}}
            if mode == 'fifo':
                m['by_bound'][b]['h_star'] = {
                    'W = Q/mu': h_star(terms['a'], W_CLOSED, terms['d']),
                    'W near Q': None if terms['W_emp'] is None else h_star(terms['a'], terms['W_emp'], terms['d'])}
            else:
                m['by_bound'][b]['h_star'] = {'W = prio stay': h_star(terms['a'], terms['W_prio'], terms['d'])}
        res['modes'][mode] = m
    # Cells: predicted against measured median age at the onsets.
    reading = {'FQ': ('fifo', 'age_egress'), 'FA': ('fifo', 'age_ingress'), 'FA-egress': ('fifo', 'age_egress'),
               'PQ': ('prio', 'age_queue'), 'PA': ('prio', 'age_ingress')}
    for cell in cells:
        mode, key = reading[cell]
        res['cells'][cell] = {}
        for b in C.BOUNDS:
            mb = res['modes'][mode]['by_bound'][b]
            t = dict(mb['a_priori'])
            if mode == 'prio':
                t['W_emp'] = None
            pr = predict(t)
            names = ['FA (Q/mu)', 'FA (near Q)', 'FA (D/lambda)'] if cell == 'FA' else [cell]
            meas = mb['at_onsets'][key]['median']
            res['cells'][cell][b] = {'measured_median': meas, 'measured_p90': mb['at_onsets'][key]['p90'],
                                     'n': mb['at_onsets'][key]['n'],
                                     'predicted': {k: pr[k] for k in names if k in pr},
                                     'error': {k: pr[k] - meas for k in names if k in pr}}
    return res


def registered_ages():
    """The measured ages the registered and exploratory analyses already
    report, to check that they are reproduced."""
    a = K.load_json('data/m5-result.json')['result']['age']
    b = K.load_json('data/m5b-result.json')['result']['age']
    m4 = K.load_json('data/m4-explore.json')['information_age_ms']
    return {'M4 test': m4, 'M5 A': a, 'M5 B': b}


def main():
    sets = {'M4 test': (K.m4_test(), ('FQ', 'FA', 'PQ', 'PA')),
            'M5 A': (K.m5('A'), ('FQ', 'FA', 'PQ', 'PA')),
            'M5 B': (K.m5('B'), ('FQ', 'FA', 'FA-egress', 'PQ', 'PA'))}
    out = dict(K.provenance('paper/analysis/age_model.py', [
        'data/m4-split.json', 'data/m4-{fifo,prio}-<test seed>.csv', 'data/m4-fifo-<27 kept seeds>.csv (lambda)', 'data/m5-{fifo,prio}-2xx.csv',
        'data/m5b-{fifo,prio}-2xx.csv', 'data/m4-explore.json', 'data/m5-result.json', 'data/m5b-result.json']),
        constants={'Q': Q, 'mu_fifo_pps': MU_FIFO, 'mu_data_pps': MU_DATA, 'R_hat_ms': R_HAT, 'S_hat_ms': S_HAT,
                   'W_closed_ms': W_CLOSED, 'period_ms': K.PERIOD_MS, 'D_hat': D_HAT},
        sets={}, reproduction={})
    reg = registered_ages()
    pre, all27 = K.m4_all()
    rate = arrival_rate([per_burst(g, 'fifo') for g in rows(pre, all27, 'fifo')])
    out['arrival_rate'] = {'seeds': all27, 'mode': 'fifo', 'lambda_pps': rate,
                           'W_ms': {b: wait_from_rate(rate[b]['median']) for b in C.BOUNDS}}
    K.log('lambda on %d Milestone 4 seeds: %.0f pkt/s, W = %.2f ms' % (
        len(all27), rate['lo']['median'], out['arrival_rate']['W_ms']['lo']))
    for name, ((prefixes, seeds), cells) in sets.items():
        K.log('%s: %d seeds' % (name, len(seeds)))
        # Milestone 4's test seeds are among the 27: no second prediction there.
        out['sets'][name] = analyse(prefixes, seeds, cells, rate if name.startswith('M5') else None)
        rep = {}
        for cell, by in out['sets'][name]['cells'].items():
            key = 'FAe' if cell == 'FA-egress' else cell
            if key not in reg[name]:
                continue
            for b in C.BOUNDS:
                rep['%s %s' % (cell, b)] = {'here': by[b]['measured_median'], 'registered': reg[name][key][b]['median']}
        out['reproduction'][name] = rep
        for cell, by in out['sets'][name]['cells'].items():
            K.log('  %-9s lo: measured %.2f, predicted %s' % (cell, by['lo']['measured_median'], ', '.join(
                '%s %.2f' % kv for kv in by['lo']['predicted'].items())))
    bad = [(n, k, v) for n, r in out['reproduction'].items() for k, v in r.items()
           if abs(v['here'] - v['registered']) > 1e-9]
    out['reproduction_exact'] = not bad
    if bad:
        K.log('NOT reproduced exactly: %s' % bad)
    # The window lists are long; keep the summaries only.
    K.write_result('age_model', out)


if __name__ == '__main__':
    main()
