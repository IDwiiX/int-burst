#!/usr/bin/env python3
# Paper, Phase 1, item 8 (paper/ANALYSIS_PLAN.md): precision-recall curves and
# lead-time distributions on Milestone 5. Exploratory; changes no registered
# verdict.
#   .venv/bin/python paper/analysis/curves.py      # paper/results/curves.json
# Frozen LightGBM models (data/m5-models/), the in-hand scorer, lower bound,
# h = 10 and 25, pooled over the kept seeds. Cells: FQ, PQ, FA (Campaign A);
# FA-egress and its paired FQ (Campaign B).
#   sweep   the alarm threshold over score quantiles (alarm share 1e-4 .. 0.5
#           of the received samples outside bursts) plus the frozen one:
#           pooled lag-adjusted precision and recall per threshold
#   read    recall at precision >= 0.7, 0.8, 0.9 (largest swept recall)
#   leads   at the frozen threshold: onset - time in hand of the first alarm
#           in the window, per predicted burst
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K  # noqa: E402
from common import C, F, S, X  # noqa: E402

SHARES = tuple(float(x) for x in np.geomspace(1e-4, 0.5, 80))
PRECISIONS = (0.7, 0.8, 0.9)
BOUND = 'lo'
PLAN = {'A': ('FQ', 'PQ', 'FA'), 'B': ('FQ', 'FAe')}


def candidates(views, scores, shares=SHARES):
    """Score levels at which these shares of the received samples outside
    bursts alarm."""
    s = np.concatenate([sc[v['recv_s'] & ~v['in_burst_s']['lo']] for v, sc in zip(views, scores)])
    return sorted(set(float(x) for x in np.quantile(s, 1 - np.asarray(shares))))


def sweep(views, scores, h, thresholds, bound=BOUND):
    out = []
    for t in thresholds:
        r = C.report([C.score(v, sc >= t, h, bound) for v, sc in zip(views, scores)])
        out.append({'threshold': t, 'precision': r['lag_precision'], 'recall': r['lag_recall'], 'f1': r['lag_f1'],
                    'alarms': r['alarms'], 'episodes_per_min': r['episodes_per_min']})
    return out


def recall_at_precision(points, p):
    ok = [x['recall'] for x in points if x['precision'] is not None and x['precision'] >= p]
    return max(ok) if ok else None


def leads(views, alarms, h, bound=BOUND):
    return [x for v, al in zip(views, alarms) for x in C.score(v, al, h, bound)['lead']]


def main():
    thr, boosters, files = S.load_frozen([F.OUT, K.FE.OUT])
    out = dict(K.provenance('paper/analysis/curves.py', list(files) + ['data/m5-*.csv', 'data/m5b-*.csv',
                                                                         'data/m5-result.json', 'data/m5b-result.json']),
               bound=BOUND, shares=[SHARES[0], SHARES[-1], len(SHARES)], curves={}, reproduction={})
    for camp, cells in PLAN.items():
        prefixes, seeds = K.m5(camp)
        c = S.CAMPAIGNS[camp]
        data = S.load_data(prefixes, seeds, c['egress_from'], c['changed'])
        views = {m: [X.on_hand_clock(r) for r, _ in data[m]] for m in data}
        reg = K.load_json(K.M5_RESULT[camp])['result']['pooled']
        for cell in cells:
            mode, side = c['cells'][cell]
            for h in K.HORIZONS:
                sc = [F.model_scores(boosters[cell][h], v, side) for v in views[mode]]
                t0 = thr[cell][str(h)][S.PRIMARY]['threshold']
                pts = sweep(views[mode], sc, h, sorted(set(candidates(views[mode], sc)) | {t0}))
                frozen = next(p for p in pts if p['threshold'] == t0)
                ld = leads(views[mode], [s >= t0 for s in sc], h)
                key = '%s %s h=%d' % (camp, cell, h)
                out['curves'][key] = {
                    'campaign': camp, 'cell': cell, 'h': h, 'points': pts, 'frozen': frozen,
                    'best_f1_swept': max(p['f1'] for p in pts if p['f1'] is not None),
                    'recall_at_precision': {str(p): recall_at_precision(pts, p) for p in PRECISIONS},
                    'leads_ms': sorted(ld), 'lead_ms': K.X.quantiles(ld),
                    'lead_ms_p10': float(np.percentile(ld, 10)) if ld else None}
                want = reg[cell][S.PRIMARY][str(h)][BOUND]
                out['reproduction'][key] = abs(frozen['f1'] - want['f1']) < 1e-12 and \
                    abs(frozen['precision'] - want['precision']) < 1e-12
                K.log('%s: frozen P %.3f R %.3f F1 %.3f; best swept F1 %.3f; R@P0.8 %s; lead median %.1f ms' % (
                    key, frozen['precision'], frozen['recall'], frozen['f1'], out['curves'][key]['best_f1_swept'],
                    out['curves'][key]['recall_at_precision']['0.8'], out['curves'][key]['lead_ms']['median']))
    out['reproduction_exact'] = all(out['reproduction'].values())
    K.write_result('curves', out)


if __name__ == '__main__':
    main()
