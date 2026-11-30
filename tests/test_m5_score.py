#!/usr/bin/env python3
# Milestone 5 scoring (analysis/m5/score.py): the two intervals, the rules of
# the predictions, seed selection, the strict deadline, the required lead, the
# seed-200 check of the egress counter, and both campaigns scored end to end
# on small hand-made runs.
#   .venv/bin/python tests/test_m5_score.py
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'm5'))
import score as S  # noqa: E402
from score import C, E, F, X  # noqa: E402

# ---- the two 95% intervals --------------------------------------------------
d = {1: 0.01, 2: 0.03, 3: 0.02, 4: 0.04, 5: None}              # seed 5 has no difference
iv = S.intervals(d)
assert iv['n'] == 4 and abs(iv['mean'] - 0.025) < 1e-12
# t(3) at 97.5% is 3.18245; SD with n - 1 = 0.0129099; half-width 0.0205427.
assert np.allclose(iv['t'], [0.025 - 0.0205427, 0.025 + 0.0205427], atol=1e-6), iv['t']
assert iv['boot'] == E.paired_ci(d, '>')['ci']                 # 10,000 resamples, generator seed 0
assert iv['boot'][0] > iv['t'][0] and iv['boot'][1] < iv['t'][1]
one = S.intervals({1: 0.2, 2: None})
assert one['n'] == 1 and one['t'] is None and S.intervals({1: None})['n'] == 0

# ---- a prediction holds only if both intervals satisfy it -------------------
mk = lambda boot, t: {'n': 20, 'mean': 0.0, 'boot': list(boot), 't': list(t)}
assert S.holds(mk((-0.02, 0.03), (-0.03, 0.05)), ('within', 0.05))
assert not S.holds(mk((-0.02, 0.03), (-0.03, 0.051)), ('within', 0.05))        # the t interval leaves the margin
assert S.holds(mk((-0.3, -0.2), (-0.31, -0.01)), ('below', 0.0))
assert not S.holds(mk((-0.3, -0.2), (-0.31, 0.0)), ('below', 0.0))
assert S.holds(mk((10.5, 30), (10.1, 31)), ('above', 10.0)) and not S.holds(mk((10.5, 30), (10.0, 31)), ('above', 10.0))
assert not S.holds({'n': 1, 'mean': 0.0, 'boot': [0.0, 0.0], 't': None}, ('within', 0.05))
assert not S.holds({'n': 0, 'mean': None, 'boot': None, 't': None}, ('below', 0.0))
# PASS needs both horizons; a failed equivalence is "outside the margin" only
# when both intervals lie entirely outside it.
ok, out, mid = mk((-0.02, 0.03), (-0.03, 0.04)), mk((0.06, 0.09), (0.055, 0.1)), mk((0.03, 0.07), (0.02, 0.08))
assert S.judge({'10': ok, '25': ok}, ('within', 0.05))['verdict'] == 'PASS'
j = S.judge({'10': ok, '25': out}, ('within', 0.05))
assert j['verdict'] == 'FAIL' and j['by_h'] == {'10': 'holds', '25': 'outside the margin'}
assert S.judge({'10': mid, '25': ok}, ('within', 0.05))['by_h']['10'] == 'not resolved'
assert S.judge({'10': mk((-0.3, -0.2), (-0.3, -0.1)), '25': mk((-0.1, 0.01), (-0.1, 0.02))},
               ('below', 0.0))['by_h'] == {'10': 'holds', '25': 'does not hold'}
# P5 (Amendment 2): non-inferiority. Only the lower ends count, strictly above
# -0.05; FA-egress better than FQ by more than the margin still holds.
NI = ('noninferior', 0.05)
assert S.holds(mk((-0.04, 0.01), (-0.049, 0.02)), NI) and S.holds(out, NI)
assert not S.holds(mk((-0.04, 0.01), (-0.05, 0.02)), NI)                         # the end point fails
assert not S.holds(mk((-0.06, 0.01), (-0.04, 0.02)), NI)                          # the bootstrap one fails
below, across = mk((-0.12, -0.06), (-0.13, -0.051)), mk((-0.08, -0.01), (-0.09, 0.0))
j = S.judge({'10': ok, '25': out, '10 hi': below, '25 hi': across}, NI)
assert j['verdict'] == 'FAIL' and j['by_h'] == {'10': 'holds', '25': 'holds', '10 hi': 'outside the margin',
                                                '25 hi': 'not resolved'}
assert S.judge({'10': ok, '25': out, '10 hi': ok, '25 hi': out}, NI)['verdict'] == 'PASS'
assert S.PREDICTIONS['P5'] == ('B', 'FAe-FQ', NI, ('lo', 'hi'))
assert S.PREDICTIONS['P5b'] == ('B', 'FAe-FQ', ('above', 0.0), ('lo', 'hi'))
assert all(S.PREDICTIONS[p][3] == ('lo',) for p in ('P1', 'P2', 'P3', 'P4'))

# ---- which seeds are kept ----------------------------------------------------
fresh, reserve = [201, 202, 203], [221, 222]
st = {201: None, 202: None, 203: None, 221: 'missing', 222: 'missing'}
assert S.select_seeds(st, fresh, reserve) == ([201, 202, 203], {})
# An excluded seed is replaced by the next reserve seed, in order.
st = {201: None, 202: 'fifo: check_csv=fail', 203: None, 221: 'prio: clock step', 222: None}
kept, excl = S.select_seeds(st, fresh, reserve)
assert kept == [201, 203, 222] and excl == {202: 'fifo: check_csv=fail', 221: 'prio: clock step'}
# The reserve used up: fewer seeds are kept.
st = {201: None, 202: 'x', 203: 'y', 221: 'z', 222: None}
assert S.select_seeds(st, fresh, reserve)[0] == [201, 222]
for bad in ({201: None, 202: 'missing', 203: None, 221: 'missing', 222: 'missing'},     # a fresh seed not recorded
            {201: None, 202: 'x', 203: None, 221: 'missing', 222: 'missing'},           # its replacement not recorded
            {201: None, 202: None, 203: None, 221: None, 222: 'missing'}):              # a reserve seed nobody needed
    try:
        S.select_seeds(bad, fresh, reserve)
        raise AssertionError('accepted %s' % bad)
    except S.Incomplete:
        pass

# ---- the strict deadline -----------------------------------------------------
# Readings at 0, 2, 4, 6, 8 ms show 0, 5, 25, 30, 30: the onset (4 ms) moves
# back to the last reading below 20 (2 ms). A burst with no reading below 20
# before it stays where it is.
t = np.array([0, 2000, 4000, 6000, 8000])
assert list(S.strict_onsets_us(t, [0, 5, 25, 30, 30], np.array([4000]))) == [2000]
assert list(S.strict_onsets_us(t, [25, 30, 30, 5, 30], np.array([0, 8000]))) == [0, 6000]

START, OFF = 1_000_000, 10**12


def frame(n, w, flags=0, arr_since=None, drop=()):
    """s1's rows of one run, probes every 2 ms. fifo (flags 0): the probe reads
    depth w and waits w / 750 s; data arrives at 2 packets per probe gap while
    the depth rises. prio (flags 1): w is what the last data packet saw, the
    probe does not wait."""
    w = np.asarray(w, dtype=float)
    k = np.arange(n)
    qt = (w * 1e6 / 750).astype(np.int64) if flags == 0 else np.zeros(n, dtype=np.int64)
    ingress = START + 2000 * k
    egress = ingress + 100 + qt
    g = pd.DataFrame({
        'probe_seq': k, 'flags': flags, 'qdepth': w.astype(int) if flags == 0 else 0, 'qtime_us': qt,
        'egress_ts_us': egress, 'ingress_ts_us': ingress,
        'arr_cnt': np.cumsum(np.where(np.diff(w, prepend=0) > 0, 2, 0)),
        'last_data_qdepth': 0 if flags == 0 else w.astype(int), 'last_data_qtime_us': 0,
        'last_data_ts_us': egress - 50,
        'send_ns': 1000 * (ingress - 300) + OFF, 'ktime_ns': 1000 * egress + 3_000_000 + OFF})
    if arr_since is not None:
        g['arr_since'] = arr_since
    return g.drop(index=list(drop)).reset_index(drop=True)


def ramps(n, bursts):
    w = np.zeros(n)
    for at, hold in bursts:
        up = np.arange(1, 31)
        w[at:at + 30] = up
        w[at + 30:at + 30 + hold] = 30
        w[at + 30 + hold:at + 60 + hold] = up[::-1] - 1
    return w


n = 2500
w1 = ramps(n, [(300, 80), (1100, 40), (1900, 120)])
g1 = frame(n, w1)
r1 = dict(C.prepare(g1, n, 2.0), seed=1)
v1, s1 = X.on_hand_clock(r1), S.strict_view(r1, g1)
assert len(s1['onsets_ms']['lo']) == 3 and np.all(s1['onsets_ms']['lo'] < v1['onsets_ms']['lo'])
assert np.all(v1['onsets_ms']['lo'] - s1['onsets_ms']['lo'] < 6.0)        # one reading earlier, a few ms
assert np.array_equal(s1['ends_ms']['lo'], v1['ends_ms']['lo']) and s1['in_burst_s']['lo'].sum() > v1['in_burst_s']['lo'].sum()
# An alarm in hand between the strict deadline and the onset counts in the
# main view and is dropped in the strict one.
on, son = v1['onsets_ms']['lo'][0], s1['onsets_ms']['lo'][0]
late = np.flatnonzero(v1['recv_s'] & (v1['send_s'] >= son) & (v1['send_s'] < on))
assert len(late) >= 1
al = np.zeros(n, dtype=bool)
al[late[0]] = True
assert C.score(v1, al, 10, 'lo')['alarms'] == 1 and C.score(s1, al, 10, 'lo')['alarms'] == 0

# ---- per-seed F1, and the required lead --------------------------------------
early = np.flatnonzero(v1['recv_s'] & (v1['send_s'] < on - 6.0) & (v1['send_s'] >= on - 20.0))
al = np.zeros(n, dtype=bool)
al[early[-1]] = True                                   # in hand between 6 and 8 ms before the onset
al[late[-1]] = True                                    # in hand less than 2 ms before it
c = C.score(v1, al, 10, 'lo', required=S.LEADS)
assert c['alarms'] == 2 and c['bursts'] == 3
assert abs(S.f1_at(c) - E.seed_metrics(c)['lag_f1']) < 1e-12 and abs(S.f1_at(c) - 2 * 1.0 * (1 / 3) / (1.0 + 1 / 3)) < 1e-12
# Lead >= 5 ms: the late alarm is no longer a true positive; the burst still
# counts, by its first alarm.
assert abs(S.f1_at(c, 5.0) - 2 * 0.5 * (1 / 3) / (0.5 + 1 / 3)) < 1e-12
assert S.f1_at(c, 2.0) == S.f1_at(c, 5.0)
only_late = np.zeros(n, dtype=bool)
only_late[late[-1]] = True
assert S.f1_at(C.score(v1, only_late, 10, 'lo', required=S.LEADS), 2.0) == 0.0
# A seed without a burst has no F1; with bursts and no alarm it is 0.
flat = dict(C.prepare(frame(n, np.zeros(n)), n, 2.0), seed=9)
assert S.f1_at(C.score(X.on_hand_clock(flat), al, 10, 'lo', required=S.LEADS)) is None
assert S.f1_at(C.score(v1, np.zeros(n, dtype=bool), 10, 'lo', required=S.LEADS)) == 0.0

# ---- P4: information age, arrival reading minus queue reading -----------------
# fifo: the probe in hand at an onset waited in the queue, so its ingress
# reading is older than its egress reading by that wait (tens of ms here).
a = S.age_diff(g1)
assert a['lo'] is not None and 20.0 < a['lo'] < 45.0 and a['hi'] is not None, a
assert S.age_diff(frame(n, np.zeros(n))) == {'lo': None, 'hi': None}

# ---- seed 200: the interpolated egress counter against the one read ----------
eg, ing, _ = S.switch_times(g1)
arr = g1['arr_cnt'].to_numpy()
true_since = C.egress_counter(arr, ing, eg) - (arr - arr[0])
chk = S.egress_check(g1.assign(arr_since=true_since))
assert chk['pass'] and chk['within_1'] == 1.0 and chk['within_2'] == 1.0 and chk['probes'] == n
off = true_since.copy()
off[::10] += 3                                         # every tenth probe 3 packets away: 90% within 1
chk = S.egress_check(g1.assign(arr_since=off))
assert not chk['pass'] and abs(chk['within_1'] - 0.9) < 1e-9 and chk['max'] == 3
off = true_since.copy()
off[::25] += 2                                         # 4% two packets away: passes both shares
assert S.egress_check(g1.assign(arr_since=off))['pass']
off[::25] += 1                                         # 4% three packets away: fails the 99% share
assert not S.egress_check(g1.assign(arr_since=off))['pass']
# The rule as written to data/m5b-seed200.*: plain percent signs, the shares of EGRESS_SHARES.
assert '%%' not in S.SEED200_RULE and S.EGRESS_SHARES == ((1, 0.95), (2, 0.99))
assert S.SEED200_RULE == ('fifo run: |interpolated - read| <= 1 packet for at least 95% of the received probes '
                          'and <= 2 packets for at least 99%')
# Amendment 3: seed 200 again under the prefix m5b-cal2. The check reads those
# runs and writes its own files; the failed first attempt (data/m5b-*-200,
# data/m5b-seed200.*) is neither read nor overwritten.
assert S.SEED200_PREFIXES == {'fifo': 'data/m5b-cal2-fifo-', 'prio': 'data/m5b-cal2-prio-'}
assert S.SEED200_OUT == 'data/m5b-cal2-seed200'
_cwd = os.getcwd()
with tempfile.TemporaryDirectory() as _d:
    os.chdir(_d)
    os.mkdir('data')
    with open('data/m5b-fifo-200.run', 'w') as _f:       # the first attempt is not taken for the second
        _f.write('run=m5b-fifo-200\nseed=200\ncheck_csv=pass\n')
    for fn, want in ((S.seed200, 'data/m5b-cal2-'), (S.egress_thresholds, 'data/m5b-cal2-seed200.json')):
        try:
            fn()
            raise AssertionError('%s ran without the m5b-cal2 files' % fn.__name__)
        except SystemExit as e:
            assert want in str(e), str(e)
    assert os.listdir('data') == ['m5b-fifo-200.run']
    os.chdir(_cwd)

# ---- which program recorded a run ---------------------------------------------
S.program_check(g1, 'fifo', changed=False)                                  # a file without the field
S.program_check(g1.assign(arr_since=0), 'fifo', changed=False)
S.program_check(g1.assign(arr_since=true_since), 'fifo', changed=True)
S.program_check(frame(n, w1, flags=1, arr_since=0), 'prio', changed=True)   # the lane: no wait, 0 is expected
for g, changed in ((g1.assign(arr_since=true_since), False), (g1.assign(arr_since=0), True), (g1, True)):
    try:
        S.program_check(g, 'fifo', changed)
        raise AssertionError('accepted a run of the other program')
    except S.WrongProgram:
        pass

# ---- both campaigns end to end on hand-made runs ------------------------------
shapes = {1: [(300, 80), (1100, 40), (1900, 120)], 2: [(500, 60), (1500, 90)], 3: [(200, 50), (900, 70), (1700, 30)]}
data = {'fifo': [], 'prio': []}
for seed, b in shapes.items():
    w = ramps(n, b)
    gf = frame(n, w)
    since = C.egress_counter(gf['arr_cnt'].to_numpy(), START + 2000 * np.arange(n), S.switch_times(gf)[0]) \
        - (gf['arr_cnt'].to_numpy() - gf['arr_cnt'].to_numpy()[0])
    gf = gf.assign(arr_since=since)
    gp = frame(n, w, flags=1, arr_since=0)
    data['fifo'].append((dict(C.prepare(gf, n, 2.0, egress_from='read'), seed=seed), gf))
    data['prio'].append((dict(C.prepare(gp, n, 2.0, egress_from='read'), seed=seed), gp))
holt = {10: {'alpha': 0.5, 'beta': 0.3}, 25: {'alpha': 0.5, 'beta': 0.2}}
cfg = {'num_leaves': 7, 'learning_rate': 0.1, 'rounds': 20}
thr, boosters = {}, {}
for cell, (mode, side) in S.CELLS_B.items():
    views = [X.on_hand_clock(r) for r, _ in data[mode]]
    thr[cell], boosters[cell] = {}, {}
    for h in S.HORIZONS:
        out, booster, _ = F.freeze_cell(views, side, h, [[0], [1], [2]], holt, cfg)
        thr[cell][str(h)], boosters[cell][h] = out, booster
res = S.evaluate(data, S.CELLS_B, thr, boosters, holt)
assert res['seeds'] == [1, 2, 3]
assert [s['name'] for s in S.SETTINGS] == ['primary', 'upper bound', 'strict deadline', 'EWMA+slope', 'Holt',
                                           'lead >= 2 ms', 'lead >= 5 ms']
prim = res['settings']['primary']
for h in ('10', '25'):
    assert set(prim[h]['f1']) == set(S.CELLS_B) and set(prim[h]['f1']['FQ']) == {'1', '2', '3'}
    assert set(prim[h]['contrasts']) == {'PQ-FQ', 'FA-FQ', 'P3', 'PA-PQ', 'PA-FA', 'FAe-FQ', 'FAe-FA'}
    # Amendment 2, section 3: FA-egress - FA on the same fifo runs, every setting, no verdict.
    assert S.CONTRASTS['FAe-FA'] == (('FAe', 1), ('FA', -1))
    for st in S.SETTINGS:
        con = res['settings'][st['name']][h]['contrasts']['FAe-FA']
        f = res['settings'][st['name']][h]['f1']
        assert all(abs(con['per_seed'][s] - (f['FAe'][s] - f['FA'][s])) < 1e-12 for s in ('1', '2', '3'))
    f1 = prim[h]['f1']
    for name, terms in S.CONTRASTS.items():
        want = {s: sum(k * f1[cell][s] for cell, k in terms) for s in ('1', '2', '3')}
        got = prim[h]['contrasts'][name]
        assert all(abs(got['per_seed'][s] - want[s]) < 1e-12 for s in want) and got['n'] == 3
        assert abs(got['mean'] - np.mean(list(want.values()))) < 1e-12
    # The primary F1 is the one the freeze computed on the same runs, per seed.
    for cell, (mode, side) in S.CELLS_B.items():
        views = [X.on_hand_clock(r) for r, _ in data[mode]]
        for i, v in enumerate(views):
            al = F.alarms(v, side, int(h), 'lgbm', thr[cell][h]['lgbm']['threshold'], holt, boosters[cell][int(h)])
            assert abs(f1[cell][str(v['seed'])] - E.seed_metrics(C.score(v, al, int(h), 'lo'))['lag_f1']) < 1e-12
    # A required lead can only lower a seed's F1; the strict deadline too here.
    for cell in S.CELLS_B:
        for s in ('1', '2', '3'):
            assert res['settings']['lead >= 5 ms'][h]['f1'][cell][s] <= res['settings']['lead >= 2 ms'][h]['f1'][cell][s] + 1e-12
            assert res['settings']['lead >= 2 ms'][h]['f1'][cell][s] <= f1[cell][s] + 1e-12
assert set(res['pooled']) == set(S.CELLS_B) and 0.0 <= res['pooled']['FQ']['lgbm']['10']['lo']['f1'] <= 1.0
assert set(res['age']) == {'FQ', 'FA', 'PQ', 'PA', 'FAe'} and res['age']['FAe'] == res['age']['FQ']
assert res['age']['FA']['lo']['median'] > res['age']['FQ']['lo']['median'] + 10.0
assert set(res['age_diff']['per_seed']) == {'1', '2', '3'} and res['age_diff']['n'] == 3
# Campaign A judges P1 to P4, Campaign B P5 and P5b; fewer than 5 seeds: nothing.
pa, pb = S.predictions(res, 'A', min_seeds=3), S.predictions(res, 'B', min_seeds=3)
assert list(pa) == ['P1', 'P2', 'P3', 'P4'] and list(pb) == ['P5', 'P5b']
# P5 and P5b: both horizons at both offset bounds, from the primary and the
# upper-bound settings; PASS only if all four hold.
for name in ('P5', 'P5b'):
    p = pb[name]
    assert p['bounds'] == ['lo', 'hi'] and list(p['by_h']) == ['10', '25', '10 hi', '25 hi'], p['by_h']
    for key, (st, h) in {'10': ('primary', '10'), '25': ('primary', '25'),
                         '10 hi': ('upper bound', '10'), '25 hi': ('upper bound', '25')}.items():
        iv = res['settings'][st][h]['contrasts']['FAe-FQ']
        assert p['intervals'][key] == {k: iv[k] for k in ('n', 'mean', 'boot', 't')}
        assert (p['by_h'][key] == 'holds') == S.holds(iv, S.PREDICTIONS[name][2])
    assert p['verdict'] == ('PASS' if all(v == 'holds' for v in p['by_h'].values()) else 'FAIL')
assert pb['P5']['rule'] == ['noninferior', 0.05] and pb['P5b']['rule'] == ['above', 0.0]
assert pa['P1']['bounds'] == ['lo']
assert all(c != 'FAe-FA' for _, c, _, _ in S.PREDICTIONS.values())
assert all(p['verdict'] in ('PASS', 'FAIL') for p in list(pa.values()) + list(pb.values()))
assert set(pa['P1']['by_h']) == {'10', '25'} and pa['P4']['rule'] == ['above', 10.0] and 'by_h' not in pa['P4']
assert pa['P1']['contrast'] == 'PQ-FQ' and pa['P2']['contrast'] == 'FA-FQ' and pb['P5']['contrast'] == 'FAe-FQ'
assert pa['P4']['verdict'] == ('PASS' if S.holds(res['age_diff'], ('above', 10.0)) else 'FAIL')
assert all(p['verdict'] == 'not judged' for p in S.predictions(res, 'A').values())
# Campaign A's cells alone: no FA-egress anywhere.
res_a = S.evaluate(data, S.CELLS_A, thr, boosters, holt)
assert 'FAe' not in res_a['pooled'] and 'FAe-FQ' not in res_a['settings']['primary']['10']['contrasts']
assert 'FAe-FA' not in res_a['settings']['primary']['10']['contrasts']
assert res_a['settings']['primary']['25']['f1']['PA'] == prim['25']['f1']['PA']
text = S.render({'campaign': 'B', 'kept': [1, 2, 3], 'excluded': {}, 'result': res, 'predictions': pb,
                 'stalls': {}, 'note': 'test'})
assert 'P5' in text and 'FAe-FQ' in text and 'bootstrap' in text and 't-based' in text
assert 'P5b' in text and 'lower end above -0.05' in text and '25 hi' in text
assert 'FAe-FA' in text
print('ok')
