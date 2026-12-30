#!/usr/bin/env python3
"""Independent packet-level simulation of the testbed (paper/ANALYSIS_PLAN.md, item 11).

    .venv/bin/python paper/analysis/replica_sim.py       # paper/results/replica_sim.json

Written by the paper's outside reviewer. Changed here: the paths, the provenance
fields, two names (DEPTH, schedule) and the lane's comment; no modelling choice.
Needs gcc. A SIMULATION: none of its numbers is a measurement of the testbed.

It re-uses two pieces of the repository, so that the workload and the labels are
the paper's: traffic/udp_burst.flow_schedule (a seed's exact background schedule)
and analysis/analyze.label_bursts (Q = 20 packets, 10 ms, 100 ms merge).
Everything else is written from the paper's description: a FIFO or a strict-priority
lane, deterministic pacing, a 64-packet tail-drop queue, a fixed 2.12 ms path delay.

It has no BMv2 jitter, no stalls and no clock error, so it is a check on the
reasoning, not a replacement for a recording. Thresholds are chosen on the 27 E2
seeds and scored once on E3's seeds, on the in-hand clock (0 < onset - T <= h).
"""
import ctypes
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy import stats
from scipy.signal import lfilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as K                          # noqa: E402
sys.path.insert(0, os.path.join(K.ROOT, 'traffic'))
from analyze import label_bursts            # noqa: E402
from udp_burst import flow_schedule         # noqa: E402

DATA_MU, DEPTH, D_PATH = 250.0, 64, 0.00212     # pkt/s left for data, packets, s
LANE = 1e-4     # s a lane probe spends in s1; the testbed measured 0.7 ms (age_model.json, W_prio)
TRAIN = sorted(set(range(101, 131)) - {102, 109, 123})
A, B = list(range(201, 221)), list(range(231, 251))
HS = (0.02, 0.05)

C_SRC = r'''
#include <math.h>
#include <stdlib.h>
/* leave at max(now, last + 1/mu); drop when K packets wait. D: packets left behind
   at departure (deq_qdepth). A: packets found on arrival (enq_qdepth). */
void fifo(int n,const double*t,double mu,int K,double*dep,int*D,int*A){
  double last=-1e18; int head=0,nk=0,*kept=malloc(sizeof(int)*n);
  for(int i=0;i<n;i++){
    while(head<nk && dep[kept[head]]<=t[i]) head++;
    A[i]=nk-head;
    if(A[i]>=K){dep[i]=NAN;D[i]=-1;continue;}
    double d=last+1.0/mu; if(t[i]>d)d=t[i]; dep[i]=d; last=d; kept[nk++]=i;
  }
  int j=0;
  for(int a=0;a<nk;a++){ if(j<a+1)j=a+1; while(j<nk && t[kept[j]]<=dep[kept[a]]) j++; D[kept[a]]=j-a-1; }
  free(kept);
}'''
_tmp = tempfile.mkdtemp()
with open(_tmp + '/f.c', 'w') as f:
    f.write(C_SRC)
subprocess.check_call(['gcc', '-O3', '-shared', '-fPIC', '-o', _tmp + '/f.so', _tmp + '/f.c', '-lm'])
_lib = ctypes.CDLL(_tmp + '/f.so')


def fifo(t, mu, cap=DEPTH):
    t = np.ascontiguousarray(t, float)
    dep, D, A_ = np.empty(len(t)), np.empty(len(t), np.int32), np.empty(len(t), np.int32)
    p = lambda x, c: x.ctypes.data_as(ctypes.POINTER(c))
    _lib.fifo(len(t), p(t, ctypes.c_double), ctypes.c_double(mu), cap,
              p(dep, ctypes.c_double), p(D, ctypes.c_int), p(A_, ctypes.c_int))
    return dep, D, A_


def schedule(seed, dur):
    return flow_schedule(seed, 3, dur, 0.1, 1.0, 0.01, 2.0, 0.5, 90, 300)


def background(seed, dur=92.0):
    out = [s + np.arange(int(np.ceil((e - s) * r - 1e-9))) / r for s, e, r, _ in schedule(seed, dur)]
    return np.sort(np.concatenate(out))


def label(t, w, t0, t1):
    grid = np.arange(t0, t1 + 1e-9, 0.002)
    i = np.searchsorted(t, grid, side='right') - 1
    W = np.where(i >= 0, w[np.maximum(i, 0)], 0)
    _, st, en = label_bursts(W, 20, 5, 50)
    return dict(on=grid[st], en=grid[0] + 0.002 * en, grid=grid, Wg=W)


def virtual_backlog(cnt, t):
    dt = np.maximum(np.diff(t), 1e-4)
    a, v, V = np.diff(cnt).astype(float), 0.0, [0.0]
    for s in (a - DATA_MU * dt).tolist():
        v = min(max(v + s, 0.0), 64.0)
        V.append(v)
    return np.array(V), np.concatenate(([0.0], a / dt))


def merge(bg, pr):
    t = np.concatenate((bg, pr))
    tag = np.concatenate((np.zeros(len(bg), int), np.ones(len(pr), int)))
    o = np.argsort(t, kind='stable')
    return t[o], tag[o]


def sim(seed, mode='fifo', rate=500.0, all_departures=False):
    """One 90 s run. The port runs at 250 + probe rate, so the data always gets 250 pkt/s."""
    bg, pr = background(seed), 1.0 + np.arange(int(90 * rate)) / rate
    r = dict(mode=mode, rate_hz=rate)
    if mode == 'fifo':
        t, tag = merge(bg, pr)
        dep, D, A_ = fifo(t, DATA_MU + rate)
        ok = ~np.isnan(dep)
        p = (tag == 1) & ok
        i, e = t[p], dep[p]
        r.update(D=D[p].astype(float), A=A_[p].astype(float), t=t, tag=tag, dep=dep)
        r.update(label(dep[ok], D[ok].astype(float), e[0], e[-1]) if all_departures else label(e, r['D'], e[0], e[-1]))
    else:
        dep, D, _ = fifo(bg, DATA_MU)
        ok = ~np.isnan(dep)
        dd, DD, i, e = dep[ok], D[ok].astype(float), pr, pr + LANE
        j = np.searchsorted(dd, e, side='right') - 1
        r.update(D=np.where(j >= 0, DD[np.maximum(j, 0)], 0.0), A=np.zeros(len(i)))
        r.update(label(dd, DD, e[0], e[-1]))
    r.update(i=i, e=e, k=e + D_PATH, W=e - i)
    r['V'], r['rate'] = virtual_backlog(np.searchsorted(bg, i, side='right'), i)
    r['Ve'], r['rate_e'] = virtual_backlog(np.searchsorted(bg, e, side='right'), e)
    return r


def second_hop(r, seed, lane):
    """The same probes then cross a second port with its own, independent background."""
    p = r['e'] + 0.0005
    if lane:
        e2, keep = p + LANE, np.ones(len(p), bool)
    else:
        t, tag = merge(background(seed), p)
        e2 = fifo(t, 750.0)[0][tag == 1]
        keep = ~np.isnan(e2)
    q = dict(r)
    for key in ('D', 'A', 'i', 'e', 'W', 'V', 'rate', 'Ve', 'rate_e'):
        q[key] = r[key][keep]
    q.update(k=e2[keep] + D_PATH, W2=(e2 - p)[keep])
    return q


def ewma(x, a=0.2):
    x = np.asarray(x, float)
    return lfilter([a], [1, -(1 - a)], x, zi=[(1 - a) * x[0]])[0]


def trend(x, h, rate):
    """EWMA+slope forecast, as in the paper."""
    e = ewma(x)
    s = np.diff(e, prepend=e[0])
    return e + h * rate * s, s > 0


def fluid(V, lam, h, age=0.0):
    """The paper's fluid model; age (s) also rolls the reading forward by its known age."""
    m = ewma(lam)
    return V + (m - DATA_MU) * (h + age), m > DATA_MU


def counts(r, alarm, h):
    k, on, en = r['k'][alarm], r['on'], r['en']
    j = np.searchsorted(on, k, side='right') - 1
    k = k[~((j >= 0) & (k < en[np.maximum(j, 0)]))]
    n = np.searchsorted(on, k, side='right')
    ok = n < len(on)
    tp = int(np.sum(on[n[ok]] - k[ok] <= h + 1e-9))
    hit = np.searchsorted(k, on, side='left') > np.searchsorted(k, on - h - 1e-9, side='left')
    return tp, len(k), int(hit.sum()), len(on)


def f1(c):
    c = np.asarray(c, float).reshape(-1, 4).sum(0)
    p, q = c[0] / c[1] if c[1] else 0.0, c[2] / c[3] if c[3] else 0.0
    return 2 * p * q / (p + q) if p + q else 0.0


def evaluate(train, test, fn, h):
    F = [fn(r) for r in train]
    level = max(range(1, 65), key=lambda lv: f1([counts(r, (x >= lv) & u, h) for r, (x, u) in zip(train, F)]))
    per = [counts(r, (x >= level) & u, h) for r, (x, u) in zip(test, [fn(r) for r in test])]
    return f1(per), np.array([f1([c]) for c in per])


def paired(a, b):
    d = a - b
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [round(float(x), 3) for x in (d.mean(), d.mean() - h, d.mean() + h)]


def at_onsets(rs):
    W, D, R = [], [], []
    for r in rs:
        j = np.searchsorted(r['k'], r['on'], side='left') - 1
        o, j = r['on'][j >= 0], j[j >= 0]
        W.append(r['W'][j]), D.append(r['D'][j]), R.append(o - r['k'][j])
    return [np.concatenate(x) for x in (W, D, R)]


def main():
    out = dict(K.provenance('paper/analysis/replica_sim.py', [
        'traffic/udp_burst.py: flow_schedule', 'analysis/analyze.py: label_bursts']), simulation=True)
    F, P = ({s: sim(s, m) for s in TRAIN + A + B} for m in ('fifo', 'prio'))
    pick = lambda S, seeds: [S[s] for s in seeds]
    W, D, R = at_onsets(pick(F, A))
    out['check against the paper'] = {
        'build-ups A fifo, B fifo, A prio (paper 656, 669, 650)':
            [sum(len(r['on']) for r in x) for x in (pick(F, A), pick(F, B), pick(P, A))],
        'wait of the probe in hand at onset, ms (paper 21.5)': round(float(np.median(W)) * 1e3, 1),
        'packets it left behind (paper 19)': float(np.median(D)),
        'arrival rate implied by D/W, pkt/s': round(float(np.median(D / W))),
        'age of egress reading, ms (paper 4.0)': round(float(np.median(R + D_PATH)) * 1e3, 1),
        'age of ingress reading, ms (paper 25.0)': round(float(np.median(R + W + D_PATH)) * 1e3, 1)}

    fields = {'depth at dequeue': lambda r, h: trend(r['D'], h, r['rate_hz']),
              'depth at enqueue': lambda r, h: trend(r['A'], h, r['rate_hz']),
              'hop latency': lambda r, h: trend(r['W'] * 750.0, h, r['rate_hz']),
              'fluid, counter at egress (paper 0.856, 0.866)': lambda r, h: fluid(r['Ve'], r['rate_e'], h),
              'fluid, counter at ingress (paper 0.465, 0.660)': lambda r, h: fluid(r['V'], r['rate'], h),
              'fluid, counter at ingress, rolled forward by the probe wait':
                  lambda r, h: fluid(r['V'], r['rate'], h, r['W'])}
    res = {n: [evaluate(pick(F, TRAIN), pick(F, B), lambda r, fn=fn, h=h: fn(r, h), h) for h in HS]
           for n, fn in fields.items()}
    out['F1 at 20 and 50 ms, FIFO, seeds 231-250'] = {n: [round(x[0], 3) for x in v] for n, v in res.items()}
    names = list(fields)
    out['paired differences at 20 and 50 ms, mean and 95% t interval'] = {
        '%s - %s' % (a, b): [paired(x[1], y[1]) for x, y in zip(res[a], res[b])]
        for a, b in ((names[0], names[1]), (names[0], names[2]), (names[3], names[4]), (names[5], names[4]))}

    before = {ms: [] for ms in (5, 12.8, 20, 50)}
    loss, share, n = [], [], 0
    for r in pick(F, A):
        lost = np.sort(r['t'][np.isnan(r['dep'])])
        for o, e in zip(r['on'], r['en']):
            n += 1
            for ms, v in before.items():
                g = int(round((o - ms / 1e3 - r['grid'][0]) / 0.002))
                if g >= 0:
                    v.append(r['Wg'][g])
            q = np.searchsorted(lost, o)
            if q < len(lost) and lost[q] < e:
                loss.append(lost[q] - o)
            share.append(r['tag'][(r['t'] <= o) & (r['dep'] > o)].mean())
    out['what a build-up looks like, FIFO, seeds 201-220'] = {
        'median depth this many ms before the onset': {str(ms): float(np.median(v)) for ms, v in before.items()},
        'build-ups that lose a packet before they end': [len(loss), n],
        'onset to first loss, ms: median, 10th percentile, minimum':
            [round(float(x) * 1e3) for x in (np.median(loss), np.percentile(loss, 10), np.min(loss))],
        'median share of the queued packets at onset that are probes': round(float(np.median(share)), 2)}

    out['genuinely low probe rates (truth from every departure)'] = {}
    for rate in (500.0, 250.0, 100.0, 50.0):
        T, S = ([sim(s, 'fifo', rate, True) for s in x] for x in (TRAIN, A))
        PT, PS = ([sim(s, 'prio', rate) for s in x] for x in (TRAIN, A))
        row = {'probe share of the port': round(rate / (250 + rate), 2),
               'wait at onset, ms': round(float(np.median(at_onsets(S)[0])) * 1e3, 1)}
        for h in HS:
            q = lambda r, h=h: trend(r['D'], h, r['rate_hz'])
            row['%d ms: lane - FIFO, depth at dequeue' % (h * 1e3)] = paired(evaluate(PT, PS, q, h)[1], evaluate(T, S, q, h)[1])
            row['%d ms: egress - ingress counter' % (h * 1e3)] = paired(
                evaluate(T, S, lambda r, h=h: fluid(r['Ve'], r['rate_e'], h), h)[1],
                evaluate(T, S, lambda r, h=h: fluid(r['V'], r['rate'], h), h)[1])
        out['genuinely low probe rates (truth from every departure)']['%d Hz' % rate] = row

    two = {m: [[second_hop(S[s], s + 5000, m == 'prio') for s in x] for x in (TRAIN, A)]
           for m, S in (('fifo', F), ('prio', P))}
    out['a second congested hop, 500 Hz probes, depth at dequeue of hop 1'] = {}
    for h in HS:
        q = lambda r, h=h: trend(r['D'], h, 500.0)
        f_one, p_one = evaluate(pick(F, TRAIN), pick(F, A), q, h), evaluate(pick(P, TRAIN), pick(P, A), q, h)
        f_two, p_two = evaluate(*two['fifo'], q, h), evaluate(*two['prio'], q, h)
        out['a second congested hop, 500 Hz probes, depth at dequeue of hop 1']['%d ms' % (h * 1e3)] = {
            'FIFO F1, one hop and two': [round(f_one[0], 3), round(f_two[0], 3)],
            'lane F1, one hop and two': [round(p_one[0], 3), round(p_two[0], 3)],
            'lane - FIFO, one hop': paired(p_one[1], f_one[1]), 'lane - FIFO, two hops': paired(p_two[1], f_two[1])}
    K.write_result('replica_sim', out)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
