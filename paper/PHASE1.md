# Phase 1: analyses on existing data

Everything here is **exploratory**. It was decided after the data were seen,
under the plan in `paper/ANALYSIS_PLAN.md`, which was committed in `f7badb9`
before any analysis ran. It changes no registered verdict of Milestone 4 or 5.
No run was recorded and nothing needed sudo.

- Evidence order: Milestone 5 first (fresh seeds, clock-gated, pre-specified),
  Milestone 4 where the account was found. Milestone 3 is not used in
  Phase 1.
- Numbers: every number below is read from a file in `paper/results/`. Its
  source is given as `file: key/key/...`. Derived numbers (a difference, a
  product) say how they were derived.
- Terms: "build-up" is a labelled queue build-up (W ≥ Q = 20 packets for at
  least 10 ms, gaps under 100 ms merged). The onset is its start.
- Defaults: unless stated, numbers are at the lower clock-offset bound, with
  the in-hand scorer, at h = 10 (20 ms) and h = 25 (50 ms).

The scripts are in `paper/analysis/` and their tests in `paper/tests/`. Each
script checks that it reproduces the registered numbers it starts from, and
every one did exactly (the `reproduction` keys of each file). Reproduce from
the repository root, one at a time (`.venv/bin/python paper/analysis/<name>.py`):
`margins`, `holm`, `age_model`, `anchor`, `fig_anchor`, `missing`, `curves`,
`fig_curves`, `baselines`, `burstdef`, `sampling`.

---

## 1. Age model

**Derivation.** For each build-up, take the newest probe in hand before the
onset. Its reading's age at the onset splits into:
- R, the time since its report arrived;
- d, the path delay from s1's egress to the collector;
- W, its stay at s1, for a reading taken at ingress.

So a reading taken at egress is R + d old, and one taken at ingress is
R + d + W.

**Prediction.** It is built from a-priori terms only:
- d̂ = 2.12 ms, the median path delay over all probes;
- R̂ = 1 ms, half the probe period;
- Ŵ = Q/μ = 26.7 ms.

**Fit on Milestone 5 Campaign A.** The predicted median ages, against the
measured ones:

| Cell | Predicted (ms) | Measured (ms) |
|---|---|---|
| FQ | 3.12 | 4.03 |
| PA | 3.84 | 4.79 |
| PQ | 5.14 | 5.30 |
| FA | 29.78 | 24.97 |

The egress-read and lane cells are within 1 ms, and the ingress-read cell is
4.8 ms too old. Each cell's error is the same within 0.32 ms on Milestone 4's
test seeds and on Campaign B. There, FA-egress is measured equal to FQ (4.10 ms), as a reading
taken at egress must be.

**Where the error comes from.** The components at the onsets name the two
terms:
- R is 1.84 ms, not 1. The onset sits on a 2 ms grid at or after the reading
  that defines it, so the newest report in hand is usually the one before.
- W is 21.5 ms, not Q/μ. The probe in hand at an onset had read 19 packets
  (median; p10 18) and left a queue that was still filling. It had waited
  behind about 16 packets (21.5 ms × 750 pkt/s), not 20. The planned
  empirical estimate, the median stay of all probes reading Q − 1 (27.2 ms),
  is worse, because it mixes filling and draining queues.

At the upper bound the egress cells are predicted within 0.1 ms (FQ 1.33
against 1.41). PQ is 1.8 ms too young there, because its last data departure
is 3.1 ms old at the onsets, not 2.

**The send-time anchor.** A probe sent at s is in hand at s + L, with
L = a + W + d. The registered scorer needs L < o − s ≤ hΔ, so in effect
W + d < hΔ. In FIFO, the probes sent in the 20 ms before an onset have a median
L of 28.3 ms, while their reading is 2.1 ms old when in hand (d). The anchor
charges the wait W against the window although the reading is fresh. As a
result, 1 of 656 build-ups had such a probe in hand in time, against 648 of 650
in prio, where L = 3.1 ms. With a 50 ms window it is 654 of 656. The model puts
the FIFO threshold at h* = (a + W + d)/Δ = 14.4 (29 ms) with W = Q/μ, or
(0.10 + 21.49 + 2.12)/2 = 11.9 (24 ms) with the W measured at onsets. Item 2
measures where it really is.

**Sentence it supports:** *"A reading taken at egress is about one path delay
old when in hand; one taken at ingress is older by the probe's own queue wait.
On fresh seeds this predicts the median age at the onsets within 1 ms for
every egress-read or lane cell. For the ingress-read cell it is within 5 ms:
the probe in hand at an onset has waited 21 ms behind a filling queue, not
Q/μ = 27 ms. The same wait, charged against a window counted from the send
time, is the apparent lag."*

Sources: `age_model.json`:
- `sets/<set>/cells/<cell>/{lo,hi}/{predicted,measured_median,error}`;
- `sets/<set>/modes/<mode>/by_bound/<b>/{a_priori,at_onsets,window,h_star}`;
- `reproduction_exact` (measured ages = `data/m4-explore.json`,
  `data/m5-result.json`, `data/m5b-result.json`).
