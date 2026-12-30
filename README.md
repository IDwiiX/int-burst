# int-burst

Code and data for the paper **Where and When: The Freshness of In-Band Telemetry
for Warning of Queue Build-ups** by Mohamed Ali Kabiri and Youngjoon Won
(Hanyang University).

In-band network telemetry (INT) probes carry the depth of each queue they cross,
which makes them a natural input for warning of a queue build-up before it
crosses the threshold. A probe that waits in a congested FIFO queue arrives
late, which suggests that probes need a priority lane. On a P4 software testbed,
we show that this lateness comes mostly from how warnings are scored, not from
stale information.

This repository holds the testbed, the run metadata, the frozen thresholds and
models, the result files, and the scripts behind every number and figure in the
paper.

## Layout

| Path | Contents |
|---|---|
| `p4/`, `topo/`, `control/` | P4 program for BMv2, two-switch topology, queue shaping |
| `xdp/`, `collector/` | XDP sink and collector: one CSV row per probe per hop |
| `traffic/`, `scripts/` | probe sender, background traffic, recording campaigns, clock checks |
| `analysis/` | labels, baselines and learned predictors |
| `data/` | run metadata, frozen thresholds and models, result files |
| `paper/` | paper source, its analysis scripts, results and figures |
| `tests/`, `paper/tests/` | tests |
| `SPEC.md`, `data/m5-prereg.md` | study plans, pre-registrations and dated amendments |
| `docs/runbook.md` | step-by-step commands for every milestone |
| `report/` | earlier project report |
| `utils/` | from p4lang/tutorials, Apache-2.0 (see `NOTICE`) |

The paper's three stages are the project's milestones: E1 is Milestone 3, E2 is
Milestone 4 and E3 is Milestone 5.

## Build the paper

No root needed. Requires Python 3, and LaTeX with `acmart` and `latexmk`.

```
make venv venv-ml    # Python environment in .venv
make -C paper        # numbers, figures and both PDFs into paper/build/
```

`paper-named.pdf` shows the authors; `paper-anon.pdf` is the double-blind
version. Every number and figure is generated from the result files.

Tests:

```
for t in paper/tests/test_*.py; do .venv/bin/python $t; done
```

## Re-run the experiments

Recording needs Linux with root, Mininet, BMv2 (`simple_switch_grpc`), p4c,
clang, libbpf, bpftool and iperf3. The paper's runs were recorded on one laptop
under WSL2.

```
make          # P4 program, XDP sink and collector
make run      # start the testbed (Mininet CLI)
```

The commands for each campaign and analysis are in
[docs/runbook.md](docs/runbook.md). The raw per-probe CSVs of the paper's
184 runs (about 1.2 GB) are not in this repository. `scripts/package_data.sh`
packs them, with checksums; the archive is at
[doi.org/10.5281/zenodo.25808532](https://doi.org/10.5281/zenodo.25808532).

## Pre-registration

Each milestone's thresholds and models were frozen and committed before its test
runs were read, and the evaluation scripts refuse to run if a frozen file has
changed. The plans and every dated change are in `SPEC.md` and
`data/m5-prereg.md`.
