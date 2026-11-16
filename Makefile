# Build:  make            (P4 + XDP object + skeleton + collector)
# Run:    make run        (Mininet + BMv2, needs sudo and the p4dev venv active)
P4C      ?= p4c-bm2-ss
CLANG    ?= clang
CC       ?= gcc
# /usr/sbin/bpftool is Ubuntu's wrapper and fails on the WSL kernel. The
# linux-tools directory changes name with every package update: take the newest.
BPFTOOL  ?= $(lastword $(sort $(wildcard /usr/lib/linux-tools/*/bpftool)))
BUILD    := build

all: p4 collector

p4: $(BUILD)/int_burst.json

$(BUILD)/int_burst.json: p4/int_burst.p4 | $(BUILD)
	$(P4C) --p4v 16 --p4runtime-files $(BUILD)/int_burst.p4info.txtpb -o $@ $<

# Milestone 5, Campaign B (data/m5-prereg.md, amendment of 2026-11-17): the
# program that also reads the arrival counter at the probe's egress. It is
# p4/int_burst.p4 with p4/arr_at_egress.patch applied; the Milestone 4 program
# itself is not edited. tests/test_p4_variant.py compares the two.
p4-egress: $(BUILD)/int_burst_egress.json $(BUILD)/topo-egress/topology.json

$(BUILD)/int_burst_egress.p4: p4/int_burst.p4 p4/arr_at_egress.patch | $(BUILD)
	patch -s -o $@ p4/int_burst.p4 p4/arr_at_egress.patch

$(BUILD)/int_burst_egress.json: $(BUILD)/int_burst_egress.p4
	$(P4C) --p4v 16 --p4runtime-files $(BUILD)/int_burst_egress.p4info.txtpb -o $@ $<

# topo/ with both switches loading that program.
$(BUILD)/topo-egress/topology.json: topo/topology.json topo/s1-runtime.json topo/s2-runtime.json
	mkdir -p $(BUILD)/topo-egress
	for f in topology s1-runtime s2-runtime; do \
		sed -e 's|build/int_burst\.|build/int_burst_egress.|g' \
		    -e 's|topo/\(s[12]-runtime\)|build/topo-egress/\1|g' \
		    topo/$$f.json > $(BUILD)/topo-egress/$$f.json || exit 1; \
	done

bpf: $(BUILD)/int_sink.bpf.o

# Plain UAPI headers instead of vmlinux.h; the multiarch path is for asm/types.h.
$(BUILD)/int_sink.bpf.o: xdp/int_sink.bpf.c xdp/int_sink.h | $(BUILD)
	$(CLANG) -O2 -g -Wall -target bpf -I/usr/include/x86_64-linux-gnu -Ixdp -c $< -o $@

$(BUILD)/int_sink.skel.h: $(BUILD)/int_sink.bpf.o
	$(BPFTOOL) gen skeleton $< name int_sink > $@

collector: $(BUILD)/collector

$(BUILD)/collector: collector/collector.c collector/csv_row.h xdp/int_sink.h $(BUILD)/int_sink.skel.h
	$(CC) -O2 -g -Wall -Wextra -I$(BUILD) -Ixdp -Icollector $< -o $@ -lbpf -lelf -lz

# The XDP program and the collector's CSV writer compiled as a normal program
# with stubbed BPF helpers, for tests/test_parser.py (no root, no kernel).
$(BUILD)/parse_harness: tests/parse_harness.c tests/stubs/bpf/bpf_helpers.h xdp/int_sink.bpf.c \
		xdp/int_sink.h collector/csv_row.h | $(BUILD)
	$(CC) -O1 -g -Wall -Wextra -Itests/stubs -I/usr/include/x86_64-linux-gnu -Ixdp -Icollector $< -o $@

$(BUILD):
	mkdir -p $@

# --fast: no per-packet switch logging, pcap or nanolog. Use run-debug to get
# logs/sN.log and pcaps/ back when debugging the P4 program.
run: p4
	mkdir -p logs pcaps data
	sudo "PATH=$(PATH)" python3 utils/run_exercise.py -t topo/topology.json \
		-j $(BUILD)/int_burst.json -b simple_switch_grpc -l logs -p pcaps --fast

run-debug: p4
	mkdir -p logs pcaps data
	sudo "PATH=$(PATH)" python3 utils/run_exercise.py -t topo/topology.json \
		-j $(BUILD)/int_burst.json -b simple_switch_grpc -l logs -p pcaps

# Campaign B and seed 200: the testbed with the changed program.
run-egress: p4-egress
	mkdir -p logs pcaps data
	sudo "PATH=$(PATH)" python3 utils/run_exercise.py -t $(BUILD)/topo-egress/topology.json \
		-j $(BUILD)/int_burst_egress.json -b simple_switch_grpc -l logs -p pcaps --fast

stop:
	sudo "PATH=$(PATH)" `which mn` -c

venv: .venv/bin/python

.venv/bin/python:
	/usr/bin/python3 -m venv .venv
	.venv/bin/pip install -q numpy pandas matplotlib

# Milestone 3 (offline learned predictors). Versions are the ones the results
# in data/m3-*.json were produced with.
venv-ml: .venv/bin/python
	.venv/bin/pip install -q scikit-learn==1.9.1 lightgbm==4.7.0 nbformat nbclient ipykernel
	.venv/bin/pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

clean:
	rm -rf $(BUILD)

.PHONY: all p4 p4-egress bpf collector run run-egress run-debug stop venv venv-ml clean
