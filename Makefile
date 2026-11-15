# Build:  make            (P4 + XDP object + skeleton + collector)
# Run:    make run        (Mininet + BMv2, needs sudo and the p4dev venv active)
P4C      ?= p4c-bm2-ss
CLANG    ?= clang
CC       ?= gcc
# /usr/sbin/bpftool is Ubuntu's wrapper and fails on the WSL kernel.
BPFTOOL  ?= /usr/lib/linux-tools/6.8.0-147-generic/bpftool
BUILD    := build

all: p4 collector

p4: $(BUILD)/int_burst.json

$(BUILD)/int_burst.json: p4/int_burst.p4 | $(BUILD)
	$(P4C) --p4v 16 --p4runtime-files $(BUILD)/int_burst.p4info.txtpb -o $@ $<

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

.PHONY: all p4 bpf collector run run-debug stop venv venv-ml clean
