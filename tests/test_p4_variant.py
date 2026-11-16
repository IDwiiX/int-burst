#!/usr/bin/env python3
# Milestone 5, Campaign B: the changed data-plane program is p4/int_burst.p4
# with p4/arr_at_egress.patch applied (make p4-egress). Checks, with no root
# and no switch running: the Milestone 4 program is the one Milestone 4
# recorded with, the patch applies and compiles, the compiled programs differ
# only where the patch says, and the generated topology loads the variant.
#   .venv/bin/python tests/test_p4_variant.py        (needs p4c-bm2-ss and patch)
import hashlib
import json
import os
import subprocess

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sha = lambda p: hashlib.sha256(open(os.path.join(REPO, p), 'rb').read()).hexdigest()
load = lambda p: json.load(open(os.path.join(REPO, p)))

# The source of the Milestone 4 campaign (unchanged since commit 0cffba9).
assert sha('p4/int_burst.p4') == '7953b2b7f163c15730c6f972a20d8e98c15d5c1c8d62732cda9ca3c8b9db7514'

subprocess.run(['make', '-s', 'p4', 'p4-egress'], cwd=REPO, check=True)
base, var = load('build/int_burst.json'), load('build/int_burst_egress.json')

# The same registers under the same control-plane names: the control scripts
# (shape_queue.sh, s1_state.sh) work on both programs unchanged.
regs = lambda j: sorted((r['name'], r['size'], r['bitwidth']) for r in j['register_arrays'])
assert regs(base) == regs(var) and ('MyIngress.arr_cnt', 512, 32) in regs(var)

# The hop record keeps its 32 bytes; the spare 16 bits become arr_since.
hop = lambda j: [tuple(f[:2]) for f in next(h for h in j['header_types'] if h['name'] == 'hop_t')['fields']]
assert sum(b for _, b in hop(var)) == 256 and len(hop(base)) == len(hop(var))
assert [(a, b) for a, b in zip(hop(base), hop(var)) if a != b] == [(('spare', 16), ('arr_since', 16))]


def register_users(j, reg):
    """{(pipeline, action): [primitive ops touching the register]}"""
    out = {}
    for a in j['actions']:
        ops = [p['op'] for p in a['primitives'] if '"%s"' % reg in json.dumps(p)]
        for pl in j['pipelines']:
            if ops and any(a['name'] in t['actions'] for t in pl['tables']):
                out[pl['name'], a['name']] = ops
    return out


at_ingress = {('ingress', 'MyIngress.count_data'): ['register_read', 'register_write'],
              ('ingress', 'MyIngress.sense_arrivals'): ['register_read']}
assert register_users(base, 'MyIngress.arr_cnt') == at_ingress
# The variant only adds one read of the counter, in the action that writes the hop.
assert register_users(var, 'MyIngress.arr_cnt') == {**at_ingress, ('egress', 'MyEgress.add_hop'): ['register_read']}
# Every other register is used by the same actions in the same way.
for name, _, _ in regs(base):
    if name != 'MyIngress.arr_cnt':
        assert register_users(base, name) == register_users(var, name), name
# Same tables, same actions, same parser and deparser.
names = lambda j, k: sorted(x['name'] for x in j[k])
assert names(base, 'actions') == names(var, 'actions') and names(base, 'parsers') == names(var, 'parsers')
assert [[t['name'] for t in pl['tables']] for pl in base['pipelines']] == \
       [[t['name'] for t in pl['tables']] for pl in var['pipelines']]

# The generated topology: the same as topo/, with both switches on the variant.
topo, ref = load('build/topo-egress/topology.json'), load('topo/topology.json')
assert topo['hosts'] == ref['hosts'] and topo['links'] == ref['links']
for sw in ('s1', 's2'):
    assert topo['switches'][sw]['runtime_json'] == 'build/topo-egress/%s-runtime.json' % sw
    assert {k: v for k, v in topo['switches'][sw].items() if k != 'runtime_json'} == \
           {k: v for k, v in ref['switches'][sw].items() if k != 'runtime_json'}
    rt, rref = load('build/topo-egress/%s-runtime.json' % sw), load('topo/%s-runtime.json' % sw)
    assert rt['bmv2_json'] == 'build/int_burst_egress.json' and rt['p4info'] == 'build/int_burst_egress.p4info.txtpb'
    assert rref['bmv2_json'] == 'build/int_burst.json'
    assert {k: v for k, v in rt.items() if k not in ('bmv2_json', 'p4info')} == \
           {k: v for k, v in rref.items() if k not in ('bmv2_json', 'p4info')}
    assert os.path.exists(os.path.join(REPO, rt['bmv2_json'])) and os.path.exists(os.path.join(REPO, rt['p4info']))
print('ok')
