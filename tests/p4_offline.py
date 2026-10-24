#!/usr/bin/env python3
# Offline check of p4/int_burst.p4 with no root and no Mininet: BMv2's
# --use-files mode reads <iface>_in.pcap and writes <iface>_out.pcap.
# A probe goes through "s1" (in p2, out p3) and then "s2" (in p3, out p2),
# and the output is decoded and checked.
# Run from the repo root:  ~/p4dev-python-venv/bin/python tests/p4_offline.py
import os
import struct
import subprocess
import sys
import tempfile
import time

from scapy.all import ICMP, IP, UDP, Ether, Raw, conf, rdpcap, wrpcap

conf.verb = 0

JSON = os.path.abspath('build/int_burst.json')
THRIFT = 9190


def run_switch(workdir, swid, in_port, out_port, routes, pkts):
    os.makedirs(workdir, exist_ok=True)
    wrpcap(os.path.join(workdir, 'p%d_in.pcap' % in_port), pkts)
    wrpcap(os.path.join(workdir, 'p%d_in.pcap' % out_port), [])
    sw = subprocess.Popen(
        ['simple_switch', '--use-files', '3', '--thrift-port', str(THRIFT),
         '-i', '%d@p%d' % (in_port, in_port), '-i', '%d@p%d' % (out_port, out_port), JSON],
        cwd=workdir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(1)
        cmds = 'table_set_default MyEgress.swid MyEgress.add_hop %d\n' % swid
        for prefix, mac, port in routes:
            cmds += 'table_add MyIngress.ipv4_lpm MyIngress.ipv4_forward %s => %s %d\n' % (prefix, mac, port)
        subprocess.run(['scripts/sswitch_cli.sh', '--thrift-port', str(THRIFT)], input=cmds,
                       text=True, check=True, stdout=subprocess.DEVNULL)
        time.sleep(4)
    finally:
        sw.terminate()
        sw.wait()
    # BMv2 writes link type 0 here; the bytes are still Ethernet frames.
    return [Ether(bytes(p)) for p in rdpcap(os.path.join(workdir, 'p%d_out.pcap' % out_port))]


def main():
    probes = [Ether(src='08:00:00:00:01:01', dst='08:00:00:00:01:00') /
              IP(src='10.0.1.1', dst='10.0.2.2') /
              UDP(sport=40000, dport=5000) / Raw(struct.pack('!HHI', 0, 0, seq))
              for seq in (7, 8)]
    other = [Ether(src='08:00:00:00:01:01', dst='08:00:00:00:01:00') /
             IP(src='10.0.1.1', dst='10.0.2.2') / UDP(sport=40000, dport=6000) / Raw(b'x' * 8),
             Ether(src='08:00:00:00:01:01', dst='08:00:00:00:01:00') /
             IP(src='10.0.1.1', dst='10.0.2.2') / ICMP()]
    tmp = tempfile.mkdtemp(prefix='p4off-')
    out1 = run_switch(os.path.join(tmp, 's1'), 1, 2, 3,
                      [('10.0.2.0/24', '08:00:00:00:02:00', 3)], probes + other)
    out2 = run_switch(os.path.join(tmp, 's2'), 2, 3, 2,
                      [('10.0.2.2/32', '08:00:00:00:02:02', 2)], out1)

    ok = len(out2) == 4
    for p in out2:
        ip = p[IP]
        ref = IP(bytes(ip))
        del ref.chksum
        ref = IP(bytes(ref))
        csum_ok = ip.chksum == ref.chksum and ip.len == len(bytes(ip))
        if UDP in p and p[UDP].dport == 5000:
            pl = bytes(p[UDP].payload)
            count, _, seq = struct.unpack('!HHI', pl[:8])
            hops = [struct.unpack('!IIII', pl[8 + 16 * i:24 + 16 * i]) for i in range(count)]
            good = (count == 2 and [h[0] for h in hops] == [2, 1] and p[UDP].chksum == 0
                    and p[UDP].len == 8 + 8 + 32 and ip.ttl == 62 and csum_ok)
            print('probe seq=%d count=%d hops(newest first)=%s ttl=%d ip_len=%d udp_len=%d '
                  'udp_csum=%d ip_csum_ok=%s -> %s' % (seq, count, hops, ip.ttl, ip.len,
                  p[UDP].len, p[UDP].chksum, csum_ok, 'OK' if good else 'FAIL'))
        else:
            good = csum_ok and len(bytes(ip)) == ip.len and ip.ttl == 62
            print('other %s len=%d ttl=%d ip_csum_ok=%s -> %s' % (
                ip.sprintf('%IP.proto%'), ip.len, ip.ttl, csum_ok, 'OK' if good else 'FAIL'))
        ok = ok and good
    print('PASS' if ok else 'FAIL (%d packets out)' % len(out2))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
