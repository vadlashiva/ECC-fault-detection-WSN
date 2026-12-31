#!/usr/bin/env python3
"""Run the ECC benchmark on FIT IoT-LAB M3 nodes and compute latency, memory and energy per reading.
Usage (IoT-LAB JupyterLab terminal):  python3 ecc_run.py [--nodes 3] [--site grenoble]
       re-analyse a finished run:     python3 ecc_run.py --analyse EXP_ID"""
import argparse, json, os, re, statistics as st, subprocess as sp, sys, time
a = argparse.ArgumentParser(); a.add_argument('--nodes', type=int, default=3); a.add_argument('--site', default='grenoble')
a.add_argument('--minutes', type=int, default=10); a.add_argument('--user', required=True); a.add_argument('--analyse', type=int)
a = a.parse_args(); here = os.path.dirname(os.path.abspath(__file__)); host = f'{a.user}@{a.site}.iot-lab.info'
def sh(*c, **k): return sp.run(c, check=True, text=True, stdout=sp.PIPE, **k).stdout
def ssh(cmd, **k): return sh('ssh', '-o', 'BatchMode=yes', host, cmd, **k)

# runs on the site's frontend, so serial and power timestamps share the site's clock
CAPTURE = r'''
import socket, sys, threading, time
def cap(n):
    s = None
    for _ in range(30):
        try: s = socket.create_connection((n, 20000), 5); break
        except OSError: time.sleep(2)
    if s is None: print(f"{time.time():.6f};{n};ERROR no serial", flush=True); return
    s.settimeout(1); buf = b""; begun = False; end = time.time() + 420; last = 0
    while time.time() < end:
        if not begun and time.time() - last > 3: s.sendall(b"g\n"); last = time.time()
        try: d = s.recv(4096)
        except socket.timeout: continue
        if not d: break
        t = time.time(); buf += d
        while b"\n" in buf:
            l, buf = buf.split(b"\n", 1); l = l.decode(errors="replace").strip()
            if l.startswith("ECC,") and "ready" not in l: begun = True
            print(f"{t:.6f};{n};{l}", flush=True)
            if l == "ECC,done": return
T = [threading.Thread(target=cap, args=(n,)) for n in sys.argv[1:]]
[t.start() for t in T]; [t.join() for t in T]
'''
def run():
    sh('iotlab-profile', 'addm3', '-n', 'ecc_pwr', '-p', 'dc', '-current', '-voltage', '-power', '-period', '1100', '-avg', '4')
    out = sh('iotlab-experiment', 'submit', '-n', 'ecc_bench', '-d', str(a.minutes), '-l',
             f'{a.nodes},archi=m3:at86rf231+site={a.site},{here}/ecc_bench.elf,ecc_pwr')
    eid = json.loads(out)['id']; print('experiment', eid, '- waiting for nodes ...', flush=True)
    sh('iotlab-experiment', 'wait', '-i', str(eid), '--timeout', '900')
    js = json.loads(sh('iotlab-experiment', 'get', '-i', str(eid), '-n'))
    nodes = sorted(x['network_address'].split('.')[0] for x in js['items']); print('nodes', nodes, flush=True); time.sleep(5)
    with open(f'ecc_serial_{eid}.log', 'w') as f:
        p = sp.Popen(['ssh', '-o', 'BatchMode=yes', host, 'python3', '-u', '-', *nodes], stdin=sp.PIPE, stdout=sp.PIPE, text=True)
        p.stdin.write(CAPTURE); p.stdin.close()
        for l in p.stdout: f.write(l); print(l.split(';', 1)[-1].rstrip(), flush=True)
        p.wait()
    time.sleep(3)
    for n in nodes:
        open(f'ecc_power_{eid}_{n}.oml', 'w').write(ssh(f'cat ~/.iot-lab/{eid}/consumption/{n.replace("-", "_")}.oml'))
    sp.run(['iotlab-experiment', 'stop', '-i', str(eid)], stdout=sp.DEVNULL)
    return eid
def analyse(eid):
    res = {}; ev = {}
    for l in open(f'ecc_serial_{eid}.log'):
        t, n, m = l.rstrip('\n').split(';', 2); ev.setdefault(n, []).append((float(t), m))
    for n, E in sorted(ev.items()):
        r = dict(raw=[m for _, m in E if m.startswith('ECC,') and not re.match('ECC,(start|stop|ready)', m)]); P = []
        for l in open(f'ecc_power_{eid}_{n}.oml'):
            c = l.split()
            if len(c) == 8 and c[1] == '1' and c[3].isdigit(): P.append((int(c[3]) + int(c[4]) * 1e-6, float(c[5])))
        # the power meter's clock can differ from the frontend's: shift the serial log so that all idle phases fall on low power
        idle = []; q = None
        for t, m in E:
            if m == 'ECC,start,idle': q = t
            elif m.startswith('ECC,stop,idle'): idle.append((q, t))
        import bisect, itertools
        T = [p[0] for p in P]; C = [0] + list(itertools.accumulate(p[1] for p in P)); best = (9e9, 0)
        def cost(o):
            c = 0
            for u, v in idle:
                i, j = bisect.bisect(T, u + .3 + o), bisect.bisect(T, v - .3 + o)
                if j - i < 900: return 9e9
                c += (C[j] - C[i]) / (j - i) / len(idle)
            return c
        for k in range(-6000, 6001): best = min(best, (cost(k * .05), k * .05))
        lo = [k * .05 for k in range(-6000, 6001) if cost(k * .05) < best[0] * 1.002]; off = (lo[0] + lo[-1]) / 2
        r['clock_offset_s'] = off; r['clock_offset_range_s'] = lo[-1] - lo[0]; E = [(t + off, m) for t, m in E]
        ph = {}; t0 = None
        for t, m in E:
            if m.startswith('ECC,start'): t0 = t
            g = re.match(r'ECC,stop,(\w+),readings=(\d+),us=(\d+)', m)
            if g and t0:
                w = [p for s, p in P if t0 + 1 < s < t - 1]
                if len(w) > 100: ph.setdefault(g[1], []).append((st.mean(w), int(g[2]), int(g[3])))
        r['power_samples'] = len(P); mW = {k: 1e3 * st.mean(x[0] for x in v) for k, v in ph.items()}
        r['power_mW'] = mW; r['power_cycle_sd_mW'] = {k: 1e3 * st.pstdev([x[0] for x in v]) for k, v in ph.items()}; r['cycles'] = {k: len(v) for k, v in ph.items()}
        us = {k: sum(x[2] for x in v) / sum(x[1] for x in v) for k, v in ph.items() if k != 'idle'}; r['us_per_reading'] = us
        for k in ('ecc', 'median'):
            if k in us and 'idle' in mW:
                net = us[k] - us.get('loop', 0)
                r[f'{k}_uJ_total'] = net * mW[k] * 1e-3; r[f'{k}_uJ_above_idle'] = net * (mW[k] - mW['idle']) * 1e-3
        res[n] = r
    json.dump(res, open(f'ecc_results_{eid}.json', 'w'), indent=1)
    print('\n==== RESULTS', eid)
    for n, r in res.items():
        print(n); [print('  ', m) for m in r['raw']]
        for k, v in r.items():
            if k != 'raw': print('  ', k, {x: round(y, 4) for x, y in v.items()} if isinstance(v, dict) else (round(v, 4) if isinstance(v, float) else v))
analyse(a.analyse or run())
