"""Made-up logs with a known answer: only the 2.5 V channel fails, and only below 2.6 V."""
import pathlib, subprocess, sys, csv, tempfile
import numpy as np, h5py
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sim_msp430 import TLV, code, vsens
R = pathlib.Path(__file__).parent.parent; rng = np.random.default_rng(1)
def L(b):
    x = 0
    for c in b.encode(): x ^= c
    return f"${b}*{x:02X}\n"
lv = [round(3.3-.05*i, 2) for i in range(66)]; lv = lv + [round(.05*i, 2) for i in range(66)]
with tempfile.TemporaryDirectory() as d:
    d = pathlib.Path(d)
    for n in (2, 4, 5, 14, 19):
        out, tt, on, boot, seq, up, off = [], [], False, 0, 0, 0., rng.normal(0, 3)
        for k in range(2640*2):
            t = k/2; V = 3.3 if n >= 14 else lv[int(t//10) % 132]
            if on and V < 1.641: on = False
            if not on and V >= 1.802:
                on = True; boot += 1; seq = 0; up = 0.; out += [L(f"B,{n},00000000")]
            if not on: continue
            room = 25 + off + 6*t/2640; up += .5
            if seq % 16 == 0: out.append(L("C," + ",".join(f"{x:04X}" for x in [boot, 2]+TLV)))
            out.append(L(f"N,{n},{int(up*1000)},{seq},{int(round((room+rng.normal(0,.1))*4))},{int(V/3.6*4096)}"))
            c = []
            for r in (1.2, 2., 2.5):
                T = room + rng.normal(0, .2) + (20 if r == 2.5 and V < 2.6 else 0)
                c += [code(vsens(T), r), 0]
            s = L("M," + ",".join(f"{x:04X}" for x in [boot, seq, 0]+c))
            if k % 500 == 499: s = s[:20] + "#" + s[21:]          # damaged line
            out.append(s); seq += 1; tt += [t]*(len(out)-len(tt))
        txt, ts = "".join(out).encode(), np.repeat(tt, [len(x) for x in out])
        chunks = [txt[i:i+37] for i in range(0, len(txt), 37)]; ts = ts[::37][:len(chunks)]   # split mid-line
        with h5py.File(d/f"sheep{n:02d}.h5", "w") as f:
            g = f.create_group("uart"); g["time"] = ((1.8e9 + ts)*1e9).astype("u8"); g.create_dataset("message", data=[c.decode() for c in chunks], dtype=h5py.string_dtype())
    print(subprocess.run([sys.executable, R/"analyze.py", d, "--out", d/"o"], check=True, capture_output=True, text=True).stdout)
    rows = list(csv.DictReader(open(d/"o/fault_rate_by_voltage.csv")))
    for r in rows:
        bad = "2.5" in r["channel"] and float(r["supply_V"]) < 2.599
        assert (float(r["fault_percent"]) == 100) if bad else (float(r["fault_percent"]) < .5), r
    assert len({r["supply_V"] for r in rows}) == 31
    ns = list(csv.DictReader(open(d/"o/node_summary.csv"))); print(ns[0], ns[-1])
    assert int(ns[0]["damaged_lines"]) > 0 and int(ns[0]["nrf_starts"]) == 3
    pathlib.Path("/tmp/fig.png").write_bytes((d/"o/fault_vs_voltage.png").read_bytes())
print("ANALYSIS OK")
