"""Turn Shepherd Nova result files into a table and a figure: sensor error against supply voltage.

    python analyze.py <folder or files> [--controls 14 19] [--limit 2.0] [--out analysis]

Reads *.h5 (group "uart") or *.log/*.txt with the UART text. Needs: numpy, h5py, matplotlib.

How a reading is judged, fixed before any data was seen:
- Baseline of each node and channel = its own median temperature at 3.20-3.35 V.
- Error = reading - baseline - change of the control nodes' median nRF52 temperature.
- Fault = |error| above --limit (default 2.0 degC). ADC timeouts count as faults.
- Damaged lines (wrong checksum) and restarts are counted separately, never as sensor faults.
- Analysis stops at 1.80 V, the lowest supply both chips are specified for here.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

CH = ["nRF52 sensor", "MSP430, 1.2 V ref", "MSP430, 2.0 V ref", "MSP430, 2.5 V ref"]
SPEC = [1.7, 1.8, 2.2, 2.7]  # datasheet minimum supply for each channel
V_MIN, V_STEP = 1.80, 0.05
LINE = re.compile(r"\$([BNCM],[^$*\r\n\\]*)\*([0-9A-F]{2})")
START = re.compile(r"\$[BNCM],")


def checksum(s):
    x = 0
    for c in s.encode():
        x ^= c
    return x


def read_text(path):
    """-> text, and for .h5 the testbed time in seconds of every character position (else None)"""
    if path.suffix == ".h5":
        import h5py

        with h5py.File(path, "r") as f:
            if "uart" not in f or "message" not in f["uart"]:
                return "", None
            msg = [m.decode("ascii", "replace") if isinstance(m, bytes) else str(m) for m in f["uart"]["message"][:]]
            pos = np.cumsum([0] + [len(m) for m in msg])
            t = np.asarray(f["uart"]["time"][:], float) / 1e9
            return "".join(msg), lambda i: float(t[np.searchsorted(pos, i, side="right") - 1])
    return path.read_text(encoding="ascii", errors="replace"), None


def parse(text, clock=None):
    """-> node id, rows [time_s, vdd, T_nrf, T12, T20, T25], stats"""
    node, rows, cal, last_n = None, [], None, None
    st = {"bad_lines": max(0, len(START.findall(text)) - len(LINE.findall(text))), "nrf_starts": 0, "msp_boots": set()}
    offset, up_prev = 0.0, 0.0  # only used for plain text logs, where off-time is unknown
    for match in LINE.finditer(text):
        body, cs = match.groups()
        if checksum(body) != int(cs, 16):
            st["bad_lines"] += 1
            continue
        p = body.split(",")
        try:
            if p[0] == "B":
                node = int(p[1])
                st["nrf_starts"] += 1
                offset, last_n = offset + up_prev, None
                up_prev = 0.0
            elif p[0] == "N":
                node = int(p[1])
                up_prev = int(p[2]) / 1000
                raw_t, raw_v = int(p[4]), int(p[5])
                if raw_v < 0:
                    continue
                last_n = [clock(match.start()) if clock else offset + up_prev, raw_v * 3.6 / 4096, raw_t / 4 if raw_t != -999 else np.nan]
                rows.append(last_n + [None] * 3)
            elif p[0] == "C":
                cal = [int(x, 16) for x in p[5:11]]
            elif p[0] == "M":
                st["msp_boots"].add(int(p[1], 16))
                if cal is None or last_n is None or rows[-1][3] is not None:
                    continue
                v = [int(x, 16) for x in p[4:10]]
                t = []
                for r in range(3):
                    lo, hi = cal[2 * r], cal[2 * r + 1]
                    code = v[2 * r]
                    t.append(np.nan if code > 0x0FFF or hi == lo else 30 + (code - lo) * 55 / (hi - lo))
                rows[-1][3:] = t
        except (ValueError, IndexError):
            st["bad_lines"] += 1
    st["msp_boots"] = len(st["msp_boots"])
    return node, rows, st


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--controls", nargs="*", type=int, default=[14, 19])
    ap.add_argument("--limit", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=Path("analysis"))
    a = ap.parse_args()
    files = []
    for i in a.inputs:
        files += sorted(x for x in i.rglob("*") if x.suffix in (".h5", ".log", ".txt")) if i.is_dir() else [i]
    data, stats = {}, {}
    for f in files:
        node, rows, st = parse(*read_text(f))
        if node is None:
            print(f"  {f.name}: no readable lines, skipped")
            continue
        if node in data:
            raise SystemExit(f"Node {node} appears twice ({f.name}). Give one experiment at a time.")
        data[node], stats[node] = rows, st
    ramp = [n for n in data if n not in a.controls]
    ctrl = [n for n in data if n in a.controls]
    if not ramp:
        raise SystemExit("No ramp nodes found.")

    # slow change of the room, from the control nodes (0 if there are none)
    ct, cv = [], []
    for n in ctrl:
        r = np.array([x[:3] for x in data[n]], float)
        if len(r):
            ct += list(r[:, 0]); cv += list(r[:, 2] - np.nanmedian(r[:, 2]))
    ct, cv = np.array(ct), np.array(cv)

    def drift(t):
        if not len(ct):
            return 0.0
        k = np.abs(ct - t) < 60
        return float(np.nanmedian(cv[k])) if k.any() else 0.0

    err = defaultdict(lambda: [[] for _ in CH])  # voltage step -> channel -> [(node, error)]
    for n in ramp:
        rows = data[n]
        base = []
        for c in range(4):
            top = [r[2 + c] - drift(r[0]) for r in rows if 3.20 <= r[1] <= 3.35 and r[2 + c] is not None]
            base.append(np.nanmedian(top) if np.isfinite(np.array(top, float)).any() else np.nan)
        for r in rows:
            step = round(round(r[1] / V_STEP) * V_STEP, 2)
            if step < V_MIN - 1e-9 or abs(r[1] - step) > 0.02:  # skip readings taken while the step changed
                continue
            d = drift(r[0])
            for c in range(4):
                if r[2 + c] is not None and np.isfinite(base[c]):
                    err[step][c].append((n, r[2 + c] - base[c] - d))

    a.out.mkdir(exist_ok=True)
    table = []
    for v in sorted(err, reverse=True):
        for c, name in enumerate(CH):
            e = np.array([x[1] for x in err[v][c]], float)
            if not len(e):
                continue
            fault = ~np.isfinite(e) | (np.abs(np.nan_to_num(e)) > a.limit)
            nodes = defaultdict(list)
            for (n, _), bad in zip(err[v][c], fault):
                nodes[n].append(bad)
            rate = [np.mean(x) for x in nodes.values()]
            table.append([v, name, "yes" if v >= SPEC[c] else "NO", len(nodes), len(e), int(fault.sum()),
                          round(100 * fault.mean(), 2), round(100 * min(rate), 2), round(100 * max(rate), 2),
                          round(float(np.nanmedian(e)), 2) if np.isfinite(e).any() else ""])
    with (a.out / "fault_rate_by_voltage.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["supply_V", "channel", "inside_datasheet_range", "nodes", "readings", "faults", "fault_percent",
                    "lowest_node_percent", "highest_node_percent", "median_error_degC"])
        w.writerows(table)
    with (a.out / "node_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "role", "nrf_readings", "nrf_starts", "msp430_boots_seen", "damaged_lines"])
        for n in sorted(data):
            s = stats[n]
            w.writerow([n, "control" if n in ctrl else "ramp", len(data[n]), s["nrf_starts"], s["msp_boots"], s["bad_lines"]])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    style = [("#444444", "o"), ("#0072B2", "s"), ("#E69F00", "^"), ("#D55E00", "D")]
    for c, name in enumerate(CH):
        t = [r for r in table if r[1] == name]
        ax[0].plot([r[0] for r in t], [r[6] for r in t], color=style[c][0], marker=style[c][1], ms=4, lw=1.3, label=name)
        t = [r for r in t if r[9] != ""]
        ax[1].plot([r[0] for r in t], [r[9] for r in t], color=style[c][0], marker=style[c][1], ms=4, lw=1.3)
        if c:
            for x in ax:
                x.axvline(SPEC[c], color=style[c][0], ls=":", lw=1)
    ax[0].set_ylabel(f"Readings off by more than {a.limit:g} °C (%)"); ax[0].set_ylim(-3, 103)
    ax[1].set_ylabel("Median error (°C)"); ax[1].set_xlabel("Supply voltage (V)"); ax[1].invert_xaxis()
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Dotted lines: datasheet minimum supply of each MSP430 reference", fontsize=9)
    for x in ax:
        x.grid(alpha=.25); x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(a.out / "fault_vs_voltage.png", dpi=300)

    print(f"{len(ramp)} ramp nodes, {len(ctrl)} control nodes. Fault limit {a.limit:g} °C.")
    for c, name in enumerate(CH):
        t = [r for r in table if r[1] == name]
        i, o = [r for r in t if r[2] == "yes"], [r for r in t if r[2] == "NO"]
        pc = lambda q: f"{100 * sum(r[5] for r in q) / sum(r[4] for r in q):.1f}% of {sum(r[4] for r in q)}" if q else "none"
        print(f"  {name:18s} faults inside datasheet range: {pc(i)}; below it: {pc(o)}")
    print("Saved in", a.out)


if __name__ == "__main__":
    main()
