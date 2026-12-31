import re, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from sim_msp430 import MSP, TLV
from sim_nrf52 import NRF
R = pathlib.Path(__file__).parent.parent
def ok(l):
    m = re.fullmatch(rb"\$([^*]+)\*([0-9A-F]{2})\n", l); x = 0
    for c in m[1]: x ^= c
    assert x == int(m[2], 16), l
    return m[1].decode().split(",")
def msp(vcc, sec=2.2, **k):
    s = MSP(R/"voltage_sweep_msp430.elf", vcc=lambda t: vcc, **k); s.run(sec); return s
def T(code, lo, hi): return 30 + (code-lo)*55/(hi-lo)

s = msp(3.3); L = [ok(l) for l in bytes(s.tx).splitlines(True)[:-1]]
print(bytes(s.tx).decode())
assert L[0][0] == "C" and [int(x, 16) for x in L[0][3:]] == TLV
M = [l for l in L if l[0] == "M"]; assert len(M) >= 4 and [int(l[2], 16) for l in M] == list(range(len(M)))
assert all(int(l[1], 16) == 1 and int(l[3], 16) == 0 for l in M)
c = [int(x, 16) for x in M[1][4:]]
for i in range(3): assert abs(T(c[2*i], *TLV[2+2*i:4+2*i]) - 25) < 1.0
assert abs(c[5]/4096*2.5*2 - 3.3) < .01
assert not any(0xFF80 <= a < 0xFF90 for a, _ in s.writes) and s.m[0xFF80:0xFF90] == bytes(16)
print("MSP430 3.3 V ok")
s = msp(2.4); c = [int(x, 16) for x in ok(bytes(s.tx).splitlines(True)[2])[4:]]
print("2.4 V, references 1.2/2.0/2.5 V ->", [round(T(c[2*i], *TLV[2+2*i:4+2*i]), 1) for i in range(3)], "degC (model, not a prediction)")

s = msp(3.3, 10.0); data = bytes(s.tx)
rx = [(20000 + i*1042, b) for i, b in enumerate(data)]
n = NRF(R/"voltage_sweep_nrf52.elf", rx=rx, temp=26.25, reason=4); n.run(10.0)
out = bytes(n.tx).splitlines(True); P = [ok(l) for l in out if l.endswith(b"\n")]
print(b"".join(out[:7]).decode()); print("lost bytes", n.lost, "| CPU asleep %.1f%%" % (n.sleep/n.us*100))
assert P[0] == ["B", "0", "00000004"]
N = [p for p in P if p[0] == "N"]; assert [int(p[3]) for p in N] == list(range(len(N))) and len(N) in (19, 20)
assert all(p[4] == "105" and abs(int(p[5])*3.6/4096-3.3) < .002 for p in N)
assert [int(p[2]) for p in N][:3] == [500, 1000, 1500]
fw = [l for l in out if l[1:2] in b"MC"]; want = data.splitlines(True)
assert fw == want[:len(fw)] and len(fw) >= len(want)-3 and n.lost == 0, (len(fw), len(want))
assert n.io[0x4000C520] == 0x100 and n.gpio.get(0x700 + 17*4) == 3 << 2
print("nRF52840 ok, forwarded", len(fw), "of", len(want), "MSP430 lines unchanged")

from shepherd_core.fw_tools import patcher, validation
import shutil, tempfile
for f, chk in (("nrf52", validation.is_elf_nrf52), ("msp430", validation.is_elf_msp430)):
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d)/f"{f}.elf"; shutil.copy(R/f"voltage_sweep_{f}.elf", p)
        assert chk(p), f; assert patcher.read_uid(p) == 0
        q = patcher.modify_uid(p, 1234); assert patcher.read_uid(q if q else p) == 1234
        print(f, "accepted and node id patched by shepherd-core")
        if f == "nrf52":
            n = NRF(q or p); n.run(.6); assert b"$B,1234," in n.tx
print("ALL OK")
