"""Minimal MSP430 instruction simulator with models of the peripherals the firmware uses."""
import struct
from elftools.elf.elffile import ELFFile

TLV = [0x8000, 0x0000]            # gain 1.0, offset 0
def code(v, ref): return max(0, min(4095, int(v / ref * 4096)))
def vsens(t): return 0.700 + 0.0025 * t
for _r in (1.2, 2.0, 2.5): TLV += [code(vsens(30), _r), code(vsens(85), _r)]

class MSP:
    def __init__(s, elf, vcc=lambda t: 3.3, temp=25.0, headroom=0.2, persistent=None):
        s.m = bytearray(65536); s.vcc = vcc; s.temp = temp; s.headroom = headroom
        with open(elf, "rb") as f:
            e = ELFFile(f)
            for seg in e.iter_segments():
                if seg["p_type"] == "PT_LOAD" and seg["p_filesz"]:
                    s.m[seg["p_paddr"]:seg["p_paddr"]+seg["p_filesz"]] = seg.data()
        for i, w in enumerate(TLV): struct.pack_into("<H", s.m, 0x1A16+2*i, w)
        s.r = [0]*16; s.cyc = 0; s.tx = bytearray(); s.io = {}; s.writes = []
        s.tx_free = 0
        s.r[0] = s.m[0xFFFE] | s.m[0xFFFF] << 8
    # -- peripherals, 1 MHz cpu -> cyc = us
    def t(s): return s.cyc / 1e6
    def ioread(s, a):
        if a == 0x0350: return (s.cyc // 8) & 0xFFFF
        if a == 0x05DC: return 2 if s.cyc >= s.tx_free else 0
        if a == 0x01B0:
            v = s.io.get(a, 0); return v | (0x1000 if v & 1 else 0)
        if a == 0x019E: return 2
        if a == 0x080C: return 1 if s.io.get(0x0800, 0) & 3 == 3 else 0
        if a == 0x0860:
            ref = [1.2, 2.0, 2.5][s.io[0x01B0] >> 4 & 3]
            real = min(ref, s.vcc(s.t()) - s.headroom)      # reference collapses without headroom
            ch = s.io[0x0820] & 31
            assert s.io[0x0820] >> 8 & 15 == 1 and s.io[0x0806] & 0xC0 == 0xC0
            return code(vsens(s.temp) if ch == 30 else s.vcc(s.t())/2, real)
        return s.io.get(a, 0)
    def iowrite(s, a, v):
        s.writes.append((a, v)); s.io[a] = v
        if a == 0x05CE:
            assert s.io.get(0x05C0) == 0x0080 and not s.io.get(0x0130, 1) & 1
            assert s.cyc >= s.tx_free, "UART overrun"
            s.tx.append(v & 255); s.tx_free = s.cyc + 1042
    def rd(s, a, b):
        a &= 0xFFFF
        if a < 0x1000:
            if b: 
                return s.io.get(a, 0) & 255
            return s.ioread(a)
        if not b: assert a % 2 == 0
        return s.m[a] if b else s.m[a] | s.m[a+1] << 8
    def wr(s, a, v, b):
        a &= 0xFFFF
        if a < 0x1000: s.iowrite(a, v & (255 if b else 0xFFFF)); return
        assert 0x1C00 <= a < 0x2C00 or (0x4000 <= a < 0x6000), hex(a)
        s.m[a] = v & 255
        if not b: assert a % 2 == 0; s.m[a+1] = v >> 8 & 255
    def fetch(s):
        v = s.m[s.r[0]] | s.m[s.r[0]+1] << 8; s.r[0] += 2; return v
    def flags(s, c, z, n, v): s.r[2] = s.r[2] & ~0x107 | c | z << 1 | n << 2 | v << 8
    def src(s, reg, As, b):
        if reg == 3: return [0, 1, 2, 0xFF if b else 0xFFFF][As], None
        if reg == 2 and As >= 2: return [4, 8][As-2], None
        if As == 0: return s.r[reg] & (255 if b else 0xFFFF), ("r", reg)
        if As == 1:
            base = 0 if reg == 2 else s.r[0] if reg == 0 else s.r[reg]
            a = (s.fetch() + base) & 0xFFFF; return s.rd(a, b), ("m", a)
        a = s.r[reg]; v = s.rd(a, b)
        if As == 3: s.r[reg] = (a + (1 if b and reg not in (0, 1) else 2)) & 0xFFFF
        return v, ("m", a)
    def put(s, d, v, b):
        if d[0] == "r":
            if d[1] != 3: s.r[d[1]] = v & (255 if b else 0xFFFF)
        else: s.wr(d[1], v, b)
    def step(s):
        assert 0x4000 <= s.r[0] < 0x6000, hex(s.r[0])
        i = s.fetch(); s.cyc += 3
        if i >> 13 == 1:                                    # jumps
            o = i & 0x3FF; o -= 1024 if o & 512 else 0; c, z, n, v = s.r[2]&1, s.r[2]>>1&1, s.r[2]>>2&1, s.r[2]>>8&1
            if [not z, z, not c, c, n, n == v, n != v, True][i >> 10 & 7]: s.r[0] = (s.r[0] + 2*o) & 0xFFFF
            return
        if i >> 10 == 4:                                    # single operand
            op, b, As, reg = i >> 7 & 7, i >> 6 & 1, i >> 4 & 3, i & 15; M = 255 if b else 0xFFFF; H = 0x80 if b else 0x8000
            v, d = s.src(reg, As, b)
            if op == 0: x = v >> 1 | (s.r[2] & 1) * H; s.put(d, x, b); s.flags(v & 1, x == 0, x & H != 0, 0)
            elif op == 1: s.put(d, v >> 8 | (v & 255) << 8, 0)
            elif op == 2: x = v >> 1 | v & H; s.put(d, x, b); s.flags(v & 1, x == 0, x & H != 0, 0)
            elif op == 3: x = (v & 255) | (0xFF00 if v & 128 else 0); s.put(d, x, 0); s.flags(x != 0, x == 0, x >> 15, 0)
            elif op in (4, 5):
                s.r[1] -= 2
                if op == 4: s.wr(s.r[1], v, 0)
                else: s.wr(s.r[1], s.r[0], 0); s.r[0] = v
            else: raise ValueError("op")
            return
        op, sr, Ad, b, As, dr = i >> 12, i >> 8 & 15, i >> 7 & 1, i >> 6 & 1, i >> 4 & 3, i & 15
        assert op >= 4, hex(i)
        M = 255 if b else 0xFFFF; H = 0x80 if b else 0x8000
        a, _ = s.src(sr, As, b)
        if Ad: x = s.fetch(); d = ("m", (x + (0 if dr == 2 else s.r[dr])) & 0xFFFF)
        else: d = ("r", dr)
        if op == 4: s.put(d, a, b); return
        y = (s.rd(d[1], b) if Ad else s.r[dr] & M)
        if op in (5, 6, 7, 8, 9):
            aa = a if op < 7 else ~a & M; c = 0 if op == 5 else 1 if op in (8, 9) else s.r[2] & 1
            t = y + aa + c; x = t & M
            s.flags(t > M, x == 0, x & H != 0, (y ^ x) & (aa ^ x) & H != 0)
            if op != 9: s.put(d, x, b)
        elif op in (11, 15, 14):
            x = (y ^ a) if op == 14 else y & a
            s.flags(x != 0, x == 0, x & H != 0, 1 if op == 14 and y & a & H else 0)
            if op != 11: s.put(d, x, b)
        elif op == 12: s.put(d, y & ~a, b)
        elif op == 13: s.put(d, y | a, b)
        else: raise ValueError("dadd")
    def run(s, seconds):
        end = s.cyc + int(seconds * 1e6)
        while s.cyc < end:
            s.step()
