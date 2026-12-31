"""Runs the nRF52840 firmware in the Unicorn Cortex-M emulator with simple peripheral models."""
import struct
from elftools.elf.elffile import ELFFile
from unicorn import *
from unicorn.arm_const import *

class NRF:
    US_PER_INSN = 1/64
    def __init__(s, elf, rx=(), vdd=lambda t: 3.3, temp=25.0, reason=0):
        s.u = u = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        u.mem_map(0, 0x100000); u.mem_map(0x20000000, 0x40000)
        u.mem_map(0x10000000, 0x1000)                       # FICR
        u.mem_map(0xE000E000, 0x1000)
        for i in range(17): u.mem_write(0x10000404 + 4*i, struct.pack("<I", 0x100+i))
        u.mmio_map(0x40000000, 0x30000, s.rd, None, s.wr, None)
        u.mmio_map(0x50000000, 0x1000, lambda *a: 0, None, s.wr_gpio, None)
        with open(elf, "rb") as f:
            for g in ELFFile(f).iter_segments():
                if g["p_type"] == "PT_LOAD" and g["p_filesz"]: u.mem_write(g["p_paddr"], g.data())
        s.sp, s.pc = struct.unpack("<II", u.mem_read(0, 8))
        s.io = {0x40000400: reason}; s.gpio = {}
        s.us = 0.0; s.tx = bytearray(); s.log = []; s.tx_end = None
        s.rx = list(rx); s.rxi = 0; s.lost = 0              # rx = [(time_us, byte)]
        s.vdd = vdd; s.temp = temp; s.sleep = 0.0
        u.hook_add(UC_HOOK_CODE, s.code)
    def code(s, u, addr, size, _):
        s.us += s.US_PER_INSN
        if size == 2 and bytes(u.mem_read(addr, 2)) == b"\x20\xbf":   # WFE: jump to next event
            t = s.next_event()
            if t > s.us: s.sleep += t - s.us; s.us = t
            u.reg_write(UC_ARM_REG_PC, addr + 2 | 1)
        s.tick()
        if s.us > s.stop: u.emu_stop()
    def next_event(s):
        c = []
        if 0x40008544 in s.io: c.append(s.io[0x40008544])
        if s.rxi < len(s.rx): c.append(s.rx[s.rxi][0])
        return max(s.us, min(c)) if c else s.us + 1
    def tick(s):
        while s.rxi < len(s.rx) and s.rx[s.rxi][0] <= s.us:
            if s.io.get(0x40028500) == 8 and s.io.get("rx_on"):
                if s.io.get(0x40028110): s.lost += 1
                s.u.mem_write(s.io[0x40028534], bytes([s.rx[s.rxi][1]])); s.io[0x40028110] = 1
            s.rxi += 1
        cc = s.io.get(0x40008544)
        if cc is not None and s.us >= cc and s.io.get("fired") != cc: s.io["fired"] = cc; s.io[0x40008144] = 1
        if s.tx_end and s.us >= s.tx_end: s.tx_end = None; s.io[0x40002120] = 1
    def rd(s, u, off, size, _): return s.io.get(0x40000000 + off, 0) & 0xFFFFFFFF
    def wr_gpio(s, u, off, size, v, _): s.gpio[off] = v
    def wr(s, u, off, size, v, _):
        a = 0x40000000 + off; s.io[a] = v
        if a == 0x40000000 and v: s.io[0x40000100] = 1                      # HFCLK
        elif a == 0x4000C000 and v: s.io[0x4000C100] = 1; s.io[0x4000C508] = int(s.temp*4) & 0xFFFFFFFF
        elif a == 0x40007000 and v: s.io[0x40007100] = 1
        elif a == 0x40007004 and v:
            assert s.io[0x40007510] == 9 and s.io[0x400075F0] == 2 and s.io[0x40007500] == 1
            s.u.mem_write(s.io[0x4000762C], struct.pack("<h", int(s.vdd(s.us/1e6)/3.6*4096))); s.io[0x40007104] = 1
        elif a == 0x40007008 and v: s.io[0x40007114] = 1
        elif a == 0x40008040 and v: s.io[0x40008540] = int(s.us)            # CAPTURE[0]
        elif a == 0x40028000 and v: s.io["rx_on"] = 1
        elif a == 0x40002008 and v:                                          # STARTTX
            assert s.tx_end is None and s.io[0x40002500] == 8 and s.io[0x4000250C] == 8
            d = bytes(s.u.mem_read(s.io[0x40002544], s.io[0x40002548])); s.tx += d; s.log.append((s.us, d))
            s.tx_end = s.us + len(d)*10/115200*1e6
    def run(s, seconds):
        s.stop = s.us + seconds*1e6
        s.u.reg_write(UC_ARM_REG_SP, s.sp)
        s.u.emu_start(s.pc, 0xFFFFFF)
