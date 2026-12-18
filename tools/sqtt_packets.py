"""Packets and file layout of an RGP capture's thread-trace streams (for sqtt_read.py).

The packet layout is the one of tinygrad's decoder for RDNA3, `tinygrad/renderer/amd/sqtt.py` (MIT,
(c) the tiny corp): field positions and instruction-class names are taken from there, the code is not.
"""
import re
import struct

# name: (encoding bits, encoding value, nibbles, delta lo, delta mask)
PACKETS = {
    "VALUINST": (3, 0b011, 3, 3, 7),
    "VMEMEXEC": (4, 0b1111, 2, 4, 3),
    "ALUEXEC": (4, 0b1110, 2, 4, 3),
    "IMMEDIATE": (4, 0b1101, 3, 4, 7),
    "IMMEDIATE_MASK": (5, 0b00100, 6, 5, 7),
    "WAVERDY": (5, 0b10100, 6, 5, 7),
    "TS_DELTA_S8_W3": (7, 0b0100001, 16, 8, 7),
    "WAVEEND": (5, 0b10101, 5, 5, 7),
    "WAVESTART": (5, 0b01100, 8, 5, 3),
    "TS_DELTA_S5_W2": (5, 0b11100, 12, 5, 3),
    "WAVEALLOC": (5, 0b00101, 5, 5, 7),
    "TS_DELTA_S5_W3": (5, 0b00110, 13, 5, 7),
    "PERF": (5, 0b10110, 7, 5, 7),
    "UTILCTR": (7, 0b0110001, 12, 7, 3),
    "TS_DELTA_SHORT": (4, 0b1000, 2, 4, 15),
    "NOP": (4, 0b0000, 1, 0, 0),
    "TS_WAVE_STATE": (7, 0b1010001, 6, 7, 0x1FF),
    "EVENT": (8, 0b01100001, 6, 8, 7),
    "EVENT_BIG": (8, 0b11100001, 8, 8, 7),
    "REG": (4, 0b1001, 16, 4, 7),
    "SNAPSHOT": (7, 0b1110001, 16, 7, 7),
    "TS_DELTA_OR_MARK": (7, 0b0000001, 12, 12, (1 << 36) - 1),
    "LAYOUT_HEADER": (7, 0b0010001, 16, 0, 0),
    "INST": (3, 0b010, 5, 4, 7),
}
NAMES = list(PACKETS)

INST_OPS = {
    0x0: "SALU", 0x1: "SMEM_RD", 0x3: "JUMP", 0x4: "JUMP_NO", 0x5: "CALL", 0x9: "MESSAGE", 0xB: "VALUT_4",
    0xD: "VALUB_2", 0xE: "VALUB_4", 0xF: "VALUB_16", 0x12: "VINTERP", 0x13: "BARRIER",
    0x1C: "FLAT_RD_2", 0x1D: "FLAT_WR_3", 0x1E: "FLAT_WR_4", 0x1F: "FLAT_WR_5", 0x20: "FLAT_WR_6",
    0x21: "SGMEM_RD_1", 0x22: "SGMEM_RD_2", 0x24: "SGMEM_WR_2", 0x25: "SGMEM_WR_3", 0x26: "SGMEM_WR_4",
    0x27: "SGMEM_WR_5", 0x28: "SGMEM_WR_6", 0x29: "LDS_RD", 0x2A: "LDS_WR_1", 0x2B: "LDS_WR_2",
    0x2C: "LDS_WR_3", 0x2D: "LDS_WR_4", 0x2E: "LDS_WR_5",
    0x2F: "BUFFER_RD",  # not in tinygrad's table: seen here on every buffer_load_b32 (F24's walk) 0x72: "SALU_WR_EXEC", 0x73: "VALU1_WR_EXEC",
}
for _cat, _a, _b, _base in (("LDS", 0x50, 0x54, 1), ("FLAT", 0x55, 0x59, 2), ("VMEM", 0x5A, 0x66, 1)):
    for _v in range(_a, _b + 1):
        INST_OPS[_v] = f"OTHER_{_cat}_{_v - _a + _base}"


def _table():
    order = sorted(range(len(NAMES)), key=lambda i: (-PACKETS[NAMES[i]][0], NAMES[i] == "NOP"))
    nop = NAMES.index("NOP")
    tab = []
    for b in range(256):
        hit = nop
        for i in order:
            nbits, val = PACKETS[NAMES[i]][:2]
            if b & ((1 << nbits) - 1) == val:
                hit = i
                break
        tab.append(hit)
    return tab


TABLE = _table()
INFO = [PACKETS[n][2:] for n in NAMES]
I_SHORT, I_MARK = NAMES.index("TS_DELTA_SHORT"), NAMES.index("TS_DELTA_OR_MARK")


def decode(data):
    """Yields (type index, raw value, time) per packet; time is the running sum of the packets' deltas."""
    total = len(data) * 2  # nibble k of the stream = bits 4k .. 4k + 3
    pos = 0
    time = 0
    frm = int.from_bytes
    while pos + 18 <= total:
        at = pos >> 1
        reg = (frm(data[at : at + 9], "little") >> (4 * (pos & 1))) & 0xFFFFFFFFFFFFFFFF
        i = TABLE[reg & 0xFF]
        nib, lo, mask = INFO[i]
        delta = (reg >> lo) & mask
        if i == I_SHORT:
            delta += 4
        elif i == I_MARK and (reg >> 9) & 1 and not (reg >> 8) & 1:
            delta = 0
        time += delta
        yield i, reg & ((1 << (4 * nib)) - 1), time
        pos += nib


def chunks(b):
    off = struct.unpack_from("<i", b, 16)[0]
    while off + 16 <= len(b):
        t, idx, _, _, _, size = struct.unpack_from("<BBHHHi", b, off)
        if size <= 0:
            break
        yield t, idx, off, size
        off += size


def streams(b):
    """(shader engine, compute unit, data) per trace stream: a 32-byte description chunk and its data chunk."""
    cs = list(chunks(b))
    out = []
    for k, (_, _, off, size) in enumerate(cs[:-1]):
        if size == 32 and cs[k + 1][3] > 4096:
            se, _ver, _spec, _api, cu = struct.unpack_from("<iihhi", b, off + 16)
            d = cs[k + 1][2]
            _o, n = struct.unpack_from("<ii", b, d + 16)
            out.append((se, cu, b[d + 24 : d + 24 + n]))
    return out


def code_objects(b):
    out = []
    for m in re.finditer(b"\x7fELF", b):
        o = m.start()
        shoff = struct.unpack_from("<Q", b, o + 0x28)[0]
        entsize, num, _ = struct.unpack_from("<HHH", b, o + 0x3A)
        out.append(b[o : o + shoff + entsize * num])
    return out
