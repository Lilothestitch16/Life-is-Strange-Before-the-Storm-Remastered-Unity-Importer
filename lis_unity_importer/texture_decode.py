"""
Vectorised (NumPy) decoders for the Unity texture formats used by
Life is Strange: Before the Storm Remastered and most other PC Unity titles.

All decoders return an array of shape (height, width, 4).  Rows are in Unity's
storage order, i.e. row 0 is the *bottom* of the image - which is also the
order Blender uses for ``Image.pixels``.  LDR formats return uint8, HDR formats
(BC6H, half / float formats) return float32.
"""

import struct
import zlib
import numpy as np

# Unity TextureFormat enum -> (name, kind)
FORMATS = {
    1: "Alpha8", 2: "ARGB4444", 3: "RGB24", 4: "RGBA32", 5: "ARGB32", 7: "RGB565",
    9: "R16", 10: "DXT1", 11: "DXT3", 12: "DXT5", 13: "RGBA4444", 14: "BGRA32",
    15: "RHalf", 16: "RGHalf", 17: "RGBAHalf", 18: "RFloat", 19: "RGFloat",
    20: "RGBAFloat", 22: "RGB9e5Float", 24: "BC6H", 25: "BC7", 26: "BC4", 27: "BC5",
    28: "DXT1Crunched", 29: "DXT5Crunched", 62: "RG16", 63: "R8",
}

HDR_FORMATS = {15, 16, 17, 18, 19, 20, 22, 24}

# Bytes per 4x4 block for block formats, bytes per pixel for the rest.
_BLOCK = {10: 8, 11: 16, 12: 16, 24: 16, 25: 16, 26: 8, 27: 16}
_BPP = {1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 7: 2, 9: 2, 13: 2, 14: 4, 15: 2, 16: 4, 17: 8,
        18: 4, 19: 8, 20: 16, 22: 4, 62: 2, 63: 1}


def mip0_size(fmt, w, h):
    if fmt in _BLOCK:
        return ((w + 3) // 4) * ((h + 3) // 4) * _BLOCK[fmt]
    return w * h * _BPP.get(fmt, 4)


def is_supported(fmt):
    return fmt in _BLOCK or fmt in _BPP


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _blocks_to_image(px, w, h, ch=4):
    """px: (nblocks, 16, ch) in block-row-major order -> (h, w, ch)."""
    bx = (w + 3) // 4
    by = (h + 3) // 4
    img = px.reshape(by, bx, 4, 4, ch).transpose(0, 2, 1, 3, 4).reshape(by * 4, bx * 4, ch)
    return img[:h, :w]


def _expand565(c):
    r = (c >> 11) & 31
    g = (c >> 5) & 63
    b = c & 31
    return (r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)


def _bc1_color(blk):
    """blk: (n, 8) uint8 -> (n, 16, 4) uint8 (alpha 255)."""
    c0 = blk[:, 0].astype(np.int32) | (blk[:, 1].astype(np.int32) << 8)
    c1 = blk[:, 2].astype(np.int32) | (blk[:, 3].astype(np.int32) << 8)
    idx = (blk[:, 4].astype(np.uint32) | (blk[:, 5].astype(np.uint32) << 8) |
           (blk[:, 6].astype(np.uint32) << 16) | (blk[:, 7].astype(np.uint32) << 24))
    r0, g0, b0 = _expand565(c0)
    r1, g1, b1 = _expand565(c1)
    four = (c0 > c1)
    pal = np.empty((len(blk), 4, 4), np.int32)
    pal[:, 0] = np.stack([r0, g0, b0, np.full_like(r0, 255)], 1)
    pal[:, 1] = np.stack([r1, g1, b1, np.full_like(r0, 255)], 1)
    e0 = pal[:, 0, :3]
    e1 = pal[:, 1, :3]
    p2 = np.where(four[:, None], (2 * e0 + e1) // 3, (e0 + e1) // 2)
    p3 = np.where(four[:, None], (e0 + 2 * e1) // 3, 0)
    pal[:, 2, :3] = p2
    pal[:, 3, :3] = p3
    pal[:, 2:, 3] = 255
    shifts = (np.arange(16, dtype=np.uint32) * 2)
    sel = ((idx[:, None] >> shifts) & 3).astype(np.intp)
    out = np.take_along_axis(pal, sel[:, :, None].repeat(4, 2), axis=1)
    return out.astype(np.uint8)


def _bc3_alpha(blk):
    """blk: (n, 8) uint8 -> (n, 16) uint8"""
    a0 = blk[:, 0].astype(np.int32)
    a1 = blk[:, 1].astype(np.int32)
    pal = np.empty((len(blk), 8), np.int32)
    pal[:, 0] = a0
    pal[:, 1] = a1
    eight = a0 > a1
    for i in range(1, 7):
        pal[:, i + 1] = np.where(eight, ((7 - i) * a0 + i * a1) // 7, 0)
    for i in range(1, 5):
        pal[:, i + 1] = np.where(eight, pal[:, i + 1], ((5 - i) * a0 + i * a1) // 5)
    pal[:, 6] = np.where(eight, pal[:, 6], 0)
    pal[:, 7] = np.where(eight, pal[:, 7], 255)
    bits = np.zeros(len(blk), np.uint64)
    for i in range(6):
        bits |= blk[:, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    shifts = (np.arange(16, dtype=np.uint64) * np.uint64(3))
    sel = ((bits[:, None] >> shifts) & np.uint64(7)).astype(np.intp)
    return np.take_along_axis(pal, sel, axis=1).astype(np.uint8)


def _blocks(data, w, h, bsize):
    n = ((w + 3) // 4) * ((h + 3) // 4)
    buf = np.frombuffer(data, np.uint8, count=n * bsize)
    return buf.reshape(n, bsize)


# --------------------------------------------------------------------------
# BC1 - BC5
# --------------------------------------------------------------------------

def decode_dxt1(data, w, h):
    return _blocks_to_image(_bc1_color(_blocks(data, w, h, 8)), w, h)


def decode_dxt3(data, w, h):
    b = _blocks(data, w, h, 16)
    px = _bc1_color(b[:, 8:])
    a = np.empty((len(b), 16), np.uint8)
    for i in range(8):
        lo = b[:, i] & 15
        hi = b[:, i] >> 4
        a[:, 2 * i] = lo * 17
        a[:, 2 * i + 1] = hi * 17
    px[:, :, 3] = a
    return _blocks_to_image(px, w, h)


def decode_dxt5(data, w, h):
    b = _blocks(data, w, h, 16)
    px = _bc1_color(b[:, 8:])
    px[:, :, 3] = _bc3_alpha(b[:, :8])
    return _blocks_to_image(px, w, h)


def decode_bc4(data, w, h):
    b = _blocks(data, w, h, 8)
    r = _bc3_alpha(b)
    px = np.zeros((len(b), 16, 4), np.uint8)
    px[:, :, 0] = r
    px[:, :, 1] = r
    px[:, :, 2] = r
    px[:, :, 3] = 255
    return _blocks_to_image(px, w, h)


def decode_bc5(data, w, h):
    b = _blocks(data, w, h, 16)
    px = np.zeros((len(b), 16, 4), np.uint8)
    px[:, :, 0] = _bc3_alpha(b[:, :8])
    px[:, :, 1] = _bc3_alpha(b[:, 8:])
    px[:, :, 3] = 255
    return _blocks_to_image(px, w, h)


# --------------------------------------------------------------------------
# BPTC tables (BC6H / BC7)
# --------------------------------------------------------------------------

BPTC_P2 = [52428, 34952, 61166, 60616, 51328, 65260, 65224, 60544, 51200, 65516, 65152, 59392, 65512, 65280, 65520, 61440, 63248, 142, 28928, 2254, 140, 29456, 12544, 36046, 2188, 12560, 26214, 13932, 6120, 4080, 29070, 14748, 43690, 61680, 23130, 13260, 15420, 21930, 38550, 42330, 29646, 5064, 12876, 15324, 27030, 49980, 39270, 1632, 626, 1252, 20032, 10016, 51510, 37740, 14790, 25500, 37686, 40134, 33150, 59160, 52464, 4044, 30532, 60962]
BPTC_A2 = [15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15]
BPTC_P3 = [2858963024, 1784303680, 1515864576, 1414570152, 2779054080, 2694860880, 1431675040, 1515868240, 2857697280, 2857719040, 2863289600, 2425393296, 2492765332, 2762253476, 2846200912, 705315408, 2777960512, 172118100, 2779096320, 1436590240, 2829603924, 1785348160, 2762231808, 437912832, 5285028, 2862977168, 342452500, 1768494080, 2693105056, 2860651540, 1352967248, 1784283648, 2846195712, 1351655592, 2829094992, 606348324, 11162880, 613566756, 608801316, 1352993360, 1342874960, 2863285316, 1717960704, 2778768800, 1352683680, 1764256040, 1152035396, 1717986816, 2856600644, 1420317864, 2508232064, 2526451200, 2824098984, 2157286784, 2853442580, 2526412800, 2863272980, 2689618080, 2695210400, 2516582400, 1082146944, 2846402984, 2863311428, 709513812]
BPTC_A3 = [[3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3], [15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8]]

_FACTORS = {
    2: np.array([0, 21, 43, 64], np.int32),
    3: np.array([0, 9, 18, 27, 37, 46, 55, 64], np.int32),
    4: np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.int32),
}

_P2 = np.array([[(m >> i) & 1 for i in range(16)] for m in BPTC_P2], np.int32)
_P3 = np.array([[(m >> (2 * i)) & 3 for i in range(16)] for m in BPTC_P3], np.int32)
_A2 = np.array(BPTC_A2, np.int32)
_A3 = np.array(BPTC_A3, np.int32)


class _Bits:
    """Vectorised little-endian bit reader over a set of 128-bit blocks."""

    def __init__(self, blocks):
        self.bits = np.unpackbits(blocks, axis=1, bitorder="little").astype(np.int64)
        self.pos = 0

    def take(self, n):
        if n == 0:
            return np.zeros(len(self.bits), np.int64)
        seg = self.bits[:, self.pos:self.pos + n]
        self.pos += n
        return (seg << np.arange(n, dtype=np.int64)).sum(1)

    def at(self, pos, nbits):
        """Read per-row variable-width fields. pos, nbits: (n, k) arrays."""
        out = np.zeros(pos.shape, np.int64)
        rows = np.arange(len(self.bits))[:, None]
        for k in range(4):
            p = np.minimum(pos + k, 127)
            bit = self.bits[rows, p]
            out |= np.where(k < nbits, bit << k, 0)
        return out


def _subset_anchor(nsub, part):
    """Per-pixel subset ids and anchor flags for a vector of partition numbers."""
    n = len(part)
    if nsub == 1:
        subset = np.zeros((n, 16), np.int32)
        anchor = np.zeros((n, 16), bool)
        anchor[:, 0] = True
    elif nsub == 2:
        subset = _P2[part]
        anchor = np.zeros((n, 16), bool)
        anchor[:, 0] = True
        anchor[np.arange(n), _A2[part]] = True
    else:
        subset = _P3[part]
        anchor = np.zeros((n, 16), bool)
        anchor[:, 0] = True
        anchor[np.arange(n), _A3[0][part]] = True
        anchor[np.arange(n), _A3[1][part]] = True
    return subset, anchor


def _read_indices(bits, start, ib, anchor):
    nb = np.where(anchor, ib - 1, ib).astype(np.int64)
    off = start + np.cumsum(nb, axis=1) - nb
    return bits.at(off, nb)


# --------------------------------------------------------------------------
# BC7
# --------------------------------------------------------------------------

_BC7_MODES = [
    # ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2
    (3, 4, 0, 0, 4, 0, 1, 0, 3, 0),
    (2, 6, 0, 0, 6, 0, 0, 1, 3, 0),
    (3, 6, 0, 0, 5, 0, 0, 0, 2, 0),
    (2, 6, 0, 0, 7, 0, 1, 0, 2, 0),
    (1, 0, 2, 1, 5, 6, 0, 0, 2, 3),
    (1, 0, 2, 0, 7, 8, 0, 0, 2, 2),
    (1, 0, 0, 0, 7, 7, 1, 0, 4, 0),
    (2, 6, 0, 0, 5, 5, 1, 0, 2, 0),
]


def _expand(v, bits):
    v = (v << (8 - bits)) & 0xFF
    return v | (v >> bits)


def decode_bc7(data, w, h):
    blk = _blocks(data, w, h, 16)
    n = len(blk)
    out = np.zeros((n, 16, 4), np.uint8)
    low = blk[:, 0].astype(np.int32)
    mode = np.full(n, 8, np.int32)
    for m in range(7, -1, -1):
        mode[(low >> m) & 1 == 1] = m
    for m in range(8):
        sel = np.nonzero(mode == m)[0]
        if len(sel) == 0:
            continue
        ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2 = _BC7_MODES[m]
        bits = _Bits(blk[sel])
        bits.pos = m + 1
        part = bits.take(pb).astype(np.intp)
        rot = bits.take(rb)
        isel = bits.take(isb)
        ep = np.zeros((len(sel), 4, ns * 2), np.int64)
        for c in range(3):
            for i in range(ns * 2):
                ep[:, c, i] = bits.take(cb)
        if ab:
            for i in range(ns * 2):
                ep[:, 3, i] = bits.take(ab)
        pbits = epb or spb
        if pbits:
            for s in range(ns):
                pa = bits.take(1)
                pbv = pa if spb else bits.take(1)
                for c in range(4):
                    ep[:, c, 2 * s] = (ep[:, c, 2 * s] << 1) | pa
                    ep[:, c, 2 * s + 1] = (ep[:, c, 2 * s + 1] << 1) | pbv
        ep[:, :3] = _expand(ep[:, :3], cb + pbits)
        if ab:
            ep[:, 3] = _expand(ep[:, 3], ab + pbits)
        else:
            ep[:, 3] = 255
        subset, anchor = _subset_anchor(ns, part)
        idx1 = _read_indices(bits, bits.pos, ib, anchor)
        fac1 = _FACTORS[ib][idx1]
        if ib2:
            a2 = np.zeros_like(anchor)
            a2[:, 0] = True
            idx2 = _read_indices(bits, bits.pos + 16 * ib - 1, ib2, a2)
            fac2 = _FACTORS[ib2][idx2]
            swap = (isel == 1)[:, None]
            fc = np.where(swap, fac2, fac1)
            fa = np.where(swap, fac1, fac2)
        else:
            fc = fa = fac1
        rows = np.arange(len(sel))[:, None]
        e0 = ep[rows, :, (subset * 2)]        # (n,16,4)
        e1 = ep[rows, :, (subset * 2 + 1)]
        col = (e0[:, :, :3] * (64 - fc[:, :, None]) + e1[:, :, :3] * fc[:, :, None] + 32) >> 6
        alp = (e0[:, :, 3] * (64 - fa) + e1[:, :, 3] * fa + 32) >> 6
        px = np.concatenate([col, alp[:, :, None]], 2)
        if rb:
            for r_ in (1, 2, 3):
                rs = rot == r_
                if rs.any():
                    ch = r_ - 1
                    tmp = px[rs, :, ch].copy()
                    px[rs, :, ch] = px[rs, :, 3]
                    px[rs, :, 3] = tmp
        out[sel] = px.astype(np.uint8)
    return _blocks_to_image(out, w, h)


# --------------------------------------------------------------------------
# BC6H (unsigned UF16 - the variant Unity uses)
# --------------------------------------------------------------------------

# mode -> (transformed, partition bits, endpoint bits, delta bits (r,g,b))
_BC6_INFO = {
    0: (1, 5, 10, (5, 5, 5)), 1: (1, 5, 7, (6, 6, 6)), 2: (1, 5, 11, (5, 4, 4)),
    3: (0, 0, 10, (10, 10, 10)), 6: (1, 5, 11, (4, 5, 4)), 7: (1, 0, 11, (9, 9, 9)),
    10: (1, 5, 11, (4, 4, 5)), 11: (1, 0, 12, (8, 8, 8)), 14: (1, 5, 9, (5, 5, 5)),
    15: (1, 0, 16, (4, 4, 4)), 18: (1, 5, 8, (6, 5, 5)), 22: (1, 5, 8, (5, 6, 5)),
    26: (1, 5, 8, (5, 5, 6)), 30: (0, 5, 6, (6, 6, 6)),
}

# mode -> list of (endpoint slot = channel*4+index, bit count, shift)
_BC6_LAYOUT = {
    0: [(6, 1, 4), (10, 1, 4), (11, 1, 4), (0, 10, 0), (4, 10, 0), (8, 10, 0), (1, 5, 0), (7, 1, 4), (6, 4, 0), (5, 5, 0), (11, 1, 0), (7, 4, 0), (9, 5, 0), (11, 1, 1), (10, 4, 0), (2, 5, 0), (11, 1, 2), (3, 5, 0), (11, 1, 3)],
    1: [(6, 1, 5), (7, 1, 4), (7, 1, 5), (0, 7, 0), (11, 1, 0), (11, 1, 1), (10, 1, 4), (4, 7, 0), (10, 1, 5), (11, 1, 2), (6, 1, 4), (8, 7, 0), (11, 1, 3), (11, 1, 5), (11, 1, 4), (1, 6, 0), (6, 4, 0), (5, 6, 0), (7, 4, 0), (9, 6, 0), (10, 4, 0), (2, 6, 0), (3, 6, 0)],
    2: [(0, 10, 0), (4, 10, 0), (8, 10, 0), (1, 5, 0), (0, 1, 10), (6, 4, 0), (5, 4, 0), (4, 1, 10), (11, 1, 0), (7, 4, 0), (9, 4, 0), (8, 1, 10), (11, 1, 1), (10, 4, 0), (2, 5, 0), (11, 1, 2), (3, 5, 0), (11, 1, 3)],
    3: [(0, 10, 0), (4, 10, 0), (8, 10, 0), (1, 10, 0), (5, 10, 0), (9, 10, 0)],
    6: [(0, 10, 0), (4, 10, 0), (8, 10, 0), (1, 4, 0), (0, 1, 10), (7, 1, 4), (6, 4, 0), (5, 5, 0), (4, 1, 10), (7, 4, 0), (9, 4, 0), (8, 1, 10), (11, 1, 1), (10, 4, 0), (2, 4, 0), (11, 1, 0), (11, 1, 2), (3, 4, 0), (6, 1, 4), (11, 1, 3)],
    7: [(0, 10, 0), (4, 10, 0), (8, 10, 0), (1, 9, 0), (0, 1, 10), (5, 9, 0), (4, 1, 10), (9, 9, 0), (8, 1, 10)],
    10: [(0, 10, 0), (4, 10, 0), (8, 10, 0), (1, 4, 0), (0, 1, 10), (10, 1, 4), (6, 4, 0), (5, 4, 0), (4, 1, 10), (11, 1, 0), (7, 4, 0), (9, 5, 0), (8, 1, 10), (10, 4, 0), (2, 4, 0), (11, 1, 1), (11, 1, 2), (3, 4, 0), (11, 1, 4), (11, 1, 3)],
    11: [(0, 10, 0), (4, 10, 0), (8, 10, 0), (1, 8, 0), (0, 1, 11), (0, 1, 10), (5, 8, 0), (4, 1, 11), (4, 1, 10), (9, 8, 0), (8, 1, 11), (8, 1, 10)],
    14: [(0, 9, 0), (10, 1, 4), (4, 9, 0), (6, 1, 4), (8, 9, 0), (11, 1, 4), (1, 5, 0), (7, 1, 4), (6, 4, 0), (5, 5, 0), (11, 1, 0), (7, 4, 0), (9, 5, 0), (11, 1, 1), (10, 4, 0), (2, 5, 0), (11, 1, 2), (3, 5, 0), (11, 1, 3)],
    15: [(0, 10, 0), (4, 10, 0), (8, 10, 0), (1, 4, 0), (0, 1, 15), (0, 1, 14), (0, 1, 13), (0, 1, 12), (0, 1, 11), (0, 1, 10), (5, 4, 0), (4, 1, 15), (4, 1, 14), (4, 1, 13), (4, 1, 12), (4, 1, 11), (4, 1, 10), (9, 4, 0), (8, 1, 15), (8, 1, 14), (8, 1, 13), (8, 1, 12), (8, 1, 11), (8, 1, 10)],
    18: [(0, 8, 0), (7, 1, 4), (10, 1, 4), (4, 8, 0), (11, 1, 2), (6, 1, 4), (8, 8, 0), (11, 1, 3), (11, 1, 4), (1, 6, 0), (6, 4, 0), (5, 5, 0), (11, 1, 0), (7, 4, 0), (9, 5, 0), (11, 1, 1), (10, 4, 0), (2, 6, 0), (3, 6, 0)],
    22: [(0, 8, 0), (11, 1, 0), (10, 1, 4), (4, 8, 0), (6, 1, 5), (6, 1, 4), (8, 8, 0), (7, 1, 5), (11, 1, 4), (1, 5, 0), (7, 1, 4), (6, 4, 0), (5, 6, 0), (7, 4, 0), (9, 5, 0), (11, 1, 1), (10, 4, 0), (2, 5, 0), (11, 1, 2), (3, 5, 0), (11, 1, 3)],
    26: [(0, 8, 0), (11, 1, 1), (10, 1, 4), (4, 8, 0), (10, 1, 5), (6, 1, 4), (8, 8, 0), (11, 1, 5), (11, 1, 4), (1, 5, 0), (7, 1, 4), (6, 4, 0), (5, 5, 0), (11, 1, 0), (7, 4, 0), (9, 6, 0), (10, 4, 0), (2, 5, 0), (11, 1, 2), (3, 5, 0), (11, 1, 3)],
    30: [(0, 6, 0), (7, 1, 4), (11, 1, 0), (11, 1, 1), (10, 1, 4), (4, 6, 0), (6, 1, 5), (10, 1, 5), (11, 1, 2), (6, 1, 4), (8, 6, 0), (7, 1, 5), (11, 1, 3), (11, 1, 5), (11, 1, 4), (1, 6, 0), (6, 4, 0), (5, 6, 0), (7, 4, 0), (9, 6, 0), (10, 4, 0), (2, 6, 0), (3, 6, 0)],
}


def _sext(v, bits):
    m = 1 << (bits - 1)
    return ((v & ((1 << bits) - 1)) ^ m) - m


def _unq(v, bits):
    if bits >= 15:
        return v
    out = ((v << 15) + 0x4000) >> (bits - 1)
    out = np.where(v == 0, 0, out)
    out = np.where(v == (1 << bits) - 1, 0xFFFF, out)
    return out


def decode_bc6h(data, w, h):
    blk = _blocks(data, w, h, 16)
    n = len(blk)
    out = np.zeros((n, 16, 4), np.float32)
    out[:, :, 3] = 1.0
    b0 = blk[:, 0].astype(np.int32)
    mode = np.where((b0 & 2) == 0, b0 & 3, b0 & 31)
    for m, (tr, pb, eb, db) in _BC6_INFO.items():
        sel = np.nonzero(mode == m)[0]
        if len(sel) == 0:
            continue
        bits = _Bits(blk[sel])
        bits.pos = 2 if m < 2 else 5
        ep = np.zeros((len(sel), 12), np.int64)  # [R0..R3, G0..G3, B0..B3]
        for slot, cnt, sh in _BC6_LAYOUT[m]:
            ep[:, slot] |= bits.take(cnt) << sh
        ns = 2 if pb else 1
        mask = (1 << eb) - 1
        for c in range(3):
            for i in range(1, ns * 2):
                s = c * 4 + i
                if tr:
                    ep[:, s] = (_sext(ep[:, s], db[c]) + ep[:, c * 4]) & mask
        for s in range(12):
            ep[:, s] = _unq(ep[:, s], eb)
        part = bits.take(5).astype(np.intp) if pb else np.zeros(len(sel), np.intp)
        ib = 3 if pb else 4
        subset, anchor = _subset_anchor(ns, part)
        idx = _read_indices(bits, bits.pos, ib, anchor)
        f = _FACTORS[ib][idx]
        rows = np.arange(len(sel))[:, None]
        for c in range(3):
            e0 = ep[rows, c * 4 + subset * 2]
            e1 = ep[rows, c * 4 + subset * 2 + 1]
            v = (e0 * (64 - f) + e1 * f + 32) >> 6
            v = (v * 31) >> 6
            out[sel, :, c] = v.astype(np.uint16).view(np.float16).astype(np.float32)
    return _blocks_to_image(out, w, h)


# --------------------------------------------------------------------------
# Uncompressed formats
# --------------------------------------------------------------------------

def _raw(data, w, h, bpp, dtype=np.uint8):
    n = w * h * bpp
    return np.frombuffer(data, np.uint8, count=n).view(dtype)


def decode_uncompressed(fmt, data, w, h):
    if fmt == 1:  # Alpha8
        a = _raw(data, w, h, 1).reshape(h, w)
        out = np.full((h, w, 4), 255, np.uint8)
        out[..., 3] = a
        return out
    if fmt == 63:  # R8
        r = _raw(data, w, h, 1).reshape(h, w)
        return np.stack([r, r, r, np.full_like(r, 255)], -1)
    if fmt == 62:  # RG16
        rg = _raw(data, w, h, 2).reshape(h, w, 2)
        return np.concatenate([rg, np.zeros((h, w, 1), np.uint8), np.full((h, w, 1), 255, np.uint8)], -1)
    if fmt == 3:
        rgb = _raw(data, w, h, 3).reshape(h, w, 3)
        return np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], -1)
    if fmt == 4:
        return _raw(data, w, h, 4).reshape(h, w, 4).copy()
    if fmt == 5:  # ARGB32
        return _raw(data, w, h, 4).reshape(h, w, 4)[..., [1, 2, 3, 0]].copy()
    if fmt == 14:  # BGRA32
        return _raw(data, w, h, 4).reshape(h, w, 4)[..., [2, 1, 0, 3]].copy()
    if fmt == 7:  # RGB565
        c = _raw(data, w, h, 2, np.uint16).reshape(h, w).astype(np.int32)
        r, g, b = _expand565(c)
        return np.stack([r, g, b, np.full_like(r, 255)], -1).astype(np.uint8)
    if fmt in (2, 13):  # ARGB4444 / RGBA4444
        c = _raw(data, w, h, 2, np.uint16).reshape(h, w).astype(np.int32)
        n = [(c >> s) & 15 for s in (12, 8, 4, 0)]
        n = [x * 17 for x in n]
        if fmt == 2:
            a, r, g, b = n
        else:
            r, g, b, a = n
        return np.stack([r, g, b, a], -1).astype(np.uint8)
    if fmt == 9:  # R16
        r = (_raw(data, w, h, 2, np.uint16).reshape(h, w) >> 8).astype(np.uint8)
        return np.stack([r, r, r, np.full_like(r, 255)], -1)
    # --- HDR ---
    if fmt in (15, 16, 17, 18, 19, 20):
        dt = np.float16 if fmt in (15, 16, 17) else np.float32
        nc = {15: 1, 16: 2, 17: 4, 18: 1, 19: 2, 20: 4}[fmt]
        v = _raw(data, w, h, nc * np.dtype(dt).itemsize, dt).reshape(h, w, nc).astype(np.float32)
        out = np.zeros((h, w, 4), np.float32)
        out[..., 3] = 1.0
        out[..., :nc] = v
        if nc == 1:
            out[..., 1] = out[..., 2] = v[..., 0]
        return out
    if fmt == 22:  # RGB9e5
        c = _raw(data, w, h, 4, np.uint32).reshape(h, w).astype(np.int64)
        e = ((c >> 27) & 31) - 24
        sc = np.power(2.0, e)
        out = np.ones((h, w, 4), np.float32)
        out[..., 0] = (c & 511) * sc
        out[..., 1] = ((c >> 9) & 511) * sc
        out[..., 2] = ((c >> 18) & 511) * sc
        return out
    raise NotImplementedError("Texture format %s" % FORMATS.get(fmt, fmt))


def decode(fmt, data, w, h):
    if fmt == 10:
        return decode_dxt1(data, w, h)
    if fmt == 11:
        return decode_dxt3(data, w, h)
    if fmt == 12:
        return decode_dxt5(data, w, h)
    if fmt == 26:
        return decode_bc4(data, w, h)
    if fmt == 27:
        return decode_bc5(data, w, h)
    if fmt == 25:
        return decode_bc7(data, w, h)
    if fmt == 24:
        return decode_bc6h(data, w, h)
    if fmt in (28, 29):
        raise NotImplementedError("Crunch-compressed textures are not supported")
    return decode_uncompressed(fmt, data, w, h)


# --------------------------------------------------------------------------
# Writers (no Blender needed)
# --------------------------------------------------------------------------

def write_png(path, img, level=6):
    """img: (h, w, 4) uint8, bottom-up rows. Writes a top-down RGBA/RGB PNG."""
    img = np.ascontiguousarray(img[::-1])
    h, w, c = img.shape
    if c == 4 and (img[..., 3] == 255).all():
        img = np.ascontiguousarray(img[..., :3])
        c = 3
    color_type = 6 if c == 4 else 2
    raw = np.zeros((h, w * c + 1), np.uint8)
    raw[:, 1:] = img.reshape(h, w * c)
    comp = zlib.compress(raw.tobytes(), level)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)))
        f.write(chunk(b"IDAT", comp))
        f.write(chunk(b"IEND", b""))


def write_hdr(path, img):
    """img: (h, w, >=3) float32, bottom-up rows -> Radiance RGBE (.hdr)."""
    rgb = np.ascontiguousarray(img[::-1, :, :3]).astype(np.float32)
    h, w, _ = rgb.shape
    m = rgb.max(-1)
    mant, exp = np.frexp(m)
    scale = np.where(m > 1e-32, mant * 256.0 / np.maximum(m, 1e-32), 0)
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(m > 1e-32, exp + 128, 0).astype(np.uint8)
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(("-Y %d +X %d\n" % (h, w)).encode())
        f.write(rgbe.tobytes())


def to_float_rgba(img):
    """Convert decoded image to float32 RGBA in [0,1] (LDR) or as-is (HDR)."""
    if img.dtype == np.uint8:
        return img.astype(np.float32) * (1.0 / 255.0)
    return img.astype(np.float32)
