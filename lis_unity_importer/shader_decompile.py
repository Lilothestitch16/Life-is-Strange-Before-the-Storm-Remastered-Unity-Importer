"""
Decompiler for Unity shaders (Direct3D 11 / DXBC programs) and materials.

* Rebuilds the ShaderLab structure from the serialized Shader object (Properties, SubShaders,
  Passes, tags, LOD, render state, Fallback, CustomEditor).
* Extracts every compiled variant from the (LZ4 compressed) program blob.
* Disassembles DXBC (shader model 4.0-5.0) and decompiles it to HLSL.  Unity strips the RDEF
  chunk, so constant buffer / texture / sampler names are restored from Unity's own binding
  tables (m_ConstantBuffers, m_TextureParams, m_Samplers + the pass name table).
  The HLSL is bit-exact register-level code: temporaries are float4, integer operations go
  through asint()/asuint()/asfloat() exactly like the GPU executes them.
* Writes Unity materials as .mat (YAML) with .meta files so the output drops into a Unity project.

Pure Python, no Blender needed.
"""

import hashlib
import os
import re
import struct

from . import unity_bundle as ub

# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------

PROP_TYPES = {0: "Color", 1: "Vector", 2: "Float", 3: "Range", 4: "Texture", 5: "Int"}
TEX_DIMS = {0: "2D", 1: "Any", 2: "2D", 3: "3D", 4: "Cube", 5: "2DArray", 6: "CubeArray"}
BLEND = ["Zero", "One", "DstColor", "SrcColor", "OneMinusDstColor", "SrcAlpha", "OneMinusSrcColor",
         "DstAlpha", "OneMinusDstAlpha", "SrcAlphaSaturate", "OneMinusSrcAlpha"]
BLEND_OP = ["Add", "Sub", "RevSub", "Min", "Max", "LogicalClear", "LogicalSet", "LogicalCopy",
            "LogicalCopyInverted", "LogicalNoop", "LogicalInvert", "LogicalAnd", "LogicalNand",
            "LogicalOr", "LogicalNor", "LogicalXor", "LogicalEquiv", "LogicalAndReverse",
            "LogicalAndInverted", "LogicalOrReverse", "LogicalOrInverted", "Multiply", "Screen",
            "Overlay", "Darken", "Lighten", "ColorDodge", "ColorBurn", "HardLight", "SoftLight",
            "Difference", "Exclusion", "HSLHue", "HSLSaturation", "HSLColor", "HSLLuminosity"]
CMP = ["Disabled", "Never", "Less", "Equal", "LEqual", "Greater", "NotEqual", "GEqual", "Always"]
CULL = ["Off", "Front", "Back"]
STENCIL_OP = ["Keep", "Zero", "Replace", "IncrSat", "DecrSat", "Invert", "IncrWrap", "DecrWrap"]
PLATFORMS = {0: "OpenGL", 1: "D3D9", 2: "Xbox360", 3: "PS3", 4: "D3D11", 5: "GLES20", 6: "NaCl",
             7: "Flash", 8: "D3D11_9x", 9: "GLES3", 10: "PSP2", 11: "PS4", 12: "XboxOne",
             13: "PSM", 14: "Metal", 15: "GLCore", 16: "N3DS", 17: "WiiU", 18: "Vulkan", 19: "Switch",
             20: "XboxOneD3D12"}
STAGES = {0: "ps", 1: "vs", 2: "gs", 3: "hs", 4: "ds", 5: "cs"}
STAGE_LONG = {"vs": "vertex", "ps": "fragment", "gs": "geometry", "hs": "hull", "ds": "domain", "cs": "compute"}


# --------------------------------------------------------------------------
# Program blob
# --------------------------------------------------------------------------

class SubProgram:
    __slots__ = ("version", "gpu_type", "stats", "keywords", "local_keywords", "code", "index")


def _blob_segments(d):
    """platform -> list of decompressed segments."""
    blob = d.get("compressedBlob") or b""
    out = {}
    plats = d.get("platforms") or []
    for pi, plat in enumerate(plats):
        offs = d["offsets"][pi]
        clen = d["compressedLengths"][pi]
        dlen = d["decompressedLengths"][pi]
        if not isinstance(offs, list):
            offs, clen, dlen = [offs], [clen], [dlen]
        segs = []
        for o, c, u in zip(offs, clen, dlen):
            segs.append(ub.decompress(blob[o:o + c], u, 3) if c != u else bytes(blob[o:o + c]))
        out[plat] = segs
    return out


def _read_str(b, p):
    n = struct.unpack_from("<i", b, p)[0]
    s = b[p + 4:p + 4 + n].decode("utf-8", "replace")
    p += 4 + n
    p = (p + 3) & ~3
    return s, p


def parse_subprograms(segs):
    """Return list of SubProgram (index = blob index)."""
    if not segs:
        return []
    s0 = segs[0]
    count = struct.unpack_from("<i", s0, 0)[0]
    progs = []
    for i in range(count):
        off, ln, seg = struct.unpack_from("<iii", s0, 4 + 12 * i)
        data = segs[seg][off:off + ln] if seg < len(segs) else b""
        sp = SubProgram()
        sp.index = i
        try:
            p = 0
            sp.version, sp.gpu_type = struct.unpack_from("<ii", data, p)
            p += 8
            sp.stats = struct.unpack_from("<4i", data, p)
            p += 16
            n = struct.unpack_from("<i", data, p)[0]
            p += 4
            sp.keywords = []
            for _ in range(n):
                k, p = _read_str(data, p)
                sp.keywords.append(k)
            sp.local_keywords = []
            if sp.version >= 201806140:
                n = struct.unpack_from("<i", data, p)[0]
                p += 4
                for _ in range(n):
                    k, p = _read_str(data, p)
                    sp.local_keywords.append(k)
            n = struct.unpack_from("<i", data, p)[0]
            p += 4
            sp.code = bytes(data[p:p + n])
        except Exception:
            sp.version, sp.gpu_type, sp.stats, sp.keywords, sp.local_keywords, sp.code = 0, 0, (0, 0, 0, 0), [], [], b""
        progs.append(sp)
    return progs


# --------------------------------------------------------------------------
# DXBC
# --------------------------------------------------------------------------

SV_NAMES = {0: None, 1: "SV_Position", 2: "SV_ClipDistance", 3: "SV_CullDistance", 4: "SV_RenderTargetArrayIndex",
            5: "SV_ViewportArrayIndex", 6: "SV_VertexID", 7: "SV_PrimitiveID", 8: "SV_InstanceID",
            9: "SV_IsFrontFace", 10: "SV_SampleIndex", 11: "SV_TessFactor", 12: "SV_TessFactor",
            13: "SV_TessFactor", 14: "SV_TessFactor", 15: "SV_InsideTessFactor", 16: "SV_InsideTessFactor",
            17: "SV_TessFactor", 18: "SV_TessFactor", 19: "SV_InsideTessFactor", 20: "SV_TessFactor",
            21: "SV_TessFactor", 22: "SV_TessFactor", 23: "SV_InsideTessFactor",
            64: "SV_Target", 65: "SV_Depth", 66: "SV_Coverage", 67: "SV_DepthGreaterEqual",
            68: "SV_DepthLessEqual"}


class SigElem:
    __slots__ = ("name", "index", "sv", "ctype", "reg", "mask", "rwmask", "stream")


class DXBC:
    def __init__(self, code):
        i = code.find(b"DXBC")
        if i < 0:
            raise ValueError("no DXBC container")
        self.raw = code[i:]
        b = self.raw
        total, nchunks = struct.unpack_from("<II", b, 24)
        self.chunks = {}
        for k in range(nchunks):
            off = struct.unpack_from("<I", b, 32 + 4 * k)[0]
            fourcc = b[off:off + 4].decode("ascii", "replace")
            size = struct.unpack_from("<I", b, off + 4)[0]
            self.chunks[fourcc] = b[off + 8:off + 8 + size]
        self.inputs = self._sig(self.chunks.get("ISGN") or self.chunks.get("ISG1"), "ISG1" in self.chunks)
        out = self.chunks.get("OSGN") or self.chunks.get("OSG5") or self.chunks.get("OSG1")
        self.outputs = self._sig(out, "OSG1" in self.chunks, "OSG5" in self.chunks)
        shex = self.chunks.get("SHEX") or self.chunks.get("SHDR")
        if shex is None:
            raise ValueError("no SHEX/SHDR chunk")
        self.tokens = struct.unpack_from("<%dI" % (len(shex) // 4), shex, 0)
        ver = self.tokens[0]
        self.stage = STAGES.get(ver >> 16, "?")
        self.major, self.minor = (ver >> 4) & 0xF, ver & 0xF
        self.instructions = decode_instructions(self.tokens)

    def _sig(self, c, v1=False, osg5=False):
        if not c:
            return []
        n = struct.unpack_from("<I", c, 0)[0]
        size = 32 if v1 else (28 if osg5 else 24)
        out = []
        for k in range(n):
            base = 8 + k * size
            e = SigElem()
            p = base
            e.stream = 0
            if v1 or osg5:
                e.stream = struct.unpack_from("<I", c, p)[0]
                p += 4
            noff, e.index, e.sv, e.ctype, e.reg = struct.unpack_from("<5I", c, p)
            e.mask, e.rwmask = c[p + 20], c[p + 21]
            end = c.index(b"\0", noff)
            e.name = c[noff:end].decode("ascii", "replace")
            out.append(e)
        return out


# --- instruction decoding -------------------------------------------------

OPCODES = {
    0: "add", 1: "and", 2: "break", 3: "breakc", 4: "call", 5: "callc", 6: "case", 7: "continue",
    8: "continuec", 9: "cut", 10: "default", 11: "deriv_rtx", 12: "deriv_rty", 13: "discard", 14: "div",
    15: "dp2", 16: "dp3", 17: "dp4", 18: "else", 19: "emit", 20: "emitthencut", 21: "endif", 22: "endloop",
    23: "endswitch", 24: "eq", 25: "exp", 26: "frc", 27: "ftoi", 28: "ftou", 29: "ge", 30: "iadd", 31: "if",
    32: "ieq", 33: "ige", 34: "ilt", 35: "imad", 36: "imax", 37: "imin", 38: "imul", 39: "ine", 40: "ineg",
    41: "ishl", 42: "ishr", 43: "itof", 44: "label", 45: "ld", 46: "ld_ms", 47: "log", 48: "loop", 49: "lt",
    50: "mad", 51: "min", 52: "max", 53: "customdata", 54: "mov", 55: "movc", 56: "mul", 57: "ne", 58: "nop",
    59: "not", 60: "or", 61: "resinfo", 62: "ret", 63: "retc", 64: "round_ne", 65: "round_ni", 66: "round_pi",
    67: "round_z", 68: "rsq", 69: "sample", 70: "sample_c", 71: "sample_c_lz", 72: "sample_l", 73: "sample_d",
    74: "sample_b", 75: "sqrt", 76: "switch", 77: "sincos", 78: "udiv", 79: "ult", 80: "uge", 81: "umul",
    82: "umad", 83: "umax", 84: "umin", 85: "ushr", 86: "utof", 87: "xor", 88: "dcl_resource",
    89: "dcl_constantbuffer", 90: "dcl_sampler", 91: "dcl_index_range", 92: "dcl_outputtopology",
    93: "dcl_inputprimitive", 94: "dcl_maxout", 95: "dcl_input", 96: "dcl_input_sgv", 97: "dcl_input_siv",
    98: "dcl_input_ps", 99: "dcl_input_ps_sgv", 100: "dcl_input_ps_siv", 101: "dcl_output",
    102: "dcl_output_sgv", 103: "dcl_output_siv", 104: "dcl_temps", 105: "dcl_indexableTemp",
    106: "dcl_globalFlags", 108: "lod", 109: "gather4", 110: "samplepos", 111: "sample_info",
    113: "hs_decls", 114: "hs_control_point_phase", 115: "hs_fork_phase", 116: "hs_join_phase",
    117: "emit_stream", 118: "cut_stream", 119: "emitthencut_stream", 120: "fcall", 121: "bufinfo",
    122: "deriv_rtx_coarse", 123: "deriv_rtx_fine", 124: "deriv_rty_coarse", 125: "deriv_rty_fine",
    126: "gather4_c", 127: "gather4_po", 128: "gather4_po_c", 129: "rcp", 130: "f32tof16", 131: "f16tof32",
    132: "uaddc", 133: "usubb", 134: "countbits", 135: "firstbit_hi", 136: "firstbit_lo",
    137: "firstbit_shi", 138: "ubfe", 139: "ibfe", 140: "bfi", 141: "bfrev", 142: "swapc", 143: "dcl_stream",
    144: "dcl_function_body", 145: "dcl_function_table", 146: "dcl_interface",
    147: "dcl_input_control_point_count", 148: "dcl_output_control_point_count", 149: "dcl_tessellator_domain",
    150: "dcl_tessellator_partitioning", 151: "dcl_tessellator_output_primitive", 152: "dcl_hs_max_tessfactor",
    153: "dcl_hs_fork_phase_instance_count", 154: "dcl_hs_join_phase_instance_count", 155: "dcl_thread_group",
    156: "dcl_uav_typed", 157: "dcl_uav_raw", 158: "dcl_uav_structured", 159: "dcl_tgsm_raw",
    160: "dcl_tgsm_structured", 161: "dcl_resource_raw", 162: "dcl_resource_structured",
    163: "ld_uav_typed", 164: "store_uav_typed", 165: "ld_raw", 166: "store_raw", 167: "ld_structured",
    168: "store_structured", 169: "atomic_and", 170: "atomic_or", 171: "atomic_xor", 172: "atomic_cmp_store",
    173: "atomic_iadd", 174: "atomic_imax", 175: "atomic_imin", 176: "atomic_umax", 177: "atomic_umin",
    178: "imm_atomic_alloc", 179: "imm_atomic_consume", 180: "imm_atomic_iadd", 181: "imm_atomic_and",
    182: "imm_atomic_or", 183: "imm_atomic_xor", 184: "imm_atomic_exch", 185: "imm_atomic_cmp_exch",
    186: "imm_atomic_imax", 187: "imm_atomic_imin", 188: "imm_atomic_umax", 189: "imm_atomic_umin",
    190: "sync", 191: "dadd", 192: "dmax", 193: "dmin", 194: "dmul", 195: "deq", 196: "dge", 197: "dlt",
    198: "dne", 199: "dmov", 200: "dmovc", 201: "dtof", 202: "ftod", 203: "eval_snapped",
    204: "eval_sample_index", 205: "eval_centroid", 206: "dcl_gs_instance_count", 207: "abort",
    208: "debug_break",
}
# opcodes whose instruction token carries the _sat bit
_SAT_OPS = {0, 11, 12, 14, 15, 16, 17, 25, 26, 47, 50, 51, 52, 54, 55, 56, 64, 65, 66, 67, 68, 69, 70, 71,
            72, 73, 74, 75, 77, 108, 109, 122, 123, 124, 125, 126, 127, 128, 129, 131, 203, 204, 205}
_TEST_OPS = {3, 5, 8, 13, 31, 63}  # carry _z / _nz

OT = {0: "r", 1: "v", 2: "o", 3: "x", 4: "l", 5: "d", 6: "s", 7: "t", 8: "cb", 9: "icb", 10: "label",
      11: "vPrim", 12: "oDepth", 13: "null", 14: "rasterizer", 15: "oMask", 16: "m", 17: "fb", 18: "ft",
      19: "fp", 20: "fi", 21: "fo", 22: "vOutputControlPointID", 23: "vForkInstanceID",
      24: "vJoinInstanceID", 25: "vicp", 26: "vocp", 27: "vpc", 28: "vDomain", 29: "this", 30: "u",
      31: "g", 32: "vThreadID", 33: "vThreadGroupID", 34: "vThreadIDInGroup", 35: "vCoverage",
      36: "vThreadIDInGroupFlattened", 37: "vGSInstanceID", 38: "oDepthGE", 39: "oDepthLE",
      40: "vCycleCounter", 41: "oStencilRef", 42: "vInnerCoverage"}
RES_DIM = {0: "unknown", 1: "buffer", 2: "texture1d", 3: "texture2d", 4: "texture2dms", 5: "texture3d",
           6: "texturecube", 7: "texture1darray", 8: "texture2darray", 9: "texture2dmsarray",
           10: "texturecubearray", 11: "raw_buffer", 12: "structured_buffer"}
RES_COORDS = {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3, 7: 2, 8: 3, 9: 3, 10: 4}
RES_HLSL = {1: "Buffer", 2: "Texture1D", 3: "Texture2D", 4: "Texture2DMS", 5: "Texture3D", 6: "TextureCube",
            7: "Texture1DArray", 8: "Texture2DArray", 9: "Texture2DMSArray", 10: "TextureCubeArray"}
RET_TYPE = {1: "unorm", 2: "snorm", 3: "sint", 4: "uint", 5: "float", 6: "mixed", 7: "double", 8: "continued"}
INTERP = {0: "", 1: "constant", 2: "linear", 3: "linear centroid", 4: "linear noperspective",
          5: "linear noperspective centroid", 6: "linear sample", 7: "linear noperspective sample"}
SV_DCL = {0: "undefined", 1: "position", 2: "clip_distance", 3: "cull_distance",
          4: "rendertarget_array_index", 5: "viewport_array_index", 6: "vertex_id", 7: "primitive_id",
          8: "instance_id", 9: "is_front_face", 10: "sampleIndex"}


class Operand:
    __slots__ = ("type", "ncomp", "mode", "mask", "swz", "sel", "idx", "mod", "imm")

    def comps(self):
        """Selected source components (list of 4) for swizzle-like access."""
        if self.ncomp == 1:
            return [0, 0, 0, 0]
        if self.mode == 1:
            return self.swz
        if self.mode == 2:
            return [self.sel] * 4
        return [0, 1, 2, 3]

    def mask_list(self):
        if self.ncomp == 1:
            return [0]
        if self.ncomp == 0:
            return []
        if self.mode == 0:
            return [c for c in range(4) if self.mask & (1 << c)] or [0, 1, 2, 3]
        return [0, 1, 2, 3]


def decode_operand(t, p):
    tok = t[p]
    p += 1
    o = Operand()
    nc = tok & 3
    o.ncomp = {0: 0, 1: 1, 2: 4, 3: 4}[nc]
    o.mode, o.mask, o.swz, o.sel = 0, 0xF, [0, 1, 2, 3], 0
    if nc == 2:
        o.mode = (tok >> 2) & 3
        if o.mode == 0:
            o.mask = (tok >> 4) & 0xF
        elif o.mode == 1:
            o.swz = [(tok >> (4 + 2 * i)) & 3 for i in range(4)]
        else:
            o.sel = (tok >> 4) & 3
    o.type = (tok >> 12) & 0xFF
    idim = (tok >> 20) & 3
    reps = [(tok >> 22) & 7, (tok >> 25) & 7, (tok >> 28) & 7]
    o.mod = 0
    ext = tok >> 31
    while ext:
        et = t[p]
        p += 1
        if (et & 0x3F) == 1:
            o.mod = (et >> 6) & 0xFF
        ext = et >> 31
    o.imm = None
    if o.type == 4:
        n = 1 if nc == 1 else 4
        o.imm = list(t[p:p + n])
        p += n
    elif o.type == 5:
        n = 1 if nc == 1 else 2
        o.imm = list(t[p:p + 2 * n])
        p += 2 * n
    o.idx = []
    for d in range(idim):
        rep = reps[d]
        imm, rel = 0, None
        if rep == 0:
            imm = t[p]
            p += 1
        elif rep == 1:
            imm = t[p] | (t[p + 1] << 32)
            p += 2
        elif rep == 2:
            rel, p = decode_operand(t, p)
        elif rep == 3:
            imm = t[p]
            p += 1
            rel, p = decode_operand(t, p)
        elif rep == 4:
            imm = t[p] | (t[p + 1] << 32)
            p += 2
            rel, p = decode_operand(t, p)
        o.idx.append((imm, rel))
    return o, p


class Instr:
    __slots__ = ("op", "name", "tok", "sat", "test_nz", "ops", "extra", "aoff", "data", "length", "pos")


_DCL_RAW = {91, 92, 93, 94, 104, 105, 106, 143, 147, 148, 149, 150, 151, 152, 153, 154, 155, 206}


def decode_instructions(t):
    out = []
    p = 2
    n = len(t)
    while p < n:
        tok = t[p]
        op = tok & 0x7FF
        ins = Instr()
        ins.op, ins.tok, ins.pos = op, tok, p
        ins.name = OPCODES.get(op, "op%d" % op)
        ins.sat = bool(op in _SAT_OPS and (tok >> 13) & 1)
        ins.test_nz = bool((tok >> 18) & 1)
        ins.ops, ins.extra, ins.aoff, ins.data = [], [], None, None
        if op == 53:  # customdata (immediate constant buffer, comments ...)
            length = t[p + 1]
            ins.extra = [tok >> 11]
            ins.data = list(t[p + 2:p + length])
            ins.length = length
            out.append(ins)
            p += max(length, 2)
            continue
        length = (tok >> 24) & 0x7F
        if length == 0:
            break
        ins.length = length
        q = p + 1
        ext = tok >> 31
        while ext:
            et = t[q]
            q += 1
            if (et & 0x3F) == 1:
                def s4(v):
                    v &= 0xF
                    return v - 16 if v & 8 else v
                ins.aoff = (s4(et >> 9), s4(et >> 13), s4(et >> 17))
            ext = et >> 31
        end = p + length
        if op in _DCL_RAW:
            if op == 105 or op == 91 or op == 92 or op == 93:
                if op == 91:
                    o, q = decode_operand(t, q)
                    ins.ops.append(o)
            ins.extra = list(t[q:end])
        elif op in (88, 90, 95, 98, 101, 89, 156, 157, 158, 161, 162, 159, 160, 96, 97, 99, 100, 102, 103):
            o, q = decode_operand(t, q)
            ins.ops.append(o)
            ins.extra = list(t[q:end])
        else:
            while q < end:
                o, q = decode_operand(t, q)
                ins.ops.append(o)
            if q != end:
                raise ValueError("operand decode overran instruction %s at %d" % (ins.name, p))
        out.append(ins)
        p = end
    return out


# --- disassembly ---------------------------------------------------------

def _f32(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _fmt_imm(u, as_int=False):
    if as_int:
        return str(u - (1 << 32) if u & 0x80000000 else u)
    f = _f32(u)
    if u in (0x80000000,):
        return "-0.000000"
    if f != f or f in (float("inf"), float("-inf")) or (u != 0 and abs(f) < 1e-30):
        return "0x%08x" % u
    return "%.6f" % f if abs(f) < 1e7 else "%g" % f


def _swz_str(o):
    xyzw = "xyzw"
    if o.ncomp == 1 or o.ncomp == 0:
        return ""
    if o.mode == 0:
        return "." + "".join(xyzw[c] for c in range(4) if o.mask & (1 << c)) if o.mask != 0xF else ""
    if o.mode == 1:
        return "." + "".join(xyzw[c] for c in o.swz)
    return "." + xyzw[o.sel]


def asm_operand(o, int_ctx=False):
    if o.type == 4:
        vals = [_fmt_imm(u, int_ctx or (u & 0x7F800000) == 0 and u != 0 and u < 0x10000) for u in o.imm]
        s = "l(%s)" % ", ".join(vals)
    elif o.type == 5:
        s = "d(...)"
    else:
        s = OT.get(o.type, "?%d" % o.type)
        for k, (imm, rel) in enumerate(o.idx):
            if rel is not None:
                inner = asm_operand(rel)
                body = inner + (" + %d" % imm if imm else "")
                s += "[%s]" % body
            elif k == 0 and o.type not in (8, 9, 3, 25, 26, 27) and len(o.idx) == 1:
                s += "%d" % imm
            elif k == 0 and o.type in (8, 3, 25, 26) and len(o.idx) >= 1:
                s += "%d" % imm if o.type != 9 else "[%d]" % imm
            else:
                s += "[%d]" % imm
        s += _swz_str(o)
    if o.mod & 2:
        s = "|%s|" % s
    if o.mod & 1:
        s = "-" + s
    return s


_INT_OPS = {1, 30, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 59, 60, 76, 78, 79, 80, 81, 82, 83, 84, 85,
            86, 87, 6, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141}


def disassemble(dx):
    L = ["%s_%d_%d" % (dx.stage, dx.major, dx.minor)]
    for ins in dx.instructions:
        name = ins.name
        if ins.op in _TEST_OPS:
            name += "_nz" if ins.test_nz else "_z"
        if ins.sat:
            name += "_sat"
        if ins.aoff:
            name += "_aoffimmi(%d,%d,%d)" % ins.aoff
        if ins.op == 53:
            if ins.extra and ins.extra[0] == 3:
                vals = ins.data
                L.append("dcl_immediateConstantBuffer { %s }" % ", ".join(
                    "{%s}" % ", ".join(_fmt_imm(v) for v in vals[i:i + 4]) for i in range(0, len(vals), 4)))
            else:
                L.append("customdata (%d dwords)" % len(ins.data))
            continue
        if ins.op == 88:
            name += "_%s" % RES_DIM.get((ins.tok >> 11) & 0x1F, "?")
            rt = ins.extra[0] if ins.extra else 0
            name += " (%s)" % ",".join(RET_TYPE.get((rt >> (4 * i)) & 0xF, "?") for i in range(4))
        elif ins.op == 89:
            name += " %s" % ("dynamicIndexed" if (ins.tok >> 11) & 1 else "immediateIndexed")
        elif ins.op == 90:
            name += " %s" % {0: "mode_default", 1: "mode_comparison", 2: "mode_mono"}.get((ins.tok >> 11) & 0xF, "")
        elif ins.op in (98, 99, 100):
            name += " " + INTERP.get((ins.tok >> 11) & 0xF, "")
        elif ins.op == 106:
            name += " 0x%x" % (ins.tok >> 11)
        elif ins.op == 61:
            name += "_" + {0: "indexable", 1: "rcpfloat", 2: "uint"}.get((ins.tok >> 11) & 3, "")
        intc = ins.op in _INT_OPS
        ops = ", ".join(asm_operand(o, intc) for o in ins.ops)
        if ins.op in (96, 97, 99, 100, 102, 103) and ins.extra:
            ops += ", " + SV_DCL.get(ins.extra[0], str(ins.extra[0]))
        elif ins.op in (104, 94, 147, 148, 206, 153, 154):
            ops = ", ".join(str(x) for x in ins.extra)
        elif ins.op == 105 and len(ins.extra) >= 3:
            ops = "x%d[%d], %d" % tuple(ins.extra[:3])
        elif ins.op == 155:
            ops = ", ".join(str(x) for x in ins.extra)
        elif ins.op == 91:
            ops += ", %d" % (ins.extra[0] if ins.extra else 0)
        L.append(("%s %s" % (name, ops)).rstrip())
    return "\n".join(L)


# --------------------------------------------------------------------------
# HLSL decompiler
# --------------------------------------------------------------------------

_HLSL_KEYWORDS = {"in", "out", "inout", "sample", "point", "line", "triangle", "register", "linear", "texture",
                  "sampler", "matrix", "vector", "string", "pass", "technique", "half", "float", "int", "uint",
                  "bool", "true", "false", "return", "if", "else", "for", "while", "do", "switch", "case",
                  "default", "break", "continue", "discard", "struct", "cbuffer", "tbuffer", "static", "const",
                  "uniform", "precise", "shared", "groupshared", "export", "centroid", "nointerpolation",
                  "noperspective", "packoffset", "main"}


def ident(s):
    s = re.sub(r"[^0-9A-Za-z_]", "_", s or "")
    if not s or s[0].isdigit():
        s = "_" + s
    if s in _HLSL_KEYWORDS:
        s = s + "_"
    return s


class Bindings:
    """Names for cb / t / s registers from Unity's subprogram binding tables."""

    def __init__(self, sub, names):
        self.cb = {}         # register -> (cbname, [(offset, size_bytes, name, kind, arraysize, stride)])
        self.tex = {}        # register -> name
        self.samp = {}       # register -> name
        self.tex_dim = {}
        cbname_by_nameidx = {}
        for c in sub.get("m_ConstantBuffers", []):
            params = []
            for v in c.get("m_VectorParams", []):
                dim = v.get("m_Dim", 4)
                arr = v.get("m_ArraySize", 0)
                stride = 16
                size = (arr * stride) if arr else dim * 4
                params.append((v["m_Index"], size, names.get(v["m_NameIndex"], "vec%d" % v["m_Index"]),
                               "vec%d" % dim, arr, stride, dim))
            for m in c.get("m_MatrixParams", []):
                arr = m.get("m_ArraySize", 0)
                rows = m.get("m_RowCount", 4)
                size = 16 * rows * max(arr, 1)
                params.append((m["m_Index"], size, names.get(m["m_NameIndex"], "mat%d" % m["m_Index"]),
                               "mat", arr, 16, 4))
            for st in c.get("m_StructParams", []):
                params.append((st.get("m_Index", 0), st.get("m_StructSize", 16) * max(st.get("m_ArraySize", 1), 1),
                               names.get(st.get("m_NameIndex"), "struct"), "struct", st.get("m_ArraySize", 0),
                               st.get("m_StructSize", 16), 4))
            params.sort()
            cbname_by_nameidx[c["m_NameIndex"]] = (names.get(c["m_NameIndex"], "cb"), params, c.get("m_Size", 0))
        for b in sub.get("m_ConstantBufferBindings", []):
            info = cbname_by_nameidx.get(b["m_NameIndex"])
            if info:
                self.cb[b["m_Index"]] = info
        for tp in sub.get("m_TextureParams", []):
            nm = names.get(tp["m_NameIndex"], "tex%d" % tp["m_Index"])
            self.tex[tp["m_Index"]] = nm
            self.tex_dim[tp["m_Index"]] = tp.get("m_Dim", 2)
            si = tp.get("m_SamplerIndex", -1)
            if si is not None and 0 <= si < 16:
                self.samp.setdefault(si, "sampler" + nm)
        self.uav = {}
        for bp in sub.get("m_BufferParams", []):
            self.tex.setdefault(bp["m_Index"], names.get(bp["m_NameIndex"], "buf%d" % bp["m_Index"]))
        for up in sub.get("m_UAVParams", []):
            self.uav[up["m_Index"]] = names.get(up["m_NameIndex"], "uav%d" % up["m_Index"])
        for s in sub.get("m_Samplers", []):
            bp = s.get("bindPoint", -1)
            if bp >= 0:
                self.samp.setdefault(bp, "sampler_inline%d_%08x" % (bp, s.get("sampler", 0) & 0xFFFFFFFF))

    def cb_component(self, reg, row, comp):
        """Name for cb<reg>[row].<comp>; returns (name_expr, ok)."""
        info = self.cb.get(reg)
        if not info:
            return None
        _, params, _ = info
        off = row * 16 + comp * 4
        for start, size, name, kind, arr, stride, dim in params:
            if start <= off < start + size:
                rel = off - start
                if kind == "mat" or arr:
                    r_, c_ = divmod(rel, 16)
                    return (ident(name), r_, c_)
                return (ident(name), None, rel // 4)
        return None


class Decompiler:
    def __init__(self, dx, sub=None, names=None):
        self.dx = dx
        self.sub = sub or {}
        self.names = names or {}
        self.bind = Bindings(self.sub, self.names)
        self.res = {}       # t register -> (dim, ret)
        self.samplers = {}  # s register -> mode
        self.temps = 0
        self.itemps = {}    # x register -> (count, comps)
        self.icb = None
        self.sbuf = {}      # t register -> stride (0 = raw)
        self.uavs = {}      # u register -> (kind, stride/dim, counter)
        self.lines = []
        self.gs = {"in": 1, "out": 5, "max": 1}
        self.indent = 1
        self.unnamed = set()

    # --- operand expression -------------------------------------------
    def _swizzle(self, comps):
        return "".join("xyzw"[c] for c in comps)

    def _base(self, o):
        t = o.type
        if t == 1 and len(o.idx) == 2:  # geometry shader input v[vertex][reg]
            (vi, vrel), (ri, _) = o.idx
            return "v[%s][%d]" % (self._index(vi, vrel), ri)
        if t in (0, 1, 2):
            return "%s%d" % (OT[t], o.idx[0][0]) if o.idx else OT[t]
        if t == 3:
            reg, (imm, rel) = o.idx[0][0], o.idx[1]
            return "x%d[%s]" % (reg, self._index(imm, rel))
        if t == 12:
            return "oDepth"
        if t == 11:
            return "vPrim"
        if t in (32, 33, 34, 36, 37, 35):
            return OT[t]
        if t == 13:
            return "null"
        if t in (7, 30) and o.idx:
            return self._res_name(t, o.idx[0][0])
        return OT.get(t, "?")

    def _res_name(self, t, reg):
        if t == 30:
            return ident(self.bind.uav.get(reg, "u%d" % reg))
        return self._tex_name(reg)

    def _index(self, imm, rel):
        if rel is None:
            return str(imm)
        r = self.src(rel, [0], "i")
        return ("%s + %d" % (r, imm)) if imm else r

    def src(self, o, dcomps, kind="f"):
        """Expression for a source operand reading the components selected for dest comps dcomps.
        kind: f float, i int, u uint."""
        sel = o.comps()
        picked = [sel[c] for c in dcomps] if o.ncomp == 4 else [0] * len(dcomps)
        n = len(picked)
        if o.type == 4:  # immediate
            vals = [o.imm[c] if c < len(o.imm) else o.imm[0] for c in picked]
            if kind == "f":
                lit = [self._flit(v) for v in vals]
            elif kind == "i":
                lit = [str(v - (1 << 32) if v & 0x80000000 else v) for v in vals]
            else:
                lit = ["0x%x" % v if v > 0xFFFF else str(v) for v in vals]
            ty = {"f": "float", "i": "int", "u": "uint"}[kind]
            e = lit[0] if n == 1 or len(set(lit)) == 1 and n == 1 else "%s%d(%s)" % (ty, n, ", ".join(lit))
            if n > 1 and len(set(lit)) == 1:
                e = "%s%d(%s)" % (ty, n, ", ".join(lit))
        elif o.type == 8:
            e = self._cb_expr(o, picked)
            e = self._cast(e, kind)
        elif o.type == 9:
            imm, rel = o.idx[0]
            e = "icb[%s].%s" % (self._index(imm, rel), self._swizzle(picked))
            e = {"f": "asfloat(%s)", "i": "asint(%s)", "u": "%s"}[kind] % e
        else:
            base = self._base(o)
            e = "%s.%s" % (base, self._swizzle(picked)) if o.ncomp == 4 else base
            if o.type == 1 and o.ncomp != 4:
                e = base
            e = self._cast(e, kind)
        if o.mod & 2:
            e = "abs(%s)" % e
        if o.mod & 1:
            e = "-%s" % e if re.fullmatch(r"[\w.\[\]]+", e) else "-(%s)" % e
        return e

    def _cast(self, e, kind):
        return {"f": e, "i": "asint(%s)" % e, "u": "asuint(%s)" % e}[kind]

    def _flit(self, u):
        f = _f32(u)
        if f != f or f in (float("inf"), float("-inf")) or (u & 0x7F800000 == 0 and u & 0x7FFFFF):
            return "asfloat(0x%08x)" % u
        if u == 0x80000000:
            return "-0.0"
        for prec in range(1, 10):  # shortest text that round-trips to the same float32 bits
            r = "%.*g" % (prec, f)
            if struct.unpack("<I", struct.pack("<f", float(r)))[0] == u:
                break
        if "e" not in r and "." not in r and "inf" not in r:
            r += ".0"
        return r

    def _cb_expr(self, o, picked):
        reg = o.idx[0][0]
        imm, rel = o.idx[1] if len(o.idx) > 1 else (0, None)
        if rel is not None:
            # dynamic index: find the array param the base offset falls in
            hit = self.bind.cb_component(reg, imm, 0)
            if hit and hit[1] is not None:
                name, r_, _ = hit
                idx = self.src(rel, [0], "i")
                if r_:
                    idx = "%s + %d" % (idx, r_)
                return "%s[%s].%s" % (name, idx, self._swizzle(picked))
            self.unnamed.add((reg, imm))
            return "cb%d[%s + %d].%s" % (reg, self.src(rel, [0], "i"), imm, self._swizzle(picked))
        parts = []
        for c in picked:
            hit = self.bind.cb_component(reg, imm, c)
            if hit is None:
                self.unnamed.add((reg, imm))
                parts.append(("cb%d[%d]" % (reg, imm), c, True))
            elif hit[1] is not None:
                parts.append(("%s[%d]" % (hit[0], hit[1]), hit[2], False))
            else:
                parts.append((hit[0], hit[2], False))
        # group consecutive comps of the same base
        groups = []
        for base, c, raw in parts:
            if groups and groups[-1][0] == base:
                groups[-1][1].append(c)
            else:
                groups.append([base, [c], raw])
        dims = self._param_dims(reg)
        exprs = []
        for base, cs, raw in groups:
            if not raw and dims.get(base, 4) == 1:
                exprs.append(base if len(cs) == 1 else "%s.%s" % (base, "x" * len(cs)))
            else:
                exprs.append("%s.%s" % (base, self._swizzle(cs)))
        if len(exprs) == 1:
            return exprs[0]
        return "float%d(%s)" % (len(picked), ", ".join(exprs))

    def _param_dims(self, reg):
        info = self.bind.cb.get(reg)
        if not info:
            return {}
        return {ident(name): dim for (_, _, name, kind, arr, _, dim) in info[1] if kind.startswith("vec") and not arr}

    def dst(self, o):
        if o.type == 13:
            return None, []
        comps = o.mask_list()
        base = self._base(o)
        if o.ncomp == 4:
            return "%s.%s" % (base, self._swizzle(comps)), comps
        return base, [0]

    # --- emit helpers ---------------------------------------------------
    def emit(self, s):
        self.lines.append("  " * self.indent + s)

    def assign(self, ins, d, expr, kind="f"):
        dname, comps = self.dst(d)
        if dname is None:
            return
        if kind != "f":
            expr = "asfloat(%s)" % expr
        if ins.sat:
            expr = "saturate(%s)" % expr
        self.emit("%s = %s;" % (dname, expr))

    def vec(self, n, kind="f"):
        return {"f": "float", "i": "int", "u": "uint"}[kind] + (str(n) if n > 1 else "")

    # --- main -------------------------------------------------------------
    def run(self):
        dx = self.dx
        body = []
        self.lines = body
        A = {0: "%s + %s", 56: "%s * %s", 14: "%s / %s"}
        F1 = {25: "exp2", 26: "frac", 47: "log2", 64: "round", 65: "floor", 66: "ceil", 67: "trunc",
              68: "rsqrt", 75: "sqrt", 129: "rcp", 11: "ddx", 12: "ddy", 122: "ddx_coarse", 123: "ddx_fine",
              124: "ddy_coarse", 125: "ddy_fine"}
        CMPF = {24: "==", 29: ">=", 49: "<", 57: "!="}
        CMPI = {32: ("==", "i"), 33: (">=", "i"), 34: ("<", "i"), 39: ("!=", "i"), 79: ("<", "u"), 80: (">=", "u")}
        BINI = {30: ("+", "i"), 38: ("*", "i"), 1: ("&", "u"), 60: ("|", "u"), 87: ("^", "u"), 41: ("<<", "i"),
                42: (">>", "i"), 85: (">>", "u")}
        for ins in dx.instructions:
            op = ins.op
            o = ins.ops
            try:
                if op in (88, 89, 90, 95, 96, 97, 98, 99, 100, 101, 102, 103, 106, 91, 143, 147,
                          148, 149, 150, 151, 152, 155, 206):
                    if op == 88:
                        self.res[o[0].idx[0][0]] = ((ins.tok >> 11) & 0x1F, ins.extra[0] if ins.extra else 0)
                    elif op == 90:
                        self.samplers[o[0].idx[0][0]] = (ins.tok >> 11) & 0xF
                    continue
                if op in (162, 161):
                    self.sbuf[o[0].idx[0][0]] = ins.extra[0] if (op == 162 and ins.extra) else 0
                    continue
                if op in (156, 157, 158):
                    self.uavs[o[0].idx[0][0]] = ({156: "typed", 157: "raw", 158: "struct"}[op],
                                                 ins.extra[0] if (op == 158 and ins.extra) else
                                                 ((ins.tok >> 11) & 0x1F, ins.extra[0] if ins.extra else 0),
                                                 bool((ins.tok >> 23) & 1))
                    continue
                if op == 93:
                    self.gs["in"] = (ins.tok >> 11) & 0x3F
                    continue
                if op == 92:
                    self.gs["out"] = (ins.tok >> 11) & 0x7F
                    continue
                if op == 94:
                    self.gs["max"] = ins.extra[0] if ins.extra else 1
                    continue
                if op == 104:
                    self.temps = ins.extra[0] if ins.extra else 0
                    continue
                if op == 105:
                    self.itemps[ins.extra[0]] = (ins.extra[1], ins.extra[2])
                    continue
                if op == 53:
                    if ins.extra and ins.extra[0] == 3:
                        self.icb = ins.data
                    continue
                if op in A:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], A[op] % (self.src(o[1], comps), self.src(o[2], comps)))
                elif op == 50:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], "%s * %s + %s" % tuple(self.src(x, comps) for x in o[1:4]))
                elif op in (51, 52):
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], "%s(%s, %s)" % ("min" if op == 51 else "max",
                                                           self.src(o[1], comps), self.src(o[2], comps)))
                elif op == 54:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], self.src(o[1], comps))
                elif op in F1:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], "%s(%s)" % (F1[op], self.src(o[1], comps)))
                elif op in (15, 16, 17):
                    n = {15: 2, 16: 3, 17: 4}[op]
                    rng = list(range(n))
                    self.assign(ins, o[0], "dot(%s, %s)" % (self.src(o[1], rng), self.src(o[2], rng)))
                elif op in CMPF:
                    dname, comps = self.dst(o[0])
                    n = len(comps)
                    self.assign(ins, o[0], "(%s %s %s) ? %s : %s" % (
                        self.src(o[1], comps), CMPF[op], self.src(o[2], comps),
                        self._ones(n), self._zeros(n)), "u")
                elif op in CMPI:
                    dname, comps = self.dst(o[0])
                    sym, k = CMPI[op]
                    n = len(comps)
                    self.assign(ins, o[0], "(%s %s %s) ? %s : %s" % (
                        self.src(o[1], comps, k), sym, self.src(o[2], comps, k), self._ones(n), self._zeros(n)), "u")
                elif op in BINI:
                    dname, comps = self.dst(o[0])
                    sym, k = BINI[op]
                    a, b = self.src(o[1], comps, k), self.src(o[2], comps, k if op not in (41, 42, 85) else "u")
                    if op in (41, 42, 85):
                        b = "(%s & 31)" % b
                    self.assign(ins, o[0], "%s %s %s" % (a, sym, b), k)
                elif op == 35 or op == 82:
                    dname, comps = self.dst(o[0])
                    k = "i" if op == 35 else "u"
                    self.assign(ins, o[0], "%s * %s + %s" % tuple(self.src(x, comps, k) for x in o[1:4]), k)
                elif op in (36, 37, 83, 84):
                    dname, comps = self.dst(o[0])
                    k = "i" if op in (36, 37) else "u"
                    fn = "max" if op in (36, 83) else "min"
                    self.assign(ins, o[0], "%s(%s, %s)" % (fn, self.src(o[1], comps, k), self.src(o[2], comps, k)), k)
                elif op == 40:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], "-%s" % self.src(o[1], comps, "i"), "i")
                elif op == 59:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], "~%s" % self.src(o[1], comps, "u"), "u")
                elif op == 43:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], "(%s)%s" % (self.vec(len(comps)), self.src(o[1], comps, "i")))
                elif op == 86:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], "(%s)%s" % (self.vec(len(comps)), self.src(o[1], comps, "u")))
                elif op in (27, 28):
                    dname, comps = self.dst(o[0])
                    k = "i" if op == 27 else "u"
                    self.assign(ins, o[0], "(%s)%s" % (self.vec(len(comps), k), self.src(o[1], comps)), k)
                elif op == 55:
                    dname, comps = self.dst(o[0])
                    self.assign(ins, o[0], "(%s != 0) ? %s : %s" % (
                        self.src(o[1], comps, "u"), self.src(o[2], comps), self.src(o[3], comps)))
                elif op == 77:  # sincos dst_sin, dst_cos, src
                    for k, fn in ((0, "sin"), (1, "cos")):
                        if o[k].type != 13:
                            dname, comps = self.dst(o[k])
                            e = "%s(%s)" % (fn, self.src(o[2], comps))
                            self.emit("%s = %s;" % (dname, "saturate(%s)" % e if ins.sat else e))
                elif op in (78, 81):  # udiv/umul: two dests
                    srcs = o[2:4]
                    for k, sym in ((0, "/" if op == 78 else "*hi*"), (1, "%" if op == 78 else "*")):
                        if o[k].type == 13:
                            continue
                        dname, comps = self.dst(o[k])
                        if sym == "*hi*":
                            self.emit("// umul high part not representable in HLSL: %s" % dname)
                            continue
                        self.emit("%s = asfloat(%s %s %s);" % (dname, self.src(srcs[0], comps, "u"), sym,
                                                               self.src(srcs[1], comps, "u")))
                elif op in (138, 139):  # ubfe / ibfe width, offset, src
                    dname, comps = self.dst(o[0])
                    k = "u" if op == 138 else "i"
                    w, ofs, s = self.src(o[1], comps, "u"), self.src(o[2], comps, "u"), self.src(o[3], comps, k)
                    self.assign(ins, o[0], "((%s << (32 - %s - %s)) >> (32 - %s))" % (s, w, ofs, w), k)
                elif op == 140:  # bfi width, offset, src, base
                    dname, comps = self.dst(o[0])
                    w, ofs, s, b = (self.src(x, comps, "u") for x in o[1:5])
                    m = "(((1u << %s) - 1) << %s)" % (w, ofs)
                    self.assign(ins, o[0], "((%s << %s) & %s) | (%s & ~%s)" % (s, ofs, m, b, m), "u")
                elif op in (134, 135, 136, 137, 141, 130, 131):
                    dname, comps = self.dst(o[0])
                    fn = {134: "countbits", 135: "firstbithigh", 136: "firstbitlow", 137: "firstbithigh",
                          141: "reversebits", 130: "f32tof16", 131: "f16tof32"}[op]
                    k = "f" if op == 130 else ("i" if op == 137 else "u")
                    rk = "f" if op == 131 else "u"
                    self.assign(ins, o[0], "%s(%s)" % (fn, self.src(o[1], comps, k)), rk)
                elif op in (69, 70, 71, 72, 73, 74, 45, 46, 109, 126, 127, 128, 108):
                    self.sample(ins)
                elif op == 61:
                    self.resinfo(ins)
                elif op in (165, 167):
                    self.buf_load(ins)
                elif op in (166, 168):
                    self.buf_store(ins)
                elif op in (178, 179):
                    dname, comps = self.dst(o[0])
                    fn = "IncrementCounter" if op == 178 else "DecrementCounter"
                    self.emit("%s = asfloat(%s.%s());" % (dname, self._res_name(30, o[1].idx[0][0]), fn))
                elif op == 163:  # ld_uav_typed dst, addr, u
                    dname, comps = self.dst(o[0])
                    reg = o[2].idx[0][0]
                    kind, info, _ = self.uavs.get(reg, ("typed", (3, 0x5555), False))
                    nc = RES_COORDS.get(info[0], 2) if isinstance(info, tuple) else 2
                    rsel = o[2].comps()
                    self.emit("%s = %s[%s].%s;" % (dname, self._res_name(30, reg), self.src(o[1], list(range(nc)), "u"),
                                                   self._swizzle([rsel[c] for c in comps])))
                elif op == 164:  # store_uav_typed u, addr, value
                    reg = o[0].idx[0][0]
                    kind, info, _ = self.uavs.get(reg, ("typed", (3, 0x5555), False))
                    nc = RES_COORDS.get(info[0], 2) if isinstance(info, tuple) else 2
                    self.emit("%s[%s] = %s;" % (self._res_name(30, reg), self.src(o[1], list(range(nc)), "u"),
                                                self.src(o[2], [0, 1, 2, 3])))
                elif op == 31:
                    self.emit("if (%s %s 0) {" % (self.src(o[0], [0], "u"), "!=" if ins.test_nz else "=="))
                    self.indent += 1
                elif op == 18:
                    self.indent -= 1
                    self.emit("} else {")
                    self.indent += 1
                elif op in (21, 22, 23):
                    self.indent -= 1
                    self.emit("}")
                elif op == 48:
                    self.emit("while (true) {")
                    self.indent += 1
                elif op == 2:
                    self.emit("break;")
                elif op == 7:
                    self.emit("continue;")
                elif op in (3, 8):
                    self.emit("if (%s %s 0) %s;" % (self.src(o[0], [0], "u"), "!=" if ins.test_nz else "==",
                                                     "break" if op == 3 else "continue"))
                elif op == 13:
                    self.emit("if (%s %s 0) discard;" % (self.src(o[0], [0], "u"), "!=" if ins.test_nz else "=="))
                elif op == 76:
                    self.emit("switch (%s) {" % self.src(o[0], [0], "i"))
                    self.indent += 1
                elif op == 6:
                    self.indent -= 1
                    self.emit("case %s:" % self.src(o[0], [0], "i"))
                    self.indent += 1
                elif op == 10:
                    self.indent -= 1
                    self.emit("default:")
                    self.indent += 1
                elif op == 62:
                    self.emit("__RETURN__")
                elif op == 63:
                    self.emit("if (%s %s 0) { __RETURN_INLINE__ }" % (self.src(o[0], [0], "u"),
                                                                     "!=" if ins.test_nz else "=="))
                elif op == 58:
                    continue
                elif op in (19, 117):
                    self.emit("__EMIT__")
                elif op in (9, 118):
                    self.emit("__CUT__")
                elif op in (20, 119):
                    self.emit("__EMIT__")
                    self.emit("__CUT__")
                else:
                    self.emit("// not decompiled: %s" % disassemble_one(ins))
            except Exception as e:
                self.emit("// decompile error (%s): %s" % (e, disassemble_one(ins)))
        return self.finish(body)

    def _ones(self, n):
        return "0xffffffff" if n == 1 else "uint%d(%s)" % (n, ", ".join(["0xffffffff"] * n))

    def _zeros(self, n):
        return "0" if n == 1 else "uint%d(%s)" % (n, ", ".join(["0"] * n))

    def _tex_name(self, reg):
        return ident(self.bind.tex.get(reg, "t%d" % reg))

    def _samp_name(self, reg):
        return ident(self.bind.samp.get(reg, "s%d" % reg))

    def sample(self, ins):
        op, o = ins.op, ins.ops
        d = o[0]
        dname, comps = self.dst(d)
        if op in (45, 46):  # ld / ld_ms: dst, addr, resource [, sampleIndex]
            res = o[2]
            reg = res.idx[0][0]
            dim = self.res.get(reg, (3, 0))[0]
            nc = RES_COORDS.get(dim, 2)
            tname = self._tex_name(reg)
            if dim == 1:
                call = "%s.Load(%s)" % (tname, self.src(o[1], [0], "i"))
            elif op == 46:
                call = "%s.Load(%s, %s)" % (tname, self.src(o[1], list(range(nc)), "i"), self.src(o[3], [0], "i"))
            else:
                call = "%s.Load(%s)" % (tname, self.src(o[1], list(range(nc + 1)), "i"))
        elif op == 108:  # lod dst, coord, resource, sampler
            res, smp = o[2], o[3]
            reg = res.idx[0][0]
            nc = RES_COORDS.get(self.res.get(reg, (3, 0))[0], 2)
            call = "float4(%s.CalculateLevelOfDetail(%s, %s), %s.CalculateLevelOfDetailUnclamped(%s, %s), 0, 0)" % (
                self._tex_name(reg), self._samp_name(smp.idx[0][0]), self.src(o[1], list(range(nc))),
                self._tex_name(reg), self._samp_name(smp.idx[0][0]), self.src(o[1], list(range(nc))))
        else:
            if op in (127, 128):  # gather4_po*: dst, addr, offset, res, samp[, ref]
                coord, offset, res, smp = o[1], o[2], o[3], o[4]
                extra_ops = o[5:]
            else:
                coord, res, smp = o[1], o[2], o[3]
                offset = None
                extra_ops = o[4:]
            reg = res.idx[0][0]
            dim = self.res.get(reg, (3, 0))[0]
            nc = RES_COORDS.get(dim, 2)
            tname, sname = self._tex_name(reg), self._samp_name(smp.idx[0][0])
            c = self.src(coord, list(range(nc)))
            args = [sname, c]
            if op == 72:
                args.append(self.src(extra_ops[0], [0]))
                fn = "SampleLevel"
            elif op == 74:
                args.append(self.src(extra_ops[0], [0]))
                fn = "SampleBias"
            elif op == 73:
                gc = list(range(RES_COORDS.get(dim, 2) if dim not in (6, 10) else 3))
                gc = list(range(min(len(gc), 3)))
                args += [self.src(extra_ops[0], gc), self.src(extra_ops[1], gc)]
                fn = "SampleGrad"
            elif op == 70:
                args.append(self.src(extra_ops[0], [0]))
                fn = "SampleCmp"
            elif op == 71:
                args.append(self.src(extra_ops[0], [0]))
                fn = "SampleCmpLevelZero"
            elif op in (109, 127):
                ch = smp.sel if smp.mode == 2 else 0
                fn = ["GatherRed", "GatherGreen", "GatherBlue", "GatherAlpha"][ch]
                if offset is not None:
                    args.append(self.src(offset, [0, 1], "i"))
            elif op in (126, 128):
                fn = "GatherCmpRed"
                args.append(self.src(extra_ops[0], [0]))
                if offset is not None:
                    args.insert(3, self.src(offset, [0, 1], "i"))
            else:
                fn = "Sample"
            if ins.aoff and any(ins.aoff) and op not in (126, 127, 128, 109):
                nofs = {2: 1, 3: 2, 5: 3, 7: 1, 8: 2}.get(dim, 2)
                args.append("int%s(%s)" % (str(nofs) if nofs > 1 else "", ", ".join(str(v) for v in ins.aoff[:nofs])))
            call = "%s.%s(%s)" % (tname, fn, ", ".join(args))
            res = res
        # pick result components through the resource swizzle
        if op in (70, 71, 126, 128) and op not in (126, 128):
            e = call  # scalar compare result
            if len(comps) > 1:
                e = "(%s).%s" % (call, "x" * len(comps))
        else:
            rsel = (o[2] if op in (45, 46, 108) else (o[3] if op in (127, 128) else o[2])).comps()
            e = "%s.%s" % (call, self._swizzle([rsel[c] for c in comps]))
        if dname is not None:
            if op in (45, 46) and self.res.get((o[2].idx[0][0]), (3, 0x5555))[1] & 0xF in (3, 4):
                e = "asfloat(%s)" % e
            self.emit("%s = %s;" % (dname, "saturate(%s)" % e if ins.sat else e))

    def _dword_ref(self, res, idx_expr, off_op, k):
        """Expression for dword k past the byte offset of a structured/raw buffer element."""
        reg = res.idx[0][0]
        name = self._res_name(res.type, reg)
        if off_op.type == 4:
            dw = "%d" % (off_op.imm[0] // 4 + k)
        else:
            dw = "(%s >> 2) + %d" % (self.src(off_op, [0], "u"), k)
        if idx_expr is None:  # raw
            return "%s.Load((%s) << 2)" % (name, dw) if res.type == 7 else "%s.Load((%s) << 2)" % (name, dw)
        return "%s[%s].d[%s]" % (name, idx_expr, dw)

    def buf_load(self, ins):
        o = ins.ops
        dname, comps = self.dst(o[0])
        if ins.op == 167:
            idx, off, res = self.src(o[1], [0], "u"), o[2], o[3]
        else:
            idx, off, res = None, o[1], o[2]
        rsel = res.comps()
        parts = [self._dword_ref(res, idx, off, rsel[c]) for c in comps]
        e = parts[0] if len(parts) == 1 else "uint%d(%s)" % (len(parts), ", ".join(parts))
        if dname is not None:
            self.emit("%s = asfloat(%s);" % (dname, e))

    def buf_store(self, ins):
        o = ins.ops
        u = o[0]
        if ins.op == 168:
            idx, off, val = self.src(o[1], [0], "u"), o[2], o[3]
        else:
            idx, off, val = None, o[1], o[2]
        comps = u.mask_list()
        for k, c in enumerate(comps):
            ref = self._dword_ref(u, idx, off, c)
            v = self.src(val, [c], "u")
            if idx is None:
                name = self._res_name(30, u.idx[0][0])
                ref_off = ref[ref.index("Load(") + 5:-1]
                self.emit("%s.Store(%s, %s);" % (name, ref_off, v))
            else:
                self.emit("%s = %s;" % (ref, v))

    def resinfo(self, ins):
        o = ins.ops
        dname, comps = self.dst(o[0])
        reg = o[2].idx[0][0]
        dim = self.res.get(reg, (3, 0))[0]
        rt = (ins.tok >> 11) & 3
        tname = self._tex_name(reg)
        mip = self.src(o[1], [0], "u")
        n = {2: 1, 3: 2, 5: 3, 6: 2, 7: 2, 8: 3, 10: 3}.get(dim, 2)
        names = ["__w", "__h", "__d"][:n]
        self.emit("{ uint %s, __levels; %s.GetDimensions(%s, %s, __levels);" % (
            ", ".join(names), tname, mip, ", ".join(names)))
        vals = names + ["0"] * (3 - n) + ["__levels"]
        if rt == 2:
            vec = "uint4(%s)" % ", ".join(vals)
            e = "asfloat(%s)" % vec
        elif rt == 1:
            e = "float4(1.0 / float3(%s), (float)__levels)" % ", ".join(
                ["max(%s, 1)" % v if v != "0" else "1" for v in vals[:3]])
        else:
            e = "float4(%s)" % ", ".join(vals)
        rsel = o[2].comps()
        self.emit("  %s = (%s).%s; }" % (dname, e, self._swizzle([rsel[c] for c in comps])))

    # --- assemble final source ---------------------------------------------
    def finish(self, body):
        dx = self.dx
        L = []
        # constant buffers
        for reg in sorted(self.bind.cb):
            cname, params, size = self.bind.cb[reg]
            L.append("cbuffer %s : register(b%d)\n{" % (ident(cname.replace("$", "")), reg))
            seen = set()
            for start, sz, name, kind, arr, stride, dim in params:
                nm = ident(name)
                if nm in seen:
                    continue
                seen.add(nm)
                creg, comp = divmod(start, 16)
                po = "c%d%s" % (creg, "." + "xyzw"[comp // 4] if comp else "")
                if kind == "mat":
                    n = sz // 16
                    L.append("  float4 %s[%d] : packoffset(c%d);   // %s matrix registers" % (
                        nm, n, creg, "float4x4" if n == 4 else "%d x float4x4" % (n // 4)))
                elif kind == "struct":
                    n = max(1, sz // 16)
                    L.append("  float4 %s[%d] : packoffset(c%d);   // struct data" % (nm, n, creg))
                elif arr:
                    L.append("  float4 %s[%d] : packoffset(c%d);" % (nm, arr, creg))
                else:
                    L.append("  %s %s : packoffset(%s);" % (self.vec(dim), nm, po))
            L.append("}")
            L.append("")
        # resources
        for reg in sorted(self.sbuf):
            st = self.sbuf[reg]
            if st:
                L.append("struct %s_t { uint d[%d]; };" % (self._tex_name(reg), max(1, st // 4)))
                L.append("StructuredBuffer<%s_t> %s : register(t%d);" % (self._tex_name(reg), self._tex_name(reg), reg))
            else:
                L.append("ByteAddressBuffer %s : register(t%d);" % (self._tex_name(reg), reg))
        for reg in sorted(self.uavs):
            kind, info, counter = self.uavs[reg]
            nm = self._res_name(30, reg)
            if kind == "struct":
                L.append("struct %s_t { uint d[%d]; };" % (nm, max(1, info // 4)))
                L.append("RWStructuredBuffer<%s_t> %s : register(u%d);%s" % (
                    nm, nm, reg, "   // has append/consume counter" if counter else ""))
            elif kind == "raw":
                L.append("RWByteAddressBuffer %s : register(u%d);" % (nm, reg))
            else:
                L.append("RW%s<float4> %s : register(u%d);" % (RES_HLSL.get(info[0], "Texture2D"), nm, reg))
        for reg in sorted(self.res):
            dim, rt = self.res[reg]
            t0 = RET_TYPE.get(rt & 0xF, "float")
            ty = {"sint": "int4", "uint": "uint4"}.get(t0, "float4")
            L.append("%s<%s> %s : register(t%d);" % (RES_HLSL.get(dim, "Texture2D"), ty, self._tex_name(reg), reg))
        for reg in sorted(self.samplers):
            mode = self.samplers[reg]
            L.append("%s %s : register(s%d);" % ("SamplerComparisonState" if mode == 1 else "SamplerState",
                                                 self._samp_name(reg), reg))
        if self.res or self.samplers or self.sbuf or self.uavs:
            L.append("")
        if self.icb is not None:
            vals = self.icb
            rows = ["  uint4(%s)" % ", ".join("0x%08x" % v for v in (vals[i:i + 4] + [0, 0, 0, 0])[:4])
                    for i in range(0, len(vals), 4)]
            L.append("static const uint4 icb[%d] = {\n%s };" % (len(rows), ",\n".join(rows)))
            L.append("")
        # signature
        params, unpack, pack = [], [], []
        inputs_by_reg = {}
        for e in dx.inputs:
            if e.sv in (0,) or dx.stage != "ps" or e.name.upper().startswith("SV_"):
                pass
            inputs_by_reg.setdefault(e.reg, []).append(e)
        for reg in sorted(inputs_by_reg):
            els = inputs_by_reg[reg]
            for e in els:
                comps = [c for c in range(4) if e.mask & (1 << c)]
                if not comps:
                    continue
                n = len(comps)
                base = {1: "uint", 2: "int"}.get(e.ctype, "float")
                if e.name.upper() == "SV_ISFRONTFACE":
                    base, n = "bool", 1
                pname = "v%d_%s" % (reg, self._swizzle(comps)) if (len(els) > 1 or comps[0] != 0) else "v%d_in" % reg
                sem = e.name + (str(e.index) if (e.index or not e.name.upper().startswith("SV_")) else "")
                interp = "nointerpolation " if dx.stage == "ps" and base in ("uint", "int") else ""
                params.append("  %s%s%s %s : %s" % (interp, base, n if n > 1 else "", pname, sem))
                if base == "bool":
                    unpack.append("v%d.%s = %s ? asfloat(0xffffffff) : 0.0;" % (reg, self._swizzle(comps), pname))
                elif base in ("uint", "int"):
                    unpack.append("v%d.%s = asfloat(%s);" % (reg, self._swizzle(comps), pname))
                else:
                    unpack.append("v%d.%s = %s;" % (reg, self._swizzle(comps), pname))
        n_in = len(params)
        out_regs = {}
        for e in dx.outputs:
            out_regs.setdefault(e.reg, []).append(e)
        out_names = []
        for reg in sorted(out_regs):
            els = out_regs[reg]
            for e in els:
                comps = [c for c in range(4) if e.mask & (1 << c)]
                nm = e.name.upper()
                if nm in ("SV_DEPTH", "SV_DEPTHGREATEREQUAL", "SV_DEPTHLESSEQUAL"):
                    params.append("  out float oDepth_out : %s" % e.name)
                    pack.append("oDepth_out = oDepth;")
                    out_names.append("oDepth")
                    continue
                if nm == "SV_COVERAGE":
                    params.append("  out uint oMask_out : SV_Coverage")
                    pack.append("oMask_out = asuint(oMask);")
                    continue
                if not comps:
                    continue
                n = len(comps)
                base = {1: "uint", 2: "int"}.get(e.ctype, "float")
                pname = "o%d_%s" % (reg, self._swizzle(comps)) if (len(els) > 1 or comps[0] != 0) else "o%d_out" % reg
                sem = e.name + (str(e.index) if (e.index or not nm.startswith("SV_") or nm == "SV_TARGET") else "")
                params.append("  out %s%s %s : %s" % (base, n if n > 1 else "", pname, sem))
                if base == "float":
                    pack.append("%s = o%d.%s;" % (pname, reg, self._swizzle(comps)))
                else:
                    pack.append("%s = as%s(o%d.%s);" % (pname, base, reg, self._swizzle(comps)))
        gs = dx.stage == "gs"
        if gs:
            nv = {1: 1, 2: 2, 3: 3, 6: 4, 7: 6}.get(self.gs["in"], 1)
            prim = {1: "point", 2: "line", 3: "triangle", 6: "lineadj", 7: "triangleadj"}.get(self.gs["in"], "point")
            stream = {1: "PointStream", 3: "LineStream", 5: "TriangleStream"}.get(self.gs["out"], "TriangleStream")
            L.append("struct GSIn\n{\n%s\n};\n" % "\n".join(p_ + ";" for p_ in params[:n_in]))
            L.append("struct GSOut\n{\n%s\n};\n" % "\n".join(p_.replace("  out ", "  ", 1) + ";"
                                                                for p_ in params[n_in:]))
            L.append("[maxvertexcount(%d)]\nvoid main(%s GSIn vin[%d], inout %s<GSOut> stream)\n{" % (
                self.gs["max"], prim, nv, stream))
            gs_unpack = []
            for k in range(nv):
                for u in unpack:
                    u = re.sub(r"^v(\d+)\.", lambda m: "v[%d][%s]." % (k, m.group(1)), u)
                    u = re.sub(r"= (?:asfloat\()?(v\d+_\w+)", lambda m: m.group(0).replace(
                        m.group(1), "vin[%d].%s" % (k, m.group(1))), u)
                    gs_unpack.append(u)
            unpack = gs_unpack
            emit_code = "{ GSOut gso; %s stream.Append(gso); }" % " ".join(
                re.sub(r"^(\w+) =", r"gso.\1 =", p_) for p_ in pack)
            pack = []
        else:
            L.append("void main(\n%s)\n{" % ",\n".join(params))
        locals_ = []
        if self.temps:
            locals_.append("  float4 %s;" % ", ".join("r%d" % i for i in range(self.temps)))
        for reg, (count, comps) in sorted(self.itemps.items()):
            locals_.append("  float4 x%d[%d];" % (reg, count))
        vregs = sorted(inputs_by_reg)
        if vregs and gs:
            locals_.append("  float4 v[%d][%d];" % (nv, max(vregs) + 1))
        elif vregs:
            locals_.append("  float4 %s;" % ", ".join("v%d = 0" % r for r in vregs))
        oregs = sorted(r for r in out_regs if any(
            e.name.upper() not in ("SV_DEPTH", "SV_COVERAGE", "SV_DEPTHGREATEREQUAL", "SV_DEPTHLESSEQUAL")
            for e in out_regs[r]))
        if oregs:
            locals_.append("  float4 %s;" % ", ".join("o%d = 0" % r for r in oregs))
        if "oDepth" in out_names:
            locals_.append("  float oDepth = 0;")
        if any(e.name.upper() == "SV_COVERAGE" for e in dx.outputs):
            locals_.append("  float oMask = 0;")
        L += locals_
        L += ["  " + u for u in unpack]
        L.append("")
        packing = " ".join(pack)
        for line in body:
            if line.strip() == "__RETURN__":
                ind = line[:len(line) - len(line.lstrip())]
                L.append("%s%s return;" % (ind, packing) if packing else "%sreturn;" % ind)
            elif gs and line.strip() in ("__EMIT__", "__CUT__"):
                ind = line[:len(line) - len(line.lstrip())]
                L.append(ind + (emit_code if line.strip() == "__EMIT__" else "stream.RestartStrip();"))
            else:
                L.append(line.replace("__RETURN_INLINE__", (packing + " return;").strip()))
        L.append("}")
        src = "\n".join(L) + "\n"
        return src


def disassemble_one(ins):
    class _D:
        pass
    d = _D()
    d.stage, d.major, d.minor, d.instructions = "", 0, 0, [ins]
    return disassemble(d).split("\n", 1)[1] if "\n" in disassemble(d) else ""


# --------------------------------------------------------------------------
# ShaderLab reconstruction
# --------------------------------------------------------------------------

def _pname(v):
    """Property name driving a state value, or None (Unity writes '<noninit>' for none)."""
    n = v.get("name") if isinstance(v, dict) else None
    return n if n and not n.startswith("<") else None


def _fv(v, enum=None, fmt=None):
    """SerializedShaderFloatValue -> ShaderLab text ([_Prop] when driven by a property)."""
    if isinstance(v, dict):
        if _pname(v):
            return "[%s]" % _pname(v)
        val = v.get("val", 0)
    else:
        val = v
    if enum is not None:
        i = int(round(val))
        return enum[i] if 0 <= i < len(enum) else str(i)
    if fmt:
        return fmt(val)
    return ("%g" % val)


def _colmask(v):
    if _pname(v):
        return "[%s]" % _pname(v)
    m = int(v.get("val", 15) if isinstance(v, dict) else v)
    if m == 0:
        return "0"
    s = ("R" if m & 8 else "") + ("G" if m & 4 else "") + ("B" if m & 2 else "") + ("A" if m & 1 else "")
    return s


def _prop_line(p):
    attrs = "".join("[%s]" % a for a in p.get("m_Attributes", []))
    fl = p.get("m_Flags", 0)
    for bit, nm in ((1, "HideInInspector"), (2, "PerRendererData"), (4, "NoScaleOffset"), (8, "Normal"),
                    (16, "HDR"), (32, "Gamma"), (64, "NonModifiableTextureData")):
        if fl & bit and ("[%s]" % nm) not in attrs:
            attrs += "[%s]" % nm
    t = p.get("m_Type", 2)
    dv = [p.get("m_DefValue[%d]" % i, 0) for i in range(4)]
    name, desc = p["m_Name"], p.get("m_Description", "").replace('"', "'")
    if t == 0:
        body = '("%s", Color) = (%g,%g,%g,%g)' % (desc, *dv)
    elif t == 1:
        body = '("%s", Vector) = (%g,%g,%g,%g)' % (desc, *dv)
    elif t == 2:
        body = '("%s", Float) = %g' % (desc, dv[0])
    elif t == 3:
        body = '("%s", Range(%g, %g)) = %g' % (desc, dv[1], dv[2], dv[0])
    elif t == 5:
        body = '("%s", Int) = %d' % (desc, int(dv[0]))
    else:
        dt = p.get("m_DefTexture", {})
        dim = TEX_DIMS.get(dt.get("m_TexDim", 2), "2D")
        body = '("%s", %s) = "%s" {}' % (desc, dim, dt.get("m_DefaultName", "white"))
    return ("%s %s %s" % (attrs, name, body)) if attrs else ("%s %s" % (name, body))


def _tags(tags):
    if not tags:
        return None
    items = tags.get("tags") if isinstance(tags, dict) else tags
    if not items:
        return None
    return "Tags { %s }" % " ".join('"%s"="%s"' % (k, v) for k, v in items)


def _state_lines(st):
    L = []
    rt = st.get("rtBlend0") or {}
    src, dst = rt.get("srcBlend"), rt.get("destBlend")
    srca, dsta = rt.get("srcBlendAlpha"), rt.get("destBlendAlpha")
    if src is not None:
        b = "Blend %s %s" % (_fv(src, BLEND), _fv(dst, BLEND))
        if (srca and _fv(srca, BLEND) != _fv(src, BLEND)) or (dsta and _fv(dsta, BLEND) != _fv(dst, BLEND)):
            b += ", %s %s" % (_fv(srca, BLEND), _fv(dsta, BLEND))
        if not (b == "Blend One Zero"):
            L.append(b)
        bo = rt.get("blendOp")
        if bo and (_pname(bo) or bo.get("val")):
            L.append("BlendOp %s" % _fv(bo, BLEND_OP))
        cm = rt.get("colMask")
        if cm is not None:
            c = _colmask(cm)
            if c != "RGBA":
                L.append("ColorMask %s" % c)
    if st.get("rtSeparateBlend"):
        L.append("// separate blend per render target (rtBlend1..7 not shown)")
    for key, kw, enum, default in (("zTest", "ZTest", CMP, 4), ("zWrite", "ZWrite", ["Off", "On"], 1),
                                   ("culling", "Cull", CULL, 2), ("zClip", "ZClip", ["False", "True"], 1),
                                   ("alphaToMask", "AlphaToMask", ["Off", "On"], 0),
                                   ("conservative", "Conservative", ["False", "True"], 0)):
        v = st.get(key)
        if v is None:
            continue
        if _pname(v) or int(round(v.get("val", default))) != default:
            L.append("%s %s" % (kw, _fv(v, enum)))
    of, ou = st.get("offsetFactor"), st.get("offsetUnits")
    if of and ou and (_pname(of) or _pname(ou) or of.get("val") or ou.get("val")):
        L.append("Offset %s, %s" % (_fv(of), _fv(ou)))
    sref = st.get("stencilRef")
    sop = st.get("stencilOp") or {}
    sf, sb = st.get("stencilOpFront") or {}, st.get("stencilOpBack") or {}

    def _stencil_used(s):
        if not s:
            return False
        if any(_pname(s.get(k) or {}) or (s.get(k) or {}).get("val", 0) for k in ("pass", "fail", "zFail")):
            return True
        c = s.get("comp") or {}
        return bool(_pname(c)) or int(c.get("val", 8)) not in (8, 0)
    if sref and (_pname(sref) or sref.get("val") or _stencil_used(sf) or _stencil_used(sb) or _stencil_used(sop)):
        S = ["Stencil {", "  Ref %s" % _fv(sref)]
        for key, kw, dflt in (("stencilReadMask", "ReadMask", 255), ("stencilWriteMask", "WriteMask", 255)):
            v = st.get(key)
            if v and (_pname(v) or int(v.get("val", dflt)) != dflt):
                S.append("  %s %s" % (kw, _fv(v)))
        for side, nm in ((sf, "Front"), (sb, "Back")):
            if not side:
                continue
            S.append("  Comp%s %s" % (nm, _fv(side.get("comp", {"val": 8}), CMP)))
            S.append("  Pass%s %s" % (nm, _fv(side.get("pass", {"val": 0}), STENCIL_OP)))
            S.append("  Fail%s %s" % (nm, _fv(side.get("fail", {"val": 0}), STENCIL_OP)))
            S.append("  ZFail%s %s" % (nm, _fv(side.get("zFail", {"val": 0}), STENCIL_OP)))
        S.append("}")
        L += S
    if st.get("lighting"):
        L.append("Lighting On")
    return L


class ShaderExport:
    """Everything decompiled for one Shader object."""

    def __init__(self, shader_dict, platform=4):
        self.d = shader_dict
        self.pf = shader_dict.get("m_ParsedForm") or {}
        self.name = self.pf.get("m_Name") or shader_dict.get("m_Name") or "Shader"
        segs = _blob_segments(shader_dict).get(platform)
        self.platform = platform
        self.subprograms = parse_subprograms(segs) if segs else []

    # programs of a pass: (stage, sub_dict, SubProgram, names)
    def pass_programs(self, ps):
        names = {}
        ni = ps.get("m_NameIndices") or []
        for k, v in ni:
            names[v] = k
        out = []
        for stage, key in (("vs", "progVertex"), ("ps", "progFragment"), ("gs", "progGeometry"),
                           ("hs", "progHull"), ("ds", "progDomain")):
            prog = ps.get(key) or {}
            for sub in prog.get("m_SubPrograms", []):
                bi = sub.get("m_BlobIndex", -1)
                sp = self.subprograms[bi] if 0 <= bi < len(self.subprograms) else None
                kws = [names.get(i, "kw%d" % i) for i in sub.get("m_GlobalKeywordIndices", [])] + \
                      [names.get(i, "kw%d" % i) for i in sub.get("m_LocalKeywordIndices", [])]
                out.append((stage, sub, sp, names, kws))
        return out

    def shaderlab(self, variant_files=None):
        pf = self.pf
        L = ['// Decompiled from %s by the LiS: BtS Remastered Unity importer' % self.name,
             '// Render state, properties, tags and keyword variants are exact. Programs are compiled DX11',
             '// bytecode; their decompiled HLSL is in the files listed per pass.',
             'Shader "%s" {' % self.name, "Properties {"]
        for p in (pf.get("m_PropInfo") or {}).get("m_Props", []):
            L.append("  " + _prop_line(p))
        L.append("}")
        for si, ss in enumerate(pf.get("m_SubShaders", [])):
            L.append("SubShader {")
            t = _tags(ss.get("m_Tags"))
            if t:
                L.append("  " + t)
            if ss.get("m_LOD"):
                L.append("  LOD %d" % ss["m_LOD"])
            for pi, ps in enumerate(ss.get("m_Passes", [])):
                ptype = ps.get("m_Type", 0)
                if ptype == 1:
                    L.append('  UsePass "%s"' % ps.get("m_UseName", ""))
                    continue
                if ptype == 2:
                    L.append('  GrabPass { %s}' % ('"%s" ' % ps["m_TextureName"] if ps.get("m_TextureName") else ""))
                    continue
                st = ps.get("m_State") or {}
                L.append("  Pass {")
                if st.get("m_Name"):
                    L.append('    Name "%s"' % st["m_Name"])
                t = _tags(st.get("m_Tags") or ps.get("m_Tags"))
                if t:
                    L.append("    " + t)
                if st.get("m_LOD"):
                    L.append("    LOD %d" % st["m_LOD"])
                for line in _state_lines(st):
                    L.append("    " + line)
                progs = self.pass_programs(ps)
                kwsets = {}
                for stage, sub, sp, names, kws in progs:
                    kwsets.setdefault(stage, []).append(kws)
                L.append("    // compiled programs (D3D11):")
                for stage in kwsets:
                    allk = sorted({k for ks in kwsets[stage] for k in ks})
                    L.append("    //   %s: %d variants%s" % (STAGE_LONG[stage], len(kwsets[stage]),
                                                         (", keywords: " + " ".join(allk)) if allk else ""))
                if variant_files and (si, pi) in variant_files:
                    L.append("    // decompiled HLSL:")
                    for f in variant_files[(si, pi)]:
                        L.append("    //   %s" % f)
                L.append("  }")
            L.append("}")
        if pf.get("m_FallbackName"):
            L.append('Fallback "%s"' % pf["m_FallbackName"])
        if pf.get("m_CustomEditorName"):
            L.append('CustomEditor "%s"' % pf["m_CustomEditorName"])
        for dname, dsh in pf.get("m_Dependencies", []) or []:
            L.append('Dependency "%s" = "%s"' % (dname, dsh))
        L.append("}")
        return "\n".join(L) + "\n"


def _safe_file(s, n=80):
    s = re.sub(r"[^\w.\-]+", "_", s).strip("._") or "_"
    return s[:n]


def decompile_shader(shader_dict, outdir, platform=4, max_variants=0, write_asm=True, log=print):
    """Write <outdir>/<Shader>.shader + per-variant .hlsl/.asm. Returns stats dict."""
    ex = ShaderExport(shader_dict, platform)
    base = _safe_file(ex.name.replace("/", "_"))
    sdir = os.path.join(outdir, base)
    os.makedirs(sdir, exist_ok=True)
    stats = {"variants": 0, "instructions": 0, "failed": 0, "unknown": 0}
    variant_files = {}
    seen_code = {}
    used_names = set()
    for si, ss in enumerate(ex.pf.get("m_SubShaders", [])):
        for pi, ps in enumerate(ss.get("m_Passes", [])):
            if ps.get("m_Type", 0) != 0:
                continue
            pname = (ps.get("m_State") or {}).get("m_Name") or "pass"
            count = {}
            for stage, sub, sp, names, kws in ex.pass_programs(ps):
                if sp is None or not sp.code:
                    continue
                count[stage] = count.get(stage, 0) + 1
                if max_variants and count[stage] > max_variants:
                    continue
                kw = "_".join(kws) if kws else "base"
                fn = "SubShader%d_Pass%d_%s_%s_%s" % (si, pi, _safe_file(pname, 24), stage, _safe_file(kw, 120))
                if len(fn) > 180:
                    fn = fn[:160] + "_" + hashlib.md5(kw.encode()).hexdigest()[:8]
                tier = sub.get("m_ShaderHardwareTier", -1)
                key = fn.lower()
                if key in used_names:
                    fn += "_tier%d" % tier if tier is not None and tier >= 0 else "_%d" % sp.index
                    if fn.lower() in used_names:
                        fn += "_%d" % sp.index
                used_names.add(fn.lower())
                rel = os.path.join(base, fn + ".hlsl")
                h = hashlib.md5(sp.code + repr(sorted(sub.items(), key=str)).encode()).hexdigest()
                try:
                    if h in seen_code:
                        src, asm = seen_code[h]
                    else:
                        dx = DXBC(sp.code)
                        dec = Decompiler(dx, sub, names)
                        body = dec.run()
                        asm = disassemble(dx)
                        stats["instructions"] += len(dx.instructions)
                        stats["unknown"] += body.count("// not decompiled")
                        hdr = ["// Shader: %s" % ex.name,
                               "// SubShader %d, Pass %d \"%s\" - %s program (%s_%d_%d)" % (
                                   si, pi, pname, STAGE_LONG.get(dx.stage, dx.stage), dx.stage, dx.major, dx.minor),
                               "// Keywords: %s" % (" ".join(kws) if kws else "<none>"),
                               "// Unity stats: %d math, %d texture, %d branch, %d temp registers" % tuple(sp.stats),
                               "// Bit-exact register-level decompilation of the compiled D3D11 bytecode.", ""]
                        src = "\n".join(hdr) + body
                        seen_code[h] = (src, asm)
                    with open(os.path.join(outdir, rel), "w", encoding="utf-8") as f:
                        f.write(src)
                    if write_asm:
                        with open(os.path.join(outdir, rel[:-5] + ".asm"), "w", encoding="utf-8") as f:
                            f.write(asm + "\n")
                    variant_files.setdefault((si, pi), []).append(os.path.basename(rel))
                    stats["variants"] += 1
                except Exception as e:
                    stats["failed"] += 1
                    log("%s %s %s: %s" % (ex.name, stage, kw, e))
    with open(os.path.join(sdir, base + ".shader"), "w", encoding="utf-8") as f:
        f.write(ex.shaderlab(variant_files))
    stats["shaderlab"] = os.path.join(sdir, base + ".shader")
    return stats


# --------------------------------------------------------------------------
# Materials -> Unity .mat YAML
# --------------------------------------------------------------------------

def _guid(s):
    return hashlib.md5(("lis_unity_importer:" + s).encode("utf-8")).hexdigest()


def _yaml_str(s):
    if s == "" or re.search(r"[:#{}\[\],&*!|>'\"%@`]|^\s|\s$|^-", s):
        return "'%s'" % s.replace("'", "''")
    return s


def material_yaml(d, shader_guid=None, tex_guid=None):
    """Unity Material asset text for a Material dict."""
    tex_guid = tex_guid or (lambda pptr: None)
    sp = d.get("m_SavedProperties", {})
    L = ["%YAML 1.1", "%TAG !u! tag:unity3d.com,2011:", "--- !u!21 &2100000", "Material:",
         "  serializedVersion: 6", "  m_ObjectHideFlags: 0", "  m_CorrespondingSourceObject: {fileID: 0}",
         "  m_PrefabInstance: {fileID: 0}", "  m_PrefabAsset: {fileID: 0}",
         "  m_Name: %s" % _yaml_str(d.get("m_Name", "")),
         "  m_Shader: " + ("{fileID: 4800000, guid: %s, type: 3}" % shader_guid if shader_guid else "{fileID: 0}")]
    kw = d.get("m_ShaderKeywords", "")
    if isinstance(kw, list):
        kw = " ".join(kw)
    L += ["  m_ShaderKeywords: %s" % _yaml_str(kw) if kw else "  m_ShaderKeywords: ",
          "  m_LightmapFlags: %d" % d.get("m_LightmapFlags", 4),
          "  m_EnableInstancingVariants: %d" % int(bool(d.get("m_EnableInstancingVariants", 0))),
          "  m_DoubleSidedGI: %d" % int(bool(d.get("m_DoubleSidedGI", 0))),
          "  m_CustomRenderQueue: %d" % d.get("m_CustomRenderQueue", -1)]
    tags = d.get("stringTagMap") or []
    if tags:
        L.append("  stringTagMap:")
        L += ["    %s: %s" % (k, _yaml_str(v)) for k, v in tags]
    else:
        L.append("  stringTagMap: {}")
    dis = d.get("disabledShaderPasses") or []
    L.append("  disabledShaderPasses: %s" % ("[]" if not dis else ""))
    L += ["  - %s" % _yaml_str(x) for x in dis]
    L += ["  m_SavedProperties:", "    serializedVersion: 3", "    m_TexEnvs:"]
    for k, te in sp.get("m_TexEnvs", []):
        g = tex_guid(te.get("m_Texture"))
        tref = "{fileID: 2800000, guid: %s, type: 3}" % g if g else "{fileID: 0}"
        sc, of = te.get("m_Scale", {"x": 1, "y": 1}), te.get("m_Offset", {"x": 0, "y": 0})
        L += ["    - %s:" % k, "        m_Texture: %s" % tref,
              "        m_Scale: {x: %g, y: %g}" % (sc["x"], sc["y"]),
              "        m_Offset: {x: %g, y: %g}" % (of["x"], of["y"])]
    L.append("    m_Floats:")
    L += ["    - %s: %g" % (k, v) for k, v in sp.get("m_Floats", [])]
    L.append("    m_Colors:")
    L += ["    - %s: {r: %g, g: %g, b: %g, a: %g}" % (k, c["r"], c["g"], c["b"], c["a"]) for k, c in sp.get("m_Colors", [])]
    return "\n".join(L) + "\n"


def meta(guid):
    return "fileFormatVersion: 2\nguid: %s\n" % guid


# --------------------------------------------------------------------------
# Whole environment
# --------------------------------------------------------------------------

def decompile_environment(env, outdir, shaders=True, materials=True, textures=True, max_variants=0,
                          write_asm=True, log=print):
    from . import texture_decode as td
    os.makedirs(outdir, exist_ok=True)
    stats = {"shaders": 0, "variants": 0, "instructions": 0, "failed": 0, "materials": 0, "textures": 0,
             "unknown": 0}
    shader_guid, tex_guid_map = {}, {}
    done_shader_names = {}
    sdir = os.path.join(outdir, "Shaders")
    if shaders:
        for o in env.objects():
            if o.type_name != "Shader":
                continue
            try:
                d = o.read(cache=False)
                nm = (d.get("m_ParsedForm") or {}).get("m_Name") or d.get("m_Name") or str(o.path_id)
                if nm in done_shader_names:
                    shader_guid[(o.file.name, o.path_id)] = done_shader_names[nm]
                    continue
                st = decompile_shader(d, sdir, 4, max_variants, write_asm, log)
                g = _guid("shader:" + nm)
                with open(st["shaderlab"] + ".meta", "w") as f:
                    f.write(meta(g))
                shader_guid[(o.file.name, o.path_id)] = g
                done_shader_names[nm] = g
                stats["shaders"] += 1
                del d
                import gc
                gc.collect()
                for k in ("variants", "instructions", "failed", "unknown"):
                    stats[k] += st[k]
            except Exception as e:
                stats["failed"] += 1
                log("shader %s: %s" % (o.path_id, e))
    if textures:
        tdir = os.path.join(outdir, "Textures")
        os.makedirs(tdir, exist_ok=True)
        used = set()
        for o in env.objects():
            if o.type_name != "Texture2D":
                continue
            try:
                d = o.read(cache=False)
                fmt, w, h = d["m_TextureFormat"], d["m_Width"], d["m_Height"]
                if not td.is_supported(fmt) or w <= 0:
                    continue
                size = td.mip0_size(fmt, w, h)
                sd = d.get("m_StreamData") or {}
                raw = o.file.read_resource(sd["path"], sd["offset"], size) if sd.get("path") else d.get("image data", b"")
                img = td.decode(fmt, raw, w, h)
                hdr = fmt in td.HDR_FORMATS
                name = _safe_file(d.get("m_Name") or str(o.path_id))
                fn = name + (".hdr" if hdr else ".png")
                if fn.lower() in used:
                    fn = "%s__%d%s" % (name, abs(o.path_id) % 1000000, ".hdr" if hdr else ".png")
                used.add(fn.lower())
                p = os.path.join(tdir, fn)
                td.write_hdr(p, img) if hdr else td.write_png(p, img, 6)
                g = _guid("tex:%s:%d" % (o.file.name, o.path_id))
                with open(p + ".meta", "w") as f:
                    f.write(meta(g))
                tex_guid_map[(o.file.name, o.path_id)] = g
                stats["textures"] += 1
            except Exception as e:
                log("texture %s: %s" % (o.path_id, e))
    if materials:
        mdir = os.path.join(outdir, "Materials")
        os.makedirs(mdir, exist_ok=True)
        import json
        used = set()
        for o in env.objects():
            if o.type_name != "Material":
                continue
            try:
                d = o.read()
                so = env.resolve(o.file, d.get("m_Shader"))
                sg = shader_guid.get((so.file.name, so.path_id)) if so is not None else None

                def tg(pptr, _o=o):
                    t = env.resolve(_o.file, pptr)
                    return tex_guid_map.get((t.file.name, t.path_id)) if t is not None else None
                name = _safe_file(d.get("m_Name") or str(o.path_id))
                fn = name
                if fn.lower() in used:
                    fn = "%s__%d" % (name, abs(o.path_id) % 1000000)
                used.add(fn.lower())
                with open(os.path.join(mdir, fn + ".mat"), "w", encoding="utf-8") as f:
                    f.write(material_yaml(d, sg, tg))
                with open(os.path.join(mdir, fn + ".mat.meta"), "w") as f:
                    f.write(meta(_guid("mat:%s:%d" % (o.file.name, o.path_id))))
                info = {"name": d.get("m_Name"), "shader": None, "keywords": d.get("m_ShaderKeywords"),
                        "renderQueue": d.get("m_CustomRenderQueue"), "tags": dict(d.get("stringTagMap", [])),
                        "textures": {}, "floats": dict(d["m_SavedProperties"].get("m_Floats", [])),
                        "colors": {k: [c["r"], c["g"], c["b"], c["a"]] for k, c in d["m_SavedProperties"].get("m_Colors", [])}}
                if so is not None:
                    try:
                        info["shader"] = (so.read(cache=False).get("m_ParsedForm") or {}).get("m_Name")
                    except Exception:
                        pass
                for k, te in d["m_SavedProperties"].get("m_TexEnvs", []):
                    t = env.resolve(o.file, te.get("m_Texture"))
                    info["textures"][k] = {"texture": t.file.peek_name(t) if t is not None else None,
                                           "scale": [te["m_Scale"]["x"], te["m_Scale"]["y"]],
                                           "offset": [te["m_Offset"]["x"], te["m_Offset"]["y"]]}
                with open(os.path.join(mdir, fn + ".json"), "w", encoding="utf-8") as f:
                    json.dump(info, f, indent=2)
                stats["materials"] += 1
            except Exception as e:
                log("material %s: %s" % (o.path_id, e))
    return stats


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Decompile Unity shaders and materials")
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--max-variants", type=int, default=0, help="per pass and stage, 0 = all")
    ap.add_argument("--no-textures", action="store_true")
    ap.add_argument("--no-asm", action="store_true")
    a = ap.parse_args(argv)
    env = ub.Environment()
    for f in a.files:
        env.load_path(f)
    out = a.out or os.path.splitext(a.files[0])[0] + "_decompiled"
    st = decompile_environment(env, out, textures=not a.no_textures, max_variants=a.max_variants,
                               write_asm=not a.no_asm)
    print(st, "->", out)


if __name__ == "__main__":
    main()
