"""
Decode Unity Mesh objects (as dicts read from the type tree) into NumPy arrays.
Handles Unity 5.x - 2022 vertex layouts, 16/32-bit index buffers, sub-meshes,
skin weights (vertex channels or legacy m_Skin), multiple UV sets, vertex
colours, blend shapes and streamed (.resS) vertex data.
"""

import numpy as np

# Unity >= 2019 VertexFormat
_FMT_2019 = {
    0: (np.float32, False), 1: (np.float16, False), 2: (np.uint8, "unorm"), 3: (np.int8, "snorm"),
    4: (np.uint16, "unorm"), 5: (np.int16, "snorm"), 6: (np.uint8, False), 7: (np.int8, False),
    8: (np.uint16, False), 9: (np.int16, False), 10: (np.uint32, False), 11: (np.int32, False),
}
# Unity 2017/2018 VertexChannelFormat
_FMT_2017 = {0: (np.float32, False), 1: (np.float16, False), 2: (np.uint8, "unorm"),
             3: (np.uint8, False), 4: (np.uint32, False)}
# Unity 5.x / 2017 (pre 2018) used VertexChannelFormat as well, with fewer channels.


def parse_version(s):
    try:
        parts = s.replace("f", ".").replace("p", ".").replace("b", ".").replace("a", ".").split(".")
        return tuple(int(p) for p in parts[:3])
    except Exception:
        return (2019, 4, 0)


class DecodedMesh:
    def __init__(self):
        self.name = ""
        self.positions = None    # (n,3) float32 (Unity space)
        self.normals = None
        self.tangents = None
        self.colors = None       # (n,4) float32
        self.uvs = []            # list of (n,2) float32 (index = UV set)
        self.bone_indices = None  # (n,k) int
        self.bone_weights = None  # (n,k) float32
        self.submeshes = []      # list of (indices (m,3) int64) per sub mesh
        self.bindposes = []      # list of 4x4 np arrays
        self.bone_name_hashes = []
        self.root_bone_hash = 0
        self.blendshapes = []    # list of (name, [(weight, delta_pos (n,3), delta_nrm (n,3) or None)])
        self.vertex_count = 0


def _channel_layout(vd, version):
    """Return dict channel_index -> (stream, offset, dtype, norm, dim) and stream offsets/strides."""
    channels = vd.get("m_Channels") or []
    if version >= (2019,):
        fmtmap = _FMT_2019
    else:
        fmtmap = _FMT_2017
    out = {}
    for i, ch in enumerate(channels):
        dim = ch["dimension"] & 0xF
        if dim == 0:
            continue
        dt, norm = fmtmap.get(ch["format"], (np.float32, False))
        out[i] = (ch["stream"], ch["offset"], dt, norm, dim)
    vc = vd["m_VertexCount"]
    nstreams = max([c[0] for c in out.values()] + [-1]) + 1
    streams = []
    off = 0
    for s in range(nstreams):
        stride = 0
        for (st, co, dt, norm, dim) in out.values():
            if st == s:
                stride = max(stride, co + np.dtype(dt).itemsize * dim)
        # Unity aligns per-channel sizes to 4 bytes inside a stream
        stride = (stride + 3) & ~3
        streams.append((off, stride))
        off += vc * stride
        off = (off + 15) & ~15
    return out, streams


def _read_channel(buf, vc, stream, layout):
    st, co, dt, norm, dim = layout
    off, stride = stream
    isz = np.dtype(dt).itemsize
    raw = np.frombuffer(buf, np.uint8, count=vc * stride, offset=off).reshape(vc, stride)
    raw = np.ascontiguousarray(raw[:, co:co + isz * dim])
    v = raw.view(dt).reshape(vc, dim)
    if norm == "unorm":
        return v.astype(np.float32) / np.float32(np.iinfo(dt).max)
    if norm == "snorm":
        return np.maximum(v.astype(np.float32) / np.float32(np.iinfo(dt).max), -1.0)
    if dt in (np.float16,):
        return v.astype(np.float32)
    return v


def _v3(d):
    return (d["x"], d["y"], d["z"])


def decode_mesh(m, unity_version, resource_reader=None):
    """m: Mesh dict. resource_reader(path, offset, size) -> bytes for streamed data."""
    ver = parse_version(unity_version)
    out = DecodedMesh()
    out.name = m.get("m_Name", "Mesh")
    vd = m["m_VertexData"]
    vc = vd["m_VertexCount"]
    out.vertex_count = vc
    buf = vd.get("m_DataSize") or b""
    sd = m.get("m_StreamData")
    if (not buf) and sd and sd.get("path") and sd.get("size") and resource_reader:
        buf = resource_reader(sd["path"], sd["offset"], sd["size"])
    if isinstance(buf, list):
        buf = bytes(buf)
    if vc and buf:
        layout, streams = _channel_layout(vd, ver)
        if ver >= (2018,):
            names = {0: "pos", 1: "nrm", 2: "tan", 3: "col", 4: "uv0", 5: "uv1", 6: "uv2", 7: "uv3",
                     8: "uv4", 9: "uv5", 10: "uv6", 11: "uv7", 12: "bw", 13: "bi"}
        else:
            names = {0: "pos", 1: "nrm", 2: "col", 3: "uv0", 4: "uv1", 5: "uv2", 6: "uv3", 7: "tan"}
        data = {}
        for ci, lay in layout.items():
            nm = names.get(ci)
            if nm is None:
                continue
            try:
                data[nm] = _read_channel(buf, vc, streams[lay[0]], lay)
            except Exception:
                pass
        if "pos" in data:
            out.positions = data["pos"][:, :3].astype(np.float32)
        if "nrm" in data:
            out.normals = data["nrm"][:, :3].astype(np.float32)
        if "tan" in data:
            out.tangents = data["tan"].astype(np.float32)
        if "col" in data:
            c = data["col"].astype(np.float32)
            if c.shape[1] == 1 and layout and data["col"].dtype != np.float32:
                c = np.frombuffer(np.ascontiguousarray(data["col"]).tobytes(), np.uint8).reshape(-1, 4) / 255.0
            out.colors = c
        for i in range(8):
            uv = data.get("uv%d" % i)
            if uv is not None:
                out.uvs.append((i, uv[:, :2].astype(np.float32)))
        if "bw" in data or "bi" in data:
            bi = data.get("bi")
            bw = data.get("bw")
            if bi is not None:
                bi = bi.astype(np.int64)
                if bw is None:
                    bw = np.zeros(bi.shape, np.float32)
                    bw[:, 0] = 1.0
                else:
                    bw = bw.astype(np.float32)
                    k = min(bi.shape[1], bw.shape[1])
                    if bw.shape[1] < bi.shape[1]:
                        # implicit last weight (e.g. 2-weight skinning stores weights only for
                        # the stored indices; Unity normalises them).
                        pad = np.zeros((vc, bi.shape[1]), np.float32)
                        pad[:, :bw.shape[1]] = bw
                        bw = pad
                    bw = bw[:, :bi.shape[1]]
                s = bw.sum(1, keepdims=True)
                bw = np.where(s > 0, bw / np.maximum(s, 1e-8), bw)
                out.bone_indices = bi
                out.bone_weights = bw
    elif vc and m.get("m_CompressedMesh", {}).get("m_Vertices", {}).get("m_NumItems"):
        _decode_compressed(m["m_CompressedMesh"], out)

    # legacy skin list
    skin = m.get("m_Skin")
    if out.bone_indices is None and skin:
        bi = np.array([[s["boneIndex[%d]" % j] for j in range(4)] for s in skin], np.int64)
        bw = np.array([[s["weight[%d]" % j] for j in range(4)] for s in skin], np.float32)
        out.bone_indices, out.bone_weights = bi, bw

    # indices
    ib = m.get("m_IndexBuffer") or b""
    if isinstance(ib, list):
        ib = bytes(ib)
    use32 = m.get("m_IndexFormat", 0) == 1
    idx = np.frombuffer(ib, np.uint32 if use32 else np.uint16).astype(np.int64)
    isz = 4 if use32 else 2
    for sm in m.get("m_SubMeshes", []):
        first = sm["firstByte"] // isz
        cnt = sm["indexCount"]
        base = sm.get("baseVertex", 0)
        topo = sm.get("topology", 0)
        ii = idx[first:first + cnt] + base
        if topo == 0:
            tris = ii[:len(ii) // 3 * 3].reshape(-1, 3)
        elif topo == 2:  # quads -> 2 triangles each
            q = ii[:len(ii) // 4 * 4].reshape(-1, 4)
            tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        elif topo == 1:  # triangle strip (very old meshes)
            tl = []
            for k in range(len(ii) - 2):
                a, b, c = ii[k], ii[k + 1], ii[k + 2]
                if a == b or b == c or a == c:
                    continue
                tl.append((a, b, c) if k % 2 == 0 else (b, a, c))
            tris = np.array(tl, np.int64).reshape(-1, 3)
        else:
            tris = np.zeros((0, 3), np.int64)
        out.submeshes.append(tris)

    for bp in m.get("m_BindPose", []):
        out.bindposes.append(np.array([[bp["e%d%d" % (r, c)] for c in range(4)] for r in range(4)], np.float64))
    out.bone_name_hashes = list(m.get("m_BoneNameHashes", []))
    out.root_bone_hash = m.get("m_RootBoneNameHash", 0)

    # blend shapes
    shapes = m.get("m_Shapes") or {}
    verts = shapes.get("vertices") or []
    if verts and out.positions is not None:
        vidx = np.array([v["index"] for v in verts], np.int64)
        vpos = np.array([_v3(v["vertex"]) for v in verts], np.float32)
        vnrm = np.array([_v3(v["normal"]) for v in verts], np.float32)
        frames = shapes.get("shapes", [])
        weights = shapes.get("fullWeights", [])
        for ch in shapes.get("channels", []):
            fr = []
            for f in range(ch["frameCount"]):
                fi = ch["frameIndex"] + f
                if fi >= len(frames):
                    continue
                s = frames[fi]
                a, n = s["firstVertex"], s["vertexCount"]
                dp = np.zeros((vc, 3), np.float32)
                dn = np.zeros((vc, 3), np.float32) if s.get("hasNormals") else None
                dp[vidx[a:a + n]] = vpos[a:a + n]
                if dn is not None:
                    dn[vidx[a:a + n]] = vnrm[a:a + n]
                w = weights[fi] if fi < len(weights) else 100.0
                fr.append((w, dp, dn))
            out.blendshapes.append((ch["name"], fr))
    return out


# --------------------------------------------------------------------------
# Compressed meshes (m_MeshCompression != 0)
# --------------------------------------------------------------------------

def _unpack_bits(pbv, as_float=False):
    n = pbv["m_NumItems"]
    if n == 0:
        return np.zeros(0, np.float32 if as_float else np.int64)
    bs = pbv["m_BitSize"]
    data = np.frombuffer(bytes(pbv["m_Data"]), np.uint8)
    bits = np.unpackbits(data, bitorder="little")
    need = n * bs
    if len(bits) < need:
        bits = np.concatenate([bits, np.zeros(need - len(bits), np.uint8)])
    v = (bits[:need].reshape(n, bs).astype(np.int64) << np.arange(bs, dtype=np.int64)).sum(1)
    if as_float:
        rng = pbv["m_Range"]
        start = pbv["m_Start"]
        mx = (1 << bs) - 1 if bs else 1
        return (v / float(mx) * rng + start).astype(np.float32)
    return v


def _decode_compressed(cm, out):
    v = _unpack_bits(cm["m_Vertices"], True).reshape(-1, 3)
    out.positions = v
    uv = _unpack_bits(cm["m_UV"], True)
    vc = len(v)
    if len(uv) >= vc * 2:
        out.uvs.append((0, uv[:vc * 2].reshape(-1, 2)))
    nrm = _unpack_bits(cm["m_Normals"], True)
    signs = _unpack_bits(cm["m_NormalSigns"])
    if len(nrm) == vc * 2:
        nx, ny = nrm[0::2], nrm[1::2]
        nz = np.sqrt(np.maximum(0, 1 - nx * nx - ny * ny))
        nz = np.where(signs[:vc] == 0, -nz, nz)
        out.normals = np.stack([nx, ny, nz], 1).astype(np.float32)
