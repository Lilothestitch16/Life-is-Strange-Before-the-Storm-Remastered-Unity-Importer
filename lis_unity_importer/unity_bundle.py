"""
Pure-Python reader for Unity asset bundles (UnityFS), raw SerializedFiles and
their embedded type trees.  No third-party dependencies are required; if the
optional ``lz4`` package happens to be installed it is used for speed.

Written for Life is Strange: Before the Storm Remastered (Unity 2019.4) but
it follows the generic Unity formats, so other 2017-2022 era bundles work too.
"""

import io
import os
import struct
import lzma

try:  # optional accelerator
    import lz4.block as _lz4block  # type: ignore
except Exception:  # pragma: no cover
    _lz4block = None


# --------------------------------------------------------------------------
# Decompression
# --------------------------------------------------------------------------

def lz4_decompress(src, usize):
    if _lz4block is not None:
        return _lz4block.decompress(bytes(src), uncompressed_size=usize)
    src = memoryview(src)
    n = len(src)
    out = bytearray()
    i = 0
    while i < n:
        token = src[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        if lit:
            out += src[i:i + lit]
            i += lit
        if i >= n:
            break
        off = src[i] | (src[i + 1] << 8)
        i += 2
        ml = token & 15
        if ml == 15:
            while True:
                b = src[i]
                i += 1
                ml += b
                if b != 255:
                    break
        ml += 4
        start = len(out) - off
        if off >= ml:
            out += out[start:start + ml]
        else:
            pat = bytes(out[start:])
            out += (pat * (ml // off + 1))[:ml]
    return bytes(out)


def lzma_decompress(src, usize):
    # Unity stores 5 bytes of props followed by the raw stream.
    props = bytes(src[:5])
    header = props + struct.pack("<q", usize)
    return lzma.decompress(header + bytes(src[5:]), format=lzma.FORMAT_ALONE)[:usize]


def decompress(data, usize, ctype):
    if ctype == 0:
        return bytes(data)
    if ctype == 1:
        return lzma_decompress(data, usize)
    if ctype in (2, 3):
        return lz4_decompress(data, usize)
    raise ValueError("Unsupported compression type %d (LZHAM / custom encryption?)" % ctype)


# --------------------------------------------------------------------------
# Binary reader
# --------------------------------------------------------------------------

class Reader:
    __slots__ = ("data", "pos", "endian", "base")

    def __init__(self, data, pos=0, endian="<"):
        self.data = data
        self.pos = pos
        self.endian = endian

    def _u(self, fmt, size):
        v = struct.unpack_from(self.endian + fmt, self.data, self.pos)[0]
        self.pos += size
        return v

    def u8(self):
        v = self.data[self.pos]
        self.pos += 1
        return v

    def i8(self): return self._u("b", 1)
    def bool(self): return self.u8() != 0
    def u16(self): return self._u("H", 2)
    def i16(self): return self._u("h", 2)
    def u32(self): return self._u("I", 4)
    def i32(self): return self._u("i", 4)
    def u64(self): return self._u("Q", 8)
    def i64(self): return self._u("q", 8)
    def f32(self): return self._u("f", 4)
    def f64(self): return self._u("d", 8)

    def bytes(self, n):
        v = self.data[self.pos:self.pos + n]
        self.pos += n
        return bytes(v)

    def cstr(self):
        end = self.data.index(b"\0", self.pos)
        s = bytes(self.data[self.pos:end]).decode("utf-8", "replace")
        self.pos = end + 1
        return s

    def align(self, n=4):
        self.pos = (self.pos + n - 1) & ~(n - 1)


# --------------------------------------------------------------------------
# UnityFS bundle
# --------------------------------------------------------------------------

class BundleFile:
    """Represents a UnityFS (or legacy UnityWeb/UnityRaw) bundle."""

    def __init__(self, data, name=""):
        self.name = name
        self.files = {}  # node path -> bytes
        r = Reader(data, 0, ">")
        sig = r.cstr()
        self.signature = sig
        if sig == "UnityFS":
            self._read_unityfs(r)
        elif sig in ("UnityWeb", "UnityRaw"):
            self._read_legacy(r, sig)
        else:
            raise ValueError("Not a Unity bundle (signature %r)" % sig)

    def _read_unityfs(self, r):
        self.version = r.u32()
        self.unity_version = r.cstr()
        self.unity_revision = r.cstr()
        _size = r.i64()
        csize = r.u32()
        usize = r.u32()
        flags = r.u32()
        data = r.data
        if self.version >= 7:
            r.align(16)
        if flags & 0x80:  # block info at end of file
            info_start = len(data) - csize
            info = data[info_start:info_start + csize]
            after_header = r.pos
        else:
            info = data[r.pos:r.pos + csize]
            r.pos += csize
            after_header = r.pos
        info = decompress(info, usize, flags & 0x3F)
        ir = Reader(info, 0, ">")
        ir.pos += 16  # uncompressed data hash
        blocks = []
        for _ in range(ir.i32()):
            bu = ir.u32()
            bc = ir.u32()
            bf = ir.u16()
            blocks.append((bu, bc, bf))
        nodes = []
        for _ in range(ir.i32()):
            off = ir.i64()
            sz = ir.i64()
            nf = ir.u32()
            path = ir.cstr()
            nodes.append((off, sz, nf, path))
        pos = after_header
        if flags & 0x200:  # BlockInfoNeedPaddingAtStart
            pos = (pos + 15) & ~15
        self._blocks = blocks
        self._raw = data
        self._data_start = pos
        self._block_cache = {}
        # pre compute block offsets
        self._block_uoff = []
        self._block_coff = []
        uo = 0
        co = pos
        for bu, bc, bf in blocks:
            self._block_uoff.append(uo)
            self._block_coff.append(co)
            uo += bu
            co += bc
        self._total = uo
        for off, sz, nf, path in nodes:
            self.files[path] = _LazyNode(self, off, sz)

    def _read_legacy(self, r, sig):
        # UnityWeb / UnityRaw (Unity < 5.3). Rare, but supported for completeness.
        self.version = r.u32()
        self.unity_version = r.cstr()
        self.unity_revision = r.cstr()
        if self.version >= 4:
            r.pos += 16
            r.u32()
        r.u32()  # min streamed bytes
        header_size = r.u32()
        levels = r.u32()
        r.pos += 8 * (levels - 1)
        r.u32()
        r.u32()
        if self.version >= 2:
            r.u32()
        if self.version >= 3:
            r.u32()
        payload = r.data[header_size:]
        if sig == "UnityWeb":
            payload = lzma.decompress(payload, format=lzma.FORMAT_ALONE)
        pr = Reader(payload, 0, ">")
        for _ in range(pr.i32()):
            name = pr.cstr()
            off = pr.u32()
            sz = pr.u32()
            self.files[name] = bytes(payload[off:off + sz])

    def _get_block(self, i):
        b = self._block_cache.pop(i, None)
        if b is None:
            bu, bc, bf = self._blocks[i]
            co = self._block_coff[i]
            b = decompress(self._raw[co:co + bc], bu, bf & 0x3F)
            if len(self._block_cache) >= 256:  # bounded LRU: big scenes would otherwise fill RAM
                self._block_cache.pop(next(iter(self._block_cache)))
        self._block_cache[i] = b
        return b

    def read_range(self, off, size):
        out = bytearray()
        # find first block
        import bisect
        i = bisect.bisect_right(self._block_uoff, off) - 1
        end = off + size
        while off < end and i < len(self._blocks):
            blk = self._get_block(i)
            bstart = self._block_uoff[i]
            s = off - bstart
            e = min(len(blk), end - bstart)
            out += blk[s:e]
            off = bstart + e
            i += 1
        return bytes(out)


class _LazyNode:
    """A bundle directory entry; decompressed on first access."""

    def __init__(self, bundle, off, size):
        self.bundle = bundle
        self.off = off
        self.size = size
        self._data = None

    def get(self):
        if self._data is None:
            self._data = self.bundle.read_range(self.off, self.size)
        return self._data

    def read(self, offset, size):
        if self._data is not None:
            return self._data[offset:offset + size]
        return self.bundle.read_range(self.off + offset, size)


# --------------------------------------------------------------------------
# Type trees
# --------------------------------------------------------------------------

COMMON_STRINGS_RAW = 'AABB\x00AnimationClip\x00AnimationCurve\x00AnimationState\x00Array\x00Base\x00BitField\x00bitset\x00bool\x00char\x00ColorRGBA\x00Component\x00data\x00deque\x00double\x00dynamic_array\x00FastPropertyName\x00first\x00float\x00Font\x00GameObject\x00Generic Mono\x00GradientNEW\x00GUID\x00GUIStyle\x00int\x00list\x00long long\x00map\x00Matrix4x4f\x00MdFour\x00MonoBehaviour\x00MonoScript\x00m_ByteSize\x00m_Curve\x00m_EditorClassIdentifier\x00m_EditorHideFlags\x00m_Enabled\x00m_ExtensionPtr\x00m_GameObject\x00m_Index\x00m_IsArray\x00m_IsStatic\x00m_MetaFlag\x00m_Name\x00m_ObjectHideFlags\x00m_PrefabInternal\x00m_PrefabParentObject\x00m_Script\x00m_StaticEditorFlags\x00m_Type\x00m_Version\x00Object\x00pair\x00PPtr<Component>\x00PPtr<GameObject>\x00PPtr<Material>\x00PPtr<MonoBehaviour>\x00PPtr<MonoScript>\x00PPtr<Object>\x00PPtr<Prefab>\x00PPtr<Sprite>\x00PPtr<TextAsset>\x00PPtr<Texture>\x00PPtr<Texture2D>\x00PPtr<Transform>\x00Prefab\x00Quaternionf\x00Rectf\x00RectInt\x00RectOffset\x00second\x00set\x00short\x00size\x00SInt16\x00SInt32\x00SInt64\x00SInt8\x00staticvector\x00string\x00TextAsset\x00TextMesh\x00Texture\x00Texture2D\x00Transform\x00TypelessData\x00UInt16\x00UInt32\x00UInt64\x00UInt8\x00unsigned int\x00unsigned long long\x00unsigned short\x00vector\x00Vector2f\x00Vector3f\x00Vector4f\x00m_ScriptingClassIdentifier\x00Gradient\x00Type*\x00int2_storage\x00int3_storage\x00BoundsInt\x00m_CorrespondingSourceObject\x00m_PrefabInstance\x00m_PrefabAsset\x00FileSize\x00Hash128\x00RenderingLayerMask\x00fixed_array\x00EntityId\x00LoadableObjectId\x00LoadableSceneId\x00'
_COMMON = {}
_o = 0
for _s in COMMON_STRINGS_RAW.split("\0")[:-1]:
    _COMMON[_o] = _s
    _o += len(_s) + 1


class TypeTreeNode:
    __slots__ = ("type", "name", "byte_size", "level", "meta_flag", "children", "type_flags", "index")

    def __init__(self):
        self.children = []


def _parse_typetree_blob(r, version):
    count = r.i32()
    strsize = r.i32()
    raw = []
    for _ in range(count):
        n = TypeTreeNode()
        r.u16()  # version
        n.level = r.u8()
        n.type_flags = r.u8()
        to = r.u32()
        no = r.u32()
        n.byte_size = r.i32()
        n.index = r.i32()
        n.meta_flag = r.i32()
        if version >= 19:
            r.u64()
        raw.append((n, to, no))
    strbuf = r.bytes(strsize)

    def gs(off):
        if off & 0x80000000:
            return _COMMON.get(off & 0x7FFFFFFF, str(off))
        end = strbuf.index(b"\0", off)
        return strbuf[off:end].decode("utf-8", "replace")

    for n, to, no in raw:
        n.type = gs(to)
        n.name = gs(no)
    nodes = [x[0] for x in raw]
    # build hierarchy
    stack = []
    for n in nodes:
        while stack and stack[-1].level >= n.level:
            stack.pop()
        if stack:
            stack[-1].children.append(n)
        stack.append(n)
    return nodes[0] if nodes else None


def _parse_typetree_legacy(r, level=0):
    # SerializedFile versions < 10 / == 11 recursive format
    n = TypeTreeNode()
    n.type = r.cstr()
    n.name = r.cstr()
    n.byte_size = r.i32()
    r.i32()  # variable count / index (version==2)
    n.index = r.i32()
    n.type_flags = r.i32()
    r.i32()  # version
    n.meta_flag = r.i32()
    n.level = level
    for _ in range(r.i32()):
        n.children.append(_parse_typetree_legacy(r, level + 1))
    return n


# --------------------------------------------------------------------------
# Built-in type trees for files whose own type trees were stripped (player data:
# level0, sharedassets0.assets, resources.assets, globalgamemanagers ...)
# --------------------------------------------------------------------------

_BUILTIN = {}


def _builtin_db():
    if not _BUILTIN:
        import gzip
        import json
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "typetrees_2019_4.json.gz")
        try:
            with gzip.open(path, "rt") as f:
                data = json.load(f)
            _BUILTIN["unity"] = data.get("unity", "")
            _BUILTIN["classes"] = {int(k): v for k, v in data["classes"].items()}
            _BUILTIN["trees"] = {}
        except Exception:
            _BUILTIN["classes"] = {}
            _BUILTIN["trees"] = {}
    return _BUILTIN


def builtin_tree(class_id, unity_version):
    """Type tree for class_id from the bundled 2019.4 database (None if unknown/incompatible)."""
    if not unity_version.startswith("2019.4"):
        return None
    db = _builtin_db()
    t = db["trees"].get(class_id)
    if t is None:
        flat = db["classes"].get(class_id)
        if flat is None:
            return None
        stack = []
        t = None
        for level, typ, name, size, meta, tflags in flat:
            n = TypeTreeNode()
            n.level, n.type, n.name, n.byte_size, n.meta_flag, n.type_flags = level, typ, name, size, meta, tflags
            n.index = 0
            while stack and stack[-1].level >= level:
                stack.pop()
            if stack:
                stack[-1].children.append(n)
            else:
                t = n
            stack.append(n)
        db["trees"][class_id] = t
    return t


_PRIM = {
    "SInt8": ("b", 1), "UInt8": ("B", 1), "char": ("B", 1), "bool": ("?", 1),
    "SInt16": ("h", 2), "short": ("h", 2), "UInt16": ("H", 2), "unsigned short": ("H", 2),
    "SInt32": ("i", 4), "int": ("i", 4), "UInt32": ("I", 4), "unsigned int": ("I", 4),
    "Type*": ("I", 4), "float": ("f", 4),
    "SInt64": ("q", 8), "long long": ("q", 8), "UInt64": ("Q", 8), "unsigned long long": ("Q", 8),
    "FileSize": ("Q", 8), "double": ("d", 8),
}


def read_typetree(node, r):
    """Read a value described by ``node`` from reader ``r`` and return Python data."""
    t = node.type
    prim = _PRIM.get(t)
    if prim is not None:
        v = struct.unpack_from(r.endian + prim[0], r.data, r.pos)[0]
        r.pos += prim[1]
        if node.meta_flag & 0x4000:
            r.align(4)
        return v
    ch = node.children
    if t == "string":
        size = r.i32()
        v = bytes(r.data[r.pos:r.pos + size])
        r.pos += size
        try:
            v = v.decode("utf-8")
        except UnicodeDecodeError:
            pass
        if node.meta_flag & 0x4000 or (ch and ch[0].meta_flag & 0x4000):
            r.align(4)
        return v
    if t == "TypelessData":
        size = r.i32()
        v = bytes(r.data[r.pos:r.pos + size])
        r.pos += size
        if node.meta_flag & 0x4000:
            r.align(4)
        return v
    if ch and ch[0].type == "Array":
        arr = ch[0]
        v = _read_array(arr, r)
        if node.meta_flag & 0x4000 or arr.meta_flag & 0x4000:
            r.align(4)
        return v
    if t == "Array":
        v = _read_array(node, r)
        if node.meta_flag & 0x4000:
            r.align(4)
        return v
    if t == "pair":
        a = read_typetree(ch[0], r)
        b = read_typetree(ch[1], r)
        if node.meta_flag & 0x4000:
            r.align(4)
        return (a, b)
    d = {}
    for c in ch:
        d[c.name] = read_typetree(c, r)
    if node.meta_flag & 0x4000:
        r.align(4)
    return d


def _read_array(arr, r):
    size = r.i32()
    elem = arr.children[1]
    prim = _PRIM.get(elem.type)
    if prim is not None and not elem.meta_flag & 0x4000:
        if prim[0] in ("B", "b") and elem.type != "bool":
            v = bytes(r.data[r.pos:r.pos + size])
            r.pos += size
            return v
        nbytes = size * prim[1]
        v = list(struct.unpack_from("%s%d%s" % (r.endian, size, prim[0]), r.data, r.pos))
        r.pos += nbytes
        return v
    return [read_typetree(elem, r) for _ in range(size)]


# --------------------------------------------------------------------------
# SerializedFile
# --------------------------------------------------------------------------

class ObjectInfo:
    __slots__ = ("path_id", "byte_start", "byte_size", "type_id", "class_id", "file", "_cache")

    def __init__(self):
        self._cache = None

    def read(self, cache=True):
        if self._cache is not None:
            return self._cache
        d = self.file.read_object(self)
        if cache:
            self._cache = d
        return d

    @property
    def type_name(self):
        return CLASS_NAMES.get(self.class_id, str(self.class_id))


CLASS_NAMES = {
    1: "GameObject", 4: "Transform", 21: "Material", 23: "MeshRenderer", 28: "Texture2D",
    33: "MeshFilter", 43: "Mesh", 48: "Shader", 49: "TextAsset", 74: "AnimationClip",
    90: "Avatar", 91: "AnimatorController", 95: "Animator", 111: "Animation",
    114: "MonoBehaviour", 115: "MonoScript", 136: "CapsuleCollider", 137: "SkinnedMeshRenderer",
    142: "AssetBundle", 213: "Sprite", 224: "RectTransform", 65: "BoxCollider",
    135: "SphereCollider", 64: "MeshCollider", 108: "Light", 20: "Camera",
    89: "Cubemap", 117: "Texture3D", 187: "Texture2DArray", 1006: "TextureImporter",
    205: "LODGroup", 198: "ParticleSystem", 199: "ParticleSystemRenderer", 157: "LightmapSettings",
    104: "RenderSettings", 150: "PreloadData", 258: "LightProbes", 193: "Tree", 81: "AudioListener",
    82: "AudioSource", 83: "AudioClip", 54: "Rigidbody", 120: "LineRenderer", 96: "TrailRenderer",
    212: "SpriteRenderer", 218: "Terrain", 156: "TerrainData", 1001: "PrefabInstance", 124: "Behaviour",
    5: "TimeManager", 11: "AudioManager", 13: "InputManager", 19: "Physics2DSettings",
    30: "GraphicsSettings", 47: "QualitySettings", 50: "Rigidbody2D", 55: "PhysicsManager",
    61: "BoxCollider2D", 72: "ComputeShader", 78: "TagManager", 94: "ScriptMapper",
    116: "MonoManager", 126: "NavMeshProjectSettings", 128: "Font", 129: "PlayerSettings",
    141: "BuildSettings", 147: "ResourceManager", 196: "NavMeshSettings",
    300: "RuntimeInitializeOnLoadManager", 937362698: "VFXManager", 1403656975: "StreamingManager",
}


class SerializedFile:
    def __init__(self, data, name="", env=None, container=None):
        self.name = name
        self.env = env
        self.container = container  # bundle that holds this file (for .resS)
        self.uses_builtin_trees = False
        self.data = data
        r = Reader(data, 0, ">")
        meta_size = r.u32()
        file_size = r.u32()
        version = r.u32()
        data_offset = r.u32()
        endian = 0
        if version >= 9:
            endian = r.u8()
            r.pos += 3
        else:
            r.pos = file_size - meta_size
            endian = r.u8()
        if version >= 22:
            meta_size = r.u32()
            file_size = r.i64()
            data_offset = r.i64()
            r.i64()
        self.version = version
        self.data_offset = data_offset
        r.endian = ">" if endian else "<"
        self.unity_version = r.cstr() if version >= 7 else ""
        self.platform = r.i32() if version >= 8 else 0
        self.has_typetree = r.bool() if version >= 13 else True
        self.types = []
        for _ in range(r.i32()):
            self.types.append(self._read_type(r, False))
        big_id = 7 <= version < 14 and r.i32() != 0
        self.objects = {}
        self.object_list = []
        for _ in range(r.i32()):
            o = ObjectInfo()
            o.file = self
            if big_id:
                o.path_id = r.i64()
            elif version < 14:
                o.path_id = r.i32()
            else:
                r.align(4)
                o.path_id = r.i64()
            o.byte_start = r.i64() if version >= 22 else r.u32()
            o.byte_start += data_offset
            o.byte_size = r.u32()
            o.type_id = r.i32()
            if version < 16:
                o.class_id = r.u16()
                typ = next((t for t in self.types if t["class_id"] == o.type_id), None)
            else:
                typ = self.types[o.type_id] if 0 <= o.type_id < len(self.types) else None
                o.class_id = typ["class_id"] if typ else -1
            if version < 11:
                r.u16()
            if 11 <= version < 17:
                r.i16()
            if version in (15, 16):
                r.u8()
            self.objects[o.path_id] = o
            self.object_list.append(o)
        if version >= 11:
            for _ in range(r.i32()):
                r.i32()
                if version < 14:
                    r.i32()
                else:
                    r.align(4)
                    r.i64()
        self.externals = []
        for _ in range(r.i32()):
            if version >= 6:
                r.cstr()
            if version >= 5:
                r.pos += 16
                r.i32()
            self.externals.append(r.cstr())
        self._type_by_id = self.types

    def _read_type(self, r, is_ref):
        v = self.version
        t = {"class_id": r.i32(), "tree": None}
        if v >= 16:
            r.u8()
        if v >= 17:
            r.i16()
        if v >= 13:
            if (is_ref and True) or (v < 16 and t["class_id"] < 0) or (v >= 16 and t["class_id"] == 114):
                r.pos += 16
            r.pos += 16
        if self.has_typetree:
            if v >= 12 or v == 10:
                t["tree"] = _parse_typetree_blob(r, v)
                if v >= 21:
                    if is_ref:
                        r.cstr(); r.cstr(); r.cstr()
                    else:
                        n = r.i32()
                        r.pos += 4 * n
            else:
                t["tree"] = _parse_typetree_legacy(r)
        return t

    def type_tree_for(self, obj):
        if self.version >= 16:
            t = self.types[obj.type_id] if 0 <= obj.type_id < len(self.types) else None
        else:
            t = next((t for t in self.types if t["class_id"] == obj.type_id), None)
        tree = t["tree"] if t else None
        if tree is None:
            tree = builtin_tree(obj.class_id, self.unity_version)
            if tree is not None:
                self.uses_builtin_trees = True
        return tree

    def read_object(self, obj):
        tree = self.type_tree_for(obj)
        if tree is None:
            raise RuntimeError(
                "%s: no type tree for class %s (%s) - file built with Unity %s" % (
                    self.name, obj.class_id, obj.type_name, self.unity_version))
        r = Reader(self.data, obj.byte_start, self._endian())
        if obj.class_id == 114 and not (self.types and self._has_tree(obj)):
            # MonoBehaviour without its script layout: only the base fields can be read.
            d = {}
            for c in tree.children:
                d[c.name] = read_typetree(c, r)
            d["_script_fields_unavailable"] = True
            return d
        return read_typetree(tree, r)

    def _has_tree(self, obj):
        t = self.types[obj.type_id] if self.version >= 16 and 0 <= obj.type_id < len(self.types) else None
        return bool(t and t.get("tree") is not None)

    def _endian(self):
        # objects use the file's declared endianness (almost always little)
        if self.version >= 9:
            return ">" if self.data[16] else "<"
        return "<"

    def peek_name(self, obj):
        """Fast path for objects whose first field is m_Name."""
        try:
            tree = self.type_tree_for(obj)
            if tree and tree.children and tree.children[0].name == "m_Name":
                r = Reader(self.data, obj.byte_start, self._endian())
                return read_typetree(tree.children[0], r)
            if tree and obj.byte_size < 65536 and any(c.name == "m_Name" for c in tree.children):
                return obj.read().get("m_Name")
        except Exception:
            pass
        return None

    # --- external resources (.resS / .resource) ---
    def read_resource(self, path, offset, size):
        name = path.split("/")[-1]
        if self.container is not None:
            for k, node in self.container.files.items():
                if k == name or k.split("/")[-1] == name:
                    return node.read(offset, size)
        if self.env is not None:
            return self.env.read_external_resource(name, offset, size)
        raise FileNotFoundError(path)


def is_serialized_file(data):
    if len(data) < 20:
        return False
    try:
        r = Reader(data, 0, ">")
        meta_size = r.u32()
        file_size = r.u32()
        version = r.u32()
        data_offset = r.u32()
        if version >= 22:
            r.pos = 20
            meta_size = r.u32()
            file_size = r.i64()
            data_offset = r.i64()
        return 5 <= version <= 50 and data_offset <= file_size and file_size <= len(data) + 16 and data_offset > 0
    except Exception:
        return False


# --------------------------------------------------------------------------
# Environment: a set of loaded files with PPtr resolution
# --------------------------------------------------------------------------

class Environment:
    def __init__(self):
        self.files = []          # SerializedFile list
        self.by_name = {}        # lower-case CAB/file name -> SerializedFile
        self.resources = {}      # resource file name -> callable(offset,size)
        self.search_dirs = []
        self.log = []

    def load_path(self, path):
        if os.path.basename(path).lower() in self.by_name:
            return
        with open(path, "rb") as f:
            data = f.read()
        d = os.path.dirname(os.path.abspath(path))
        if d not in self.search_dirs:
            self.search_dirs.append(d)
        self.load_bytes(data, os.path.basename(path))

    def load_bytes(self, data, name):
        if data[:7] in (b"UnityFS", b"UnityWe", b"UnityRa"):
            b = BundleFile(data, name)
            for k, node in b.files.items():
                if k.endswith((".resS", ".resource")):
                    self.resources[k.split("/")[-1]] = node
                    continue
                nd = node.get()
                if is_serialized_file(nd):
                    sf = SerializedFile(nd, k, self, b)
                    self._add(sf)
        elif is_serialized_file(data):
            if name.lower() in self.by_name:
                return  # already loaded (e.g. auto-loaded as a dependency)
            sf = SerializedFile(data, name, self, None)
            self._add(sf)
            self._load_siblings(sf)
        else:
            raise ValueError("%s is not a Unity bundle or serialized file" % name)

    def _load_siblings(self, sf):
        """Player data (level0, sharedassets0.assets ...): load referenced files from the same
        folder (and its Resources/ subfolder for Unity's built-in resources)."""
        for ext in sf.externals:
            base = ext.replace("\\", "/").split("/")[-1]
            if base.lower() in self.by_name:
                continue
            for d in list(self.search_dirs):
                for cand in (os.path.join(d, base), os.path.join(d, "Resources", base)):
                    if os.path.isfile(cand):
                        try:
                            with open(cand, "rb") as f:
                                data = f.read()
                            if is_serialized_file(data):
                                self.log.append("auto-loaded %s" % base)
                                self._add(SerializedFile(data, base, self, None))
                                self._load_siblings(self.by_name[base.lower()])
                        except Exception as e:
                            self.log.append("could not load %s: %s" % (base, e))
                        break
                if base.lower() in self.by_name:
                    break

    def _add(self, sf):
        self.files.append(sf)
        self.by_name[sf.name.lower()] = sf
        self.by_name[sf.name.split("/")[-1].lower()] = sf

    def read_external_resource(self, name, offset, size):
        node = self.resources.get(name)
        if node is not None:
            return node.read(offset, size)
        for d in self.search_dirs:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                with open(p, "rb") as f:
                    f.seek(offset)
                    return f.read(size)
        raise FileNotFoundError(name)

    def resolve(self, sf, pptr):
        """Resolve a PPtr dict relative to SerializedFile sf -> ObjectInfo or None."""
        if not pptr:
            return None
        fid = pptr.get("m_FileID", 0)
        pid = pptr.get("m_PathID", 0)
        if pid == 0:
            return None
        if fid == 0:
            target = sf
        else:
            if fid - 1 >= len(sf.externals):
                return None
            ext = sf.externals[fid - 1]
            base = ext.split("/")[-1].lower()
            target = self.by_name.get(base) or self.by_name.get(ext.lower())
            if target is None:
                return None
        return target.objects.get(pid)

    def objects(self):
        for sf in self.files:
            for o in sf.object_list:
                yield o
