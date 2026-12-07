"""
Asset extraction for Unity data that is not 3D content: textures, text assets, shaders and the
game's build/player settings.  Works on asset bundles and on raw player data (globalgamemanagers,
levelN, sharedassetsN.assets, resources.assets) - no Blender required:

    python -m lis_unity_importer.extract <file> [<file> ...] [-o OUTDIR]
"""

import os
import re

from . import unity_bundle as ub
from . import texture_decode as td

_BAD = re.compile(r'[^\w .\-]+', re.UNICODE)


def _clean(part):
    part = _BAD.sub("_", part).strip(" .")
    return part or "_"


def _resource_paths(env):
    """ObjectInfo key -> Resources path, from ResourceManager (globalgamemanagers)."""
    paths = {}
    for o in env.objects():
        if o.type_name != "ResourceManager":
            continue
        try:
            for path, ptr in o.read().get("m_Container", []):
                t = env.resolve(o.file, ptr)
                if t is not None:
                    paths.setdefault((t.file.name, t.path_id), path)
        except Exception:
            pass
    return paths


def _unique(path, used):
    base, ext = os.path.splitext(path)
    p, i = path, 1
    while p.lower() in used:
        p = "%s_%d%s" % (base, i, ext)
        i += 1
    used.add(p.lower())
    return p


def extract(env, outdir, textures=True, text_assets=True, report=True, log=print):
    """Write textures (PNG/HDR), text assets and a report. Returns counts."""
    os.makedirs(outdir, exist_ok=True)
    rpaths = _resource_paths(env)
    used = set()
    counts = {"textures": 0, "text_assets": 0, "failed": 0}

    def target(o, sub, name, ext):
        rp = rpaths.get((o.file.name, o.path_id))
        if rp:
            parts = [_clean(x) for x in rp.split("/")]
            rel = os.path.join("Resources", *parts[:-1], parts[-1] + ext)
        else:
            rel = os.path.join(sub, _clean(name) + ext)
        return os.path.join(outdir, _unique(rel, used))

    for o in env.objects():
        try:
            if textures and o.type_name == "Texture2D":
                d = o.read()
                fmt, w, h = d["m_TextureFormat"], d["m_Width"], d["m_Height"]
                if not td.is_supported(fmt) or w <= 0 or h <= 0:
                    continue
                size = td.mip0_size(fmt, w, h)
                sd = d.get("m_StreamData") or {}
                if sd.get("path") and sd.get("size"):
                    raw = o.file.read_resource(sd["path"], sd["offset"], size)
                else:
                    raw = d.get("image data") or b""
                if len(raw) < size:
                    raise ValueError("texture data truncated")
                img = td.decode(fmt, raw, w, h)
                hdr = fmt in td.HDR_FORMATS
                p = target(o, "Textures", d.get("m_Name") or str(o.path_id), ".hdr" if hdr else ".png")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                if hdr:
                    td.write_hdr(p, img)
                else:
                    td.write_png(p, img, 6)
                counts["textures"] += 1
            elif text_assets and o.type_name == "TextAsset":
                d = o.read()
                data = d.get("m_Script", b"")
                if isinstance(data, str):
                    data = data.encode("utf-8", "surrogateescape")
                name = d.get("m_Name") or str(o.path_id)
                ext = ""
                if not os.path.splitext(name)[1]:
                    head = data[:64].lstrip(b"\xef\xbb\xbf").lstrip()
                    if head.startswith(b"<?xml") or head.startswith(b"<"):
                        ext = ".xml" if head.startswith(b"<?xml") else ".txt"
                    else:
                        try:
                            data.decode("utf-8")
                            ext = ".txt"
                        except UnicodeDecodeError:
                            ext = ".bytes"
                p = target(o, "TextAssets", name, ext)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(data)
                counts["text_assets"] += 1
        except Exception as e:
            counts["failed"] += 1
            log("could not extract %s %s: %s" % (o.type_name, o.path_id, e))
    if report:
        with open(os.path.join(outdir, "report.txt"), "w", encoding="utf-8") as f:
            f.write(build_report(env, rpaths))
    return counts


def build_report(env, rpaths=None):
    rpaths = rpaths if rpaths is not None else _resource_paths(env)
    L = []
    for o in env.objects():
        try:
            if o.type_name == "PlayerSettings":
                d = o.read()
                L += ["== Player settings", "  company: %s" % d.get("companyName"),
                      "  product: %s" % d.get("productName"), "  version: %s" % d.get("bundleVersion"),
                      "  colour space: %s" % {0: "Gamma", 1: "Linear"}.get(d.get("m_ActiveColorSpace"), "?"), ""]
            elif o.type_name == "BuildSettings":
                d = o.read()
                L += ["== Scenes in build (Unity %s)" % d.get("m_Version", "")]
                L += ["  level%d: %s" % (i, s) for i, s in enumerate(d.get("scenes", []))] + [""]
        except Exception:
            pass
    L.append("== Files")
    for sf in env.files:
        L.append("  %s  (SerializedFile v%d, Unity %s, %d objects%s)" % (
            sf.name, sf.version, sf.unity_version, len(sf.objects),
            ", type trees stripped - read with the built-in 2019.4 database" if not sf.has_typetree else ""))
        for e in sf.externals:
            L.append("      -> %s" % e)
    L.append("")
    shaders = []
    for o in env.objects():
        if o.type_name == "Shader":
            try:
                shaders.append((o.read().get("m_ParsedForm") or {}).get("m_Name") or "?")
            except Exception:
                pass
    L.append("== Shaders (%d)" % len(shaders))
    L += ["  " + s for s in sorted(set(shaders))] + [""]
    if rpaths:
        L.append("== Resources paths (%d)" % len(rpaths))
        inv = {}
        for (fn, pid), p in rpaths.items():
            inv.setdefault(p, []).append((fn, pid))
        for p in sorted(inv):
            objs = []
            for fn, pid in inv[p]:
                sf = env.by_name.get(fn.lower())
                o = sf.objects.get(pid) if sf else None
                objs.append(o.type_name if o else "?")
            L.append("  %-60s %s" % (p, ", ".join(objs)))
        L.append("")
    import collections
    L.append("== Object counts")
    for sf in env.files:
        c = collections.Counter(o.type_name for o in sf.object_list)
        L.append("  %s: %s" % (sf.name, ", ".join("%s %d" % kv for kv in c.most_common())))
    return "\n".join(L) + "\n"


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args(argv)
    env = ub.Environment()
    for f in a.files:
        env.load_path(f)
    out = a.out or os.path.splitext(a.files[0])[0] + "_extracted"
    c = extract(env, out)
    print("wrote %(textures)d textures and %(text_assets)d text assets (%(failed)d failed)" % c, "to", out)


if __name__ == "__main__":
    main()
