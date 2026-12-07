"""
Builds Blender data (armatures, meshes, materials, images) from a loaded
Unity Environment.  Coordinates are converted from Unity (left-handed, Y-up,
+Z forward) to Blender (right-handed, Z-up, -Y forward).
"""

import os
import math
import tempfile
import time

import numpy as np
import bpy
import mathutils

from . import unity_bundle as ub
from . import mesh_decode as md
from . import texture_decode as td

# Unity -> Blender basis change.  p_b = C @ p_u   (det = -1: handedness flip)
C3 = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
C4 = np.eye(4)
C4[:3, :3] = C3

NORMAL_SLOTS = {"_BumpMap", "_NormalMap", "_DetailNormalMap", "_CryNormalMap", "_WrinkleMap",
                "_EyeNormal", "_Normal", "_NormalTex", "_BumpTex"}


def conv_matrix(m):
    return C4 @ m @ C4.T


def trs(pos, rot, scl):
    x, y, z, w = rot["x"], rot["y"], rot["z"], rot["w"]
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    m = np.eye(4)
    m[:3, :3] = r * np.array([scl["x"], scl["y"], scl["z"]])
    m[:3, 3] = (pos["x"], pos["y"], pos["z"])
    return m


def safe_inv(m):
    """Inverse that tolerates zero-scaled (singular) Unity transforms."""
    try:
        if abs(np.linalg.det(m)) > 1e-12:
            return np.linalg.inv(m)
    except Exception:
        pass
    return np.linalg.pinv(m)


def is_singular(m):
    return abs(np.linalg.det(m[:3, :3])) < 1e-12


def to_mu(m):
    return mathutils.Matrix([list(r) for r in m])


def ortho(m3):
    """Remove scale/shear from a 3x3 matrix, keeping a proper rotation."""
    u, _, vt = np.linalg.svd(m3)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def safe_name(s, fallback="Unnamed"):
    s = (s or "").strip()
    return s if s else fallback


# --------------------------------------------------------------------------
# version helpers
# --------------------------------------------------------------------------

def _inp(node, *names):
    for n in names:
        s = node.inputs.get(n)
        if s is not None:
            return s
    return None


def _set_colorspace(img, kind):
    names = {"srgb": ["sRGB"], "data": ["Non-Color", "Raw", "Generic Data"],
             "linear": ["Linear Rec.709", "Linear", "scene_linear"]}[kind]
    for n in names:
        try:
            img.colorspace_settings.name = n
            return
        except Exception:
            continue


class Nodes:
    """Small helper around a material node tree."""

    def __init__(self, mat):
        try:
            mat.use_nodes = True
        except Exception:
            pass
        self.nt = mat.node_tree
        self.nodes = self.nt.nodes
        self.links = self.nt.links

    def new(self, typ, x, y, label=None):
        n = self.nodes.new(typ)
        n.location = (x, y)
        if label:
            n.label = label
        return n

    def link(self, a, b):
        if a is not None and b is not None:
            self.links.new(a, b)

    def mix(self, x, y, blend="MULTIPLY", fac=1.0, a=None, b=None, label=None):
        try:
            n = self.new("ShaderNodeMix", x, y, label)
            n.data_type = "RGBA"
            n.blend_type = blend
            n.inputs[0].default_value = fac
            ia, ib, out = n.inputs[6], n.inputs[7], n.outputs[2]
        except Exception:
            n = self.new("ShaderNodeMixRGB", x, y, label)
            n.blend_type = blend
            n.inputs[0].default_value = fac
            ia, ib, out = n.inputs[1], n.inputs[2], n.outputs[0]
        if a is not None:
            if isinstance(a, (tuple, list)):
                ia.default_value = a
            else:
                self.link(a, ia)
        if b is not None:
            if isinstance(b, (tuple, list)):
                ib.default_value = b
            else:
                self.link(b, ib)
        return n, ia, ib, out

    def math(self, x, y, op, a=None, b=None, label=None, clamp=False):
        n = self.new("ShaderNodeMath", x, y, label)
        n.operation = op
        n.use_clamp = clamp
        for i, v in ((0, a), (1, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.link(v, n.inputs[i])
        return n.outputs[0]

    def separate(self, x, y, color_socket):
        try:
            n = self.new("ShaderNodeSeparateColor", x, y)
        except Exception:
            n = self.new("ShaderNodeSeparateRGB", x, y)
        self.link(color_socket, n.inputs[0])
        return n.outputs[0], n.outputs[1], n.outputs[2]


# --------------------------------------------------------------------------
# Main builder
# --------------------------------------------------------------------------

STATE_LABELS = {
    "E3_S02A_CHLOEGOTDRESSED": "Blue hair (E3 - Chloe got dressed)",
    "CHLOE_BRUISE": "Black eye (bruise)",
    "CHLOE_GREASE": "Greasy hands / body",
    "CHLOE_PAINTHAND": "Paint on hands",
    "E2_S06_BraceletChloe": "Wears Rachel's bracelet (E2)",
    "E3_s07_givebracelet": "Gave the bracelet back (E3)",
}


def _float_prop(obj, key, default, label):
    if key not in obj.keys():
        obj[key] = float(default)
    try:
        ui = obj.id_properties_ui(key)
        ui.update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, description=label)
    except Exception:
        pass


def _drive(owner, path, target_obj, prop, expr, index=-1):
    fc = owner.driver_add(path, index) if index >= 0 else owner.driver_add(path)
    drv = fc.driver
    drv.type = "SCRIPTED"
    for v in list(drv.variables):
        drv.variables.remove(v)
    var = drv.variables.new()
    var.name = "var"
    var.type = "SINGLE_PROP"
    var.targets[0].id_type = "OBJECT"
    var.targets[0].id = target_obj
    var.targets[0].data_path = '["%s"]' % prop
    drv.expression = expr
    return fc


def apply_game_states(obj):
    """Apply CharMaterialSwap / MeshSwap rules for the enabled game states (game order: later wins)."""
    import json
    try:
        logic = json.loads(obj.get("lis_logic", "{}"))
    except Exception:
        return
    on = {it.name for it in getattr(obj, "lis_states", []) if it.enabled}
    # materials: start from defaults, then apply swaps in order
    slots = {}
    for sw in logic.get("material_swaps", []):
        slots.setdefault((sw["object"], sw["slot"]), sw["default"])
    for sw in logic.get("material_swaps", []):
        if any(v in on for v in sw["vars"]):
            slots[(sw["object"], sw["slot"])] = sw["material"]
    for (on_, idx), mname in slots.items():
        ob = bpy.data.objects.get(on_)
        m = bpy.data.materials.get(mname) if mname else None
        if ob is not None and idx < len(ob.data.materials):
            ob.data.materials[idx] = m
    vis = dict(logic.get("mesh_defaults", {}))
    for ms in logic.get("mesh_swaps", []):
        if ms["state"] in on:
            for n in ms["objects"]:
                vis[n] = ms["show"]
    for n, show in vis.items():
        ob = bpy.data.objects.get(n)
        if ob is not None:
            ob.hide_render = not show
            ob.hide_viewport = not show
            try:
                ob.hide_set(not show)
            except Exception:
                pass


class _WorldNodes(Nodes):
    def __init__(self, nt):
        self.nt = nt
        self.nodes = nt.nodes
        self.links = nt.links


class Options:
    import_meshes = True
    import_materials = True
    import_textures = True
    import_armature = True
    import_blendshapes = True
    import_static = True
    import_inactive = True
    import_sockets = True
    weld_vertices = True
    bone_axis = "AUTO"
    texture_dir = ""
    pack_images = False
    reuse_textures = True
    png_compression = 3
    scale = 1.0
    shader_text = True
    ao_in_basecolor = True
    import_colliders = False
    lod0_only = True
    import_lights = True
    light_scale = 1.0
    arrange_prefabs = True
    threads = 0
    backface_culling = True
    fx_volumes = "HIDDEN"
    import_sky = True
    character_logic = True
    reset_prefab_roots = True
    eye_target = True


class Builder:
    def __init__(self, env, opts, source_name="Unity", report=print):
        self.env = env
        self.o = opts
        self.source_name = source_name
        self.report = report
        self.images = {}       # (file, path_id) -> bpy image
        self.materials = {}    # (file, path_id) -> bpy material
        self.shader_names = {}
        self.shader_cull = {}
        self.normal_textures = set()
        self.stats = {"meshes": 0, "materials": 0, "textures": 0, "armatures": 0, "bones": 0,
                      "shape_keys": 0, "warnings": 0}
        self.collection = None
        self.col = None
        self.root_objects = []
        self.mesh_cache = {}
        self.decoded_cache = {}
        self.lod_skip = set()
        self.is_scene = False
        self.obj_of_tr = {}
        self._axes = {}

    def warn(self, msg):
        self.stats["warnings"] += 1
        self.report("WARNING: " + msg)

    # ---------------- scene graph ----------------

    def _index(self):
        env = self.env
        self.go = {}      # key -> dict
        self.tr = {}      # key -> dict
        self.go_of_tr = {}
        self.tr_of_go = {}
        self.components = {}  # go key -> list of ObjectInfo
        for o in env.objects():
            if o.type_name == "GameObject":
                k = (o.file.name, o.path_id)
                d = o.read()
                self.go[k] = d
                comps = []
                for c in d.get("m_Component", []):
                    ptr = c["component"] if isinstance(c, dict) else c[1]
                    co = env.resolve(o.file, ptr)
                    if co is not None:
                        comps.append(co)
                self.components[k] = comps
                for co in comps:
                    if co.type_name in ("Transform", "RectTransform"):
                        tk = (co.file.name, co.path_id)
                        self.go_of_tr[tk] = k
                        self.tr_of_go[k] = tk
        for o in env.objects():
            if o.type_name in ("Transform", "RectTransform"):
                self.tr[(o.file.name, o.path_id)] = (o, o.read())
        self.parent = {}
        self.children = {}
        for k, (o, d) in self.tr.items():
            p = env.resolve(o.file, d.get("m_Father"))
            pk = (p.file.name, p.path_id) if p is not None else None
            self.parent[k] = pk
            self.children.setdefault(pk, []).append(k)
        # world matrices (Unity space)
        self.local = {k: trs(d["m_LocalPosition"], d["m_LocalRotation"], d["m_LocalScale"])
                      for k, (o, d) in self.tr.items()}
        # Prefab roots of characters/props carry whatever transform the artist left on them
        # (e.g. CH_M_Chloe_DU1 is saved turned ~95 deg); the game re-places them when spawned.
        self.root_reset = {}
        if self.o.reset_prefab_roots and not self.is_scene:
            for k, (o, d) in self.tr.items():
                p = self.env.resolve(o.file, d.get("m_Father"))
                if p is None and not np.allclose(self.local[k], np.eye(4), atol=1e-5):
                    self.root_reset[k] = d
                    self.local[k] = np.eye(4)
        self.world = {}
        for k in self.tr:
            self._world(k)

    def _world(self, k):
        w = self.world.get(k)
        if w is None:
            p = self.parent.get(k)
            w = self.local[k] if p is None or p not in self.tr else self._world(p) @ self.local[k]
            self.world[k] = w
        return w

    def tname(self, tk):
        gk = self.go_of_tr.get(tk)
        return safe_name(self.go[gk].get("m_Name") if gk else None, "Transform")

    def go_active(self, tk):
        # active in hierarchy
        while tk is not None:
            gk = self.go_of_tr.get(tk)
            if gk and not self.go[gk].get("m_IsActive", True):
                return False
            tk = self.parent.get(tk)
        return True

    def root_of(self, tk):
        while self.parent.get(tk) is not None and self.parent[tk] in self.tr:
            tk = self.parent[tk]
        return tk

    def comps_of(self, tk, typ):
        gk = self.go_of_tr.get(tk)
        return [c for c in self.components.get(gk, []) if c.type_name == typ]

    # ---------------- top level ----------------

    def build(self):
        t0 = time.time()
        self.is_scene = self._detect_scene()
        self._index()
        self.collection = bpy.data.collections.new(self.source_name)
        bpy.context.scene.collection.children.link(self.collection)
        self.col = self.collection
        if self.o.lod0_only:
            self._collect_lods()

        # renderers grouped by hierarchy root
        smrs = [o for o in self.env.objects() if o.type_name == "SkinnedMeshRenderer"]
        mrs = [o for o in self.env.objects() if o.type_name == "MeshRenderer"] if self.o.import_static else []
        roots = {}
        for r in smrs + mrs:
            d = r.read()
            gk = self.env.resolve(r.file, d["m_GameObject"])
            if gk is None:
                continue
            tk = self.tr_of_go.get((gk.file.name, gk.path_id))
            if tk is None:
                continue
            roots.setdefault(self.root_of(tk), []).append((r, d, tk))

        self._prepare_texture_usage()
        if self.o.shader_text:
            self._write_shader_text()
        if self.o.import_textures and self.o.import_materials:
            self._prefetch_textures(roots)

        if not roots:
            self.warn("No renderers found - importing textures/materials only")
            if self.o.import_materials:
                for o in self.env.objects():
                    if o.type_name == "Material":
                        self.material(o)
            elif self.o.import_textures:
                for o in self.env.objects():
                    if o.type_name == "Texture2D":
                        self.image(o)

        per_root_collections = not self.is_scene and len(roots) > 1
        groups = []
        for rk, rends in roots.items():
            self.root_objects = []
            if per_root_collections:
                self.col = bpy.data.collections.new(self.tname(rk))
                self.collection.children.link(self.col)
            self._build_root(rk, rends)
            groups.append((rk, self.root_objects))
        self.col = self.collection
        if self.is_scene and self.o.import_lights:
            self._make_lights()
        if self.is_scene and self.o.import_sky:
            try:
                self._make_world()
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.warn("sky/world: %s" % e)
        if per_root_collections and self.o.arrange_prefabs:
            self._arrange(groups)
        self.stats["time"] = time.time() - t0
        self.stats["scene"] = self.is_scene
        return self.stats

    def _detect_scene(self):
        import re
        for sf in self.env.files:
            if sf.name.startswith("BuildPlayer-") and not sf.name.endswith(".sharedAssets"):
                return True
            if re.fullmatch(r"level\d+", sf.name.split("/")[-1]):  # player build scene file
                return True
        for o in self.env.objects():
            if o.type_name == "AssetBundle":
                try:
                    if o.read().get("m_IsStreamedSceneAssetBundle"):
                        return True
                except Exception:
                    pass
        return False

    def _collect_lods(self):
        for o in self.env.objects():
            if o.type_name != "LODGroup":
                continue
            try:
                lods = o.read().get("m_LODs", [])
            except Exception:
                continue
            for li, lod in enumerate(lods):
                if li == 0:
                    continue
                for rr in lod.get("renderers", []):
                    ro = self.env.resolve(o.file, rr.get("renderer"))
                    if ro is not None:
                        self.lod_skip.add((ro.file.name, ro.path_id))
        # a renderer listed in LOD0 of some group is never skipped
        for o in self.env.objects():
            if o.type_name != "LODGroup":
                continue
            lods = o.read().get("m_LODs", [])
            if lods:
                for rr in lods[0].get("renderers", []):
                    ro = self.env.resolve(o.file, rr.get("renderer"))
                    if ro is not None:
                        self.lod_skip.discard((ro.file.name, ro.path_id))

    def _arrange(self, groups):
        """Lay prefabs from content bundles side by side along +X instead of stacking at the origin."""
        bpy.context.view_layer.update()
        x = 0.0
        gap = 0.5 * self.o.scale
        for rk, objs in groups:
            tops = [ob for ob in objs if ob.parent is None or ob.parent not in objs]
            mins, maxs = [], []
            for ob in objs:
                if ob.type != "MESH":
                    continue
                for c in ob.bound_box:
                    v = ob.matrix_world @ mathutils.Vector(c)
                    mins.append(v)
            if not mins or not tops:
                continue
            xs = [v.x for v in mins]
            lo, hi = min(xs), max(xs)
            dx = x - lo
            for ob in tops:
                ob.location.x += dx
            x += (hi - lo) + gap

    def _make_world(self):
        """Blender World from the level's RenderSettings (skybox dome texture, ambient, fog info)."""
        rso = next((o for o in self.env.objects() if o.type_name == "RenderSettings"), None)
        if rso is None:
            return
        rs = rso.read()
        w = bpy.data.worlds.new(os.path.splitext(self.source_name)[0] + " Sky")
        try:
            w.use_nodes = True
        except Exception:
            pass
        nt = w.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        N = _WorldNodes(nt)
        out = N.new("ShaderNodeOutputWorld", 1400, 0)
        cam_bg = N.new("ShaderNodeBackground", 900, 150, "camera sees")
        light_bg = N.new("ShaderNodeBackground", 900, -100, "lighting (ambient intensity)")
        lp = N.new("ShaderNodeLightPath", 900, 400)
        mix = N.new("ShaderNodeMixShader", 1150, 0)
        N.link(lp.outputs["Is Camera Ray"], mix.inputs[0])
        N.link(light_bg.outputs[0], mix.inputs[1])
        N.link(cam_bg.outputs[0], mix.inputs[2])
        N.link(mix.outputs[0], out.inputs[0])
        amb_int = float(rs.get("m_AmbientIntensity", 1.0))
        light_bg.inputs[1].default_value = amb_int
        sky_col = None
        smo = self.env.resolve(rso.file, rs.get("m_SkyboxMaterial"))
        if smo is not None:
            md_ = smo.read()
            sp = md_.get("m_SavedProperties", {})
            fl = dict(sp.get("m_Floats", []))
            co = {k: (v["r"], v["g"], v["b"], v["a"]) for k, v in sp.get("m_Colors", [])}
            tex = None
            for slot, te in sp.get("m_TexEnvs", []):
                if slot == "_MainTex":
                    t = self.env.resolve(smo.file, te.get("m_Texture"))
                    if t is not None:
                        tex = self.image(t)
            exposure = fl.get("_Exposure", 1.0)
            tint = co.get("_SkyTint", (0.5, 0.5, 0.5, 1))
            ground = co.get("_GroundColor", (0.3, 0.3, 0.3, 1))
            rot = math.radians(co.get("_PositionArgs", (0, 0, 0, 0))[2])
            if tex is not None:
                # world direction (Blender) -> Unity: x_u=-x_b, y_u=z_b, z_u=-y_b
                tc = N.new("ShaderNodeTexCoord", -1400, 0)
                sep = N.new("ShaderNodeSeparateXYZ", -1200, 0)
                N.link(tc.outputs["Generated"], sep.inputs[0])
                up = sep.outputs[2]
                elev = N.math(-1000, 150, "ARCCOSINE", up)                       # 0 at zenith
                radius = N.math(-800, 150, "MULTIPLY", elev, 0.5 / (math.pi / 2), "dome radius")
                nx = N.math(-1000, -50, "MULTIPLY", sep.outputs[0], -1.0)
                nz = N.math(-1000, -200, "MULTIPLY", sep.outputs[1], -1.0)
                az = N.math(-800, -100, "ARCTAN2", nz, nx, "azimuth")
                az = N.math(-650, -100, "ADD", az, rot, "_PositionArgs.z rotation")
                cu = N.math(-500, 0, "COSINE", az)
                su = N.math(-500, -150, "SINE", az)
                u = N.math(-350, 50, "MULTIPLY_ADD", cu, radius)
                u.node.inputs[2].default_value = 0.5
                v = N.math(-350, -150, "MULTIPLY_ADD", su, radius)
                v.node.inputs[2].default_value = 0.5
                cmb = N.new("ShaderNodeCombineXYZ", -150, -50)
                N.link(u, cmb.inputs[0])
                N.link(v, cmb.inputs[1])
                img = N.new("ShaderNodeTexImage", 50, 0, "sky dome (_MainTex)")
                img.image = tex
                img.extension = "EXTEND"
                N.link(cmb.outputs[0], img.inputs[0])
                # tint & exposure (Unity sky tint 0.5 == neutral)
                tmul = N.new("ShaderNodeMix", 330, 0, "_SkyTint x2 x _Exposure")
                tmul.data_type = "RGBA"
                tmul.blend_type = "MULTIPLY"
                tmul.inputs[0].default_value = 1.0
                N.link(img.outputs[0], tmul.inputs[6])
                tmul.inputs[7].default_value = tuple(min(4.0, c * 2.0 * exposure) for c in tint[:3]) + (1,)
                # ground below horizon
                hz = N.math(330, -250, "GREATER_THAN", up, 0.0, "above horizon")
                gm = N.new("ShaderNodeMix", 600, 0, "ground / sky")
                gm.data_type = "RGBA"
                N.link(hz, gm.inputs[0])
                gm.inputs[6].default_value = tuple(c * exposure for c in ground[:3]) + (1,)
                N.link(tmul.outputs[2], gm.inputs[7])
                sky_col = gm.outputs[2]
            w["unity_skybox"] = md_.get("m_Name", "")
        if sky_col is None:
            c = rs.get("m_AmbientSkyColor", {"r": 0.2, "g": 0.2, "b": 0.25})
            cam_bg.inputs[0].default_value = (c["r"], c["g"], c["b"], 1)
            light_bg.inputs[0].default_value = (c["r"], c["g"], c["b"], 1)
        else:
            N.link(sky_col, cam_bg.inputs[0])
            N.link(sky_col, light_bg.inputs[0])
        for k in ("m_Fog", "m_FogMode", "m_FogDensity", "m_LinearFogStart", "m_LinearFogEnd", "m_AmbientMode",
                  "m_AmbientIntensity"):
            if k in rs:
                w["unity_" + k[2:]] = rs[k] if not isinstance(rs[k], bool) else int(rs[k])
        fc = rs.get("m_FogColor")
        if fc:
            w["unity_FogColor"] = [fc["r"], fc["g"], fc["b"]]
        bpy.context.scene.world = w
        self.stats["world"] = w.name

    # ---------------- game character logic (MonoBehaviours) ----------------

    def _script_name(self, o, d):
        sc = self.env.resolve(o.file, d.get("m_Script"))
        if sc is None:
            return ""
        try:
            return sc.read().get("m_ClassName", "")
        except Exception:
            return ""

    def _tk_of(self, sf, pptr):
        """Transform key for a PPtr to a GameObject / Transform / Component."""
        o = self.env.resolve(sf, pptr)
        if o is None:
            return None
        if o.type_name in ("Transform", "RectTransform"):
            return (o.file.name, o.path_id)
        if o.type_name == "GameObject":
            return self.tr_of_go.get((o.file.name, o.path_id))
        try:
            g = self.env.resolve(o.file, o.read().get("m_GameObject"))
            return self.tr_of_go.get((g.file.name, g.path_id)) if g else None
        except Exception:
            return None

    def _objs_under(self, tk):
        out = []
        stack = [tk]
        while stack:
            k = stack.pop()
            out.extend(self.obj_of_tr.get(k, []))
            stack.extend(self.children.get(k, []))
        return out

    def _character_logic(self, rk, arm_obj, bone_names):
        """Rebuild LiS character scripts: CharMaterialSwap / MeshSwap (game-state variants),
        CryController (tears/wet/redness), EyeAndHeadAnimator (blink + eye look-at)."""
        monos = []
        for o in self.env.objects():
            if o.type_name != "MonoBehaviour":
                continue
            try:
                d = o.read()
            except Exception:
                continue
            tk = self._tk_of(o.file, d.get("m_GameObject"))
            if tk is None or self.root_of(tk) != rk:
                continue
            monos.append((o, d, self._script_name(o, d)))
        if not monos:
            return
        logic = {"material_swaps": [], "mesh_swaps": [], "states": [], "cry": False}
        states = []

        def add_state(v):
            if v not in states:
                states.append(v)

        for o, d, sn in monos:
            if sn == "CharMaterialSwap":
                tk = self._tk_of(o.file, d.get("m_meshToChange"))
                objs = [ob for ob in self.obj_of_tr.get(tk, []) if ob.type == "MESH"] if tk else []
                for em in d.get("m_extraMaterials", []):
                    mo = self.env.resolve(o.file, em.get("m_material"))
                    if mo is None or not objs:
                        continue
                    mat = self.material(mo)
                    mat.use_fake_user = True  # unassigned until a game state is enabled: keep it on save
                    for ob in objs:
                        idx = em.get("m_materialIdx", 0)
                        if idx >= len(ob.data.materials):
                            continue
                        default = ob.data.materials[idx]
                        if default is not None:
                            default.use_fake_user = True
                        logic["material_swaps"].append({
                            "object": ob.name, "slot": idx, "vars": list(em.get("m_variables", [])),
                            "material": mat.name, "default": default.name if default else ""})
                    for v in em.get("m_variables", []):
                        add_state(v)
            elif sn == "MeshSwap":
                for tp in d.get("m_togglePerameters", []):
                    objs = []
                    for g in tp.get("m_gameObjectList", []):
                        gk = self._tk_of(o.file, g)
                        if gk is not None:
                            objs += [ob.name for ob in self._objs_under(gk)]
                    if not objs:
                        continue
                    logic["mesh_swaps"].append({
                        "state": tp.get("m_gameState", ""), "value": tp.get("m_gameStateValue", 1),
                        "show": bool(tp.get("m_toggleValue", 1)), "objects": objs})
                    add_state(tp.get("m_gameState", ""))
            elif sn == "CryController":
                logic["cry"] = True
            elif sn == "EyeAndHeadAnimator" and arm_obj is not None:
                self._eye_rig(o, d, arm_obj, bone_names)
        # defaults for objects touched by mesh swaps
        logic["mesh_defaults"] = {}
        for ms in logic["mesh_swaps"]:
            for n in ms["objects"]:
                ob = bpy.data.objects.get(n)
                if ob is not None:
                    logic["mesh_defaults"][n] = not ob.hide_render
        logic["states"] = states
        target = arm_obj
        if target is None:
            objs = self._objs_under(rk)
            target = objs[0] if objs else None
        if target is None:
            return
        import json
        target["lis_logic"] = json.dumps(logic)
        if hasattr(target, "lis_states"):
            target.lis_states.clear()
            for v in states:
                it = target.lis_states.add()
                it.name = v
                it.label = STATE_LABELS.get(v, v)
        # crying sliders driving every cry-capable material of this character
        cry_mats = set()
        for ob in self._objs_under(rk):
            if ob.type == "MESH":
                for m in ob.data.materials:
                    if m is not None and m.get("lis_cry"):
                        cry_mats.add(m)
        for sw in logic["material_swaps"]:
            m = bpy.data.materials.get(sw["material"])
            if m is not None and m.get("lis_cry"):
                cry_mats.add(m)
        if cry_mats:
            for key, lab in (("lis_tears", "Tears"), ("lis_wet", "Wet"), ("lis_redness", "Redness")):
                _float_prop(target, key, 0.0, lab)
            for m in cry_mats:
                for nname, prop in (("lis_cry_tears", "lis_tears"), ("lis_cry_wet", "lis_wet"),
                                    ("lis_cry_red", "lis_redness"), ("lis_cry_redeye", "lis_redness")):
                    node = m.node_tree.nodes.get(nname)
                    if node is not None:
                        _drive(node.outputs[0], "default_value", target, prop, "var")
        self.stats["characters_with_logic"] = self.stats.get("characters_with_logic", 0) + 1

    def _eye_rig(self, o, d, arm, bone_names):
        cd = d.get("controlData") or {}
        pb = arm.pose.bones
        # --- blink: eyelid bones from default to calibrated closed rotation
        lids = []
        for bkey, lkey in (("upperEyeLidLeft", "upperLeftLimiter"), ("upperEyeLidRight", "upperRightLimiter"),
                           ("lowerEyeLidLeft", "lowerLeftLimiter"), ("lowerEyeLidRight", "lowerRightLimiter")):
            tk = self._tk_of(o.file, cd.get(bkey))
            lim = cd.get(lkey) or {}
            bn = bone_names.get(tk) if tk else None
            if not bn or bn not in pb or not lim.get("closedQ") or not lim.get("defaultQ"):
                continue
            qd, qc = lim["defaultQ"], lim["closedQ"]
            if abs(qc.get("w", 0)) < 1e-6 and abs(qc.get("x", 0)) < 1e-6:
                continue
            rd = trs({"x": 0, "y": 0, "z": 0}, qd, {"x": 1, "y": 1, "z": 1})[:3, :3]
            rc = trs({"x": 0, "y": 0, "z": 0}, qc, {"x": 1, "y": 1, "z": 1})[:3, :3]
            A = _axis_correction(self._axes.get(tk, "Y"))
            basis = A.T @ (C3 @ (rd.T @ rc) @ C3.T) @ A
            q = mathutils.Matrix([list(r) for r in basis]).to_quaternion()
            lids.append((bn, q))
        if lids:
            _float_prop(arm, "lis_blink", 0.0, "Blink")
            for bn, q in lids:
                p = pb[bn]
                p.rotation_mode = "QUATERNION"
                for i, comp in enumerate((q.w, q.x, q.y, q.z)):
                    base = 1.0 if i == 0 else 0.0
                    _drive(p, "rotation_quaternion", arm, "lis_blink", "%r + (%r) * var" % (base, comp - base), index=i)
        # --- eye look-at target
        eyes = []
        for key in ("leftEye", "rightEye"):
            tk = self._tk_of(o.file, cd.get(key))
            bn = bone_names.get(tk) if tk else None
            if bn and bn in pb:
                eyes.append(bn)
        if eyes and self.o.eye_target:
            bpy.context.view_layer.update()
            heads = [arm.matrix_world @ arm.data.bones[b].head_local for b in eyes]
            c = sum(heads, mathutils.Vector()) / len(heads)
            fwd = (arm.matrix_world.to_3x3() @ mathutils.Vector((0, -1, 0))).normalized()
            tgt = bpy.data.objects.new(arm.name + "_LookTarget", None)
            tgt.empty_display_type = "SPHERE"
            tgt.empty_display_size = 0.03 * self.o.scale
            self.col.objects.link(tgt)
            tgt.location = c + fwd * 1.5 * self.o.scale
            tgt.parent = arm
            tgt.matrix_parent_inverse = arm.matrix_world.inverted()
            _float_prop(arm, "lis_eye_target", 1.0, "Eyes follow target")
            arm["lis_look_target"] = tgt.name
            for bn in eyes:
                bone = arm.data.bones[bn]
                m = (arm.matrix_world.to_3x3() @ bone.matrix_local.to_3x3())
                best, ax = -2.0, "TRACK_Y"
                for i, n in enumerate("XYZ"):
                    dv = m.col[i].normalized().dot(fwd)
                    for sgn, name in ((1, "TRACK_" + n), (-1, "TRACK_NEGATIVE_" + n)):
                        if sgn * dv > best:
                            best, ax = sgn * dv, name
                con = pb[bn].constraints.new("DAMPED_TRACK")
                con.name = "LiS Look At"
                con.target = tgt
                con.track_axis = ax
                _drive(con, "influence", arm, "lis_eye_target", "var")

    def _make_lights(self):
        made = 0
        for o in self.env.objects():
            if o.type_name not in ("Light", "Camera"):
                continue
            try:
                d = o.read()
                go = self.env.resolve(o.file, d.get("m_GameObject"))
                tk = self.tr_of_go.get((go.file.name, go.path_id)) if go else None
                if tk is None:
                    continue
                name = self.tname(tk)
                if o.type_name == "Light":
                    t = d.get("m_Type", 2)
                    kind = {0: "SPOT", 1: "SUN", 2: "POINT", 3: "AREA", 4: "AREA"}.get(t, "POINT")
                    ld = bpy.data.lights.new(name, kind)
                    c = d.get("m_Color", {"r": 1, "g": 1, "b": 1})
                    ld.color = (c["r"], c["g"], c["b"])
                    inten = d.get("m_Intensity", 1.0)
                    # Calibrated against Cycles: sun strength S lights white diffuse to S/pi, a point
                    # light of P watts gives P/(4 pi^2 d^2).  Unity (built-in RP) gives I * atten(d),
                    # atten ~ 1/(1+25(d/R)^2); matching at d = R/4 gives P ~= I * R^2.
                    if kind == "SUN":
                        ld.energy = inten * math.pi * self.o.light_scale
                    else:
                        rng = d.get("m_Range", 10.0) * self.o.scale
                        ld.energy = inten * self.o.light_scale * max(rng, 0.1) ** 2
                        try:
                            ld.use_custom_distance = True
                            ld.cutoff_distance = rng
                        except Exception:
                            pass
                    if kind == "SPOT":
                        ld.spot_size = math.radians(min(180.0, d.get("m_SpotAngle", 30.0)))
                        ld.spot_blend = 0.3
                    if kind == "AREA":
                        sz = d.get("m_AreaSize", {"x": 1, "y": 1})
                        ld.shape = "RECTANGLE"
                        ld.size, ld.size_y = sz.get("x", 1) * self.o.scale, sz.get("y", 1) * self.o.scale
                    ob = bpy.data.objects.new(name, ld)
                else:
                    cd = bpy.data.cameras.new(name)
                    cd.sensor_fit = "VERTICAL"
                    cd.angle_y = math.radians(d.get("field of view", d.get("m_FieldOfView", 60.0)))
                    cd.clip_start = d.get("near clip plane", 0.1) * self.o.scale
                    cd.clip_end = d.get("far clip plane", 1000.0) * self.o.scale
                    ob = bpy.data.objects.new(name, cd)
                self.collection.objects.link(ob)
                # Unity lights/cameras look along local +Z, Blender ones along local -Z.
                m = self._b(self.world[tk])
                # local -Z (Blender view dir) -> converted Unity +Z, local +Y (up) -> converted Unity +Y
                rx = np.eye(4)
                rx[:3, :3] = [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
                m3 = ortho(m[:3, :3])
                mm = np.eye(4)
                mm[:3, :3] = m3
                mm[:3, 3] = m[:3, 3]
                ob.matrix_world = to_mu(mm @ rx)
                if not d.get("m_Enabled", True) or not self.go_active(tk):
                    ob.hide_render = True
                    try:
                        ob.hide_set(True)
                    except Exception:
                        pass
                made += 1
            except Exception as e:
                self.warn("light/camera %s: %s" % (o.path_id, e))
        self.stats["lights"] = made

    def _build_root(self, rk, rends):
        name = self.tname(rk)
        root_world = self.world[rk]
        skinned = [(r, d, tk) for (r, d, tk) in rends if r.type_name == "SkinnedMeshRenderer"]
        static = [(r, d, tk) for (r, d, tk) in rends if r.type_name == "MeshRenderer"]

        # gather bones
        smr_bones = []
        bone_set = set()
        for r, d, tk in skinned:
            bl = []
            for b in d.get("m_Bones", []):
                bo = self.env.resolve(r.file, b)
                bk = (bo.file.name, bo.path_id) if bo is not None else None
                bl.append(bk)
                if bk in self.tr:
                    bone_set.add(bk)
            rb = self.env.resolve(r.file, d.get("m_RootBone"))
            if rb is not None and (rb.file.name, rb.path_id) in self.tr:
                bone_set.add((rb.file.name, rb.path_id))
            smr_bones.append(bl)

        arm_obj = None
        rest = {}
        bone_names = {}
        if skinned and self.o.import_armature and bone_set:
            # ancestors up to (excluding) root
            for bk in list(bone_set):
                p = self.parent.get(bk)
                while p is not None and p != rk and p in self.tr:
                    bone_set.add(p)
                    p = self.parent.get(p)
            renderer_tks = {tk for (_, _, tk) in rends}
            if self.o.import_sockets:
                stack = list(bone_set)
                while stack:
                    k = stack.pop()
                    for c in self.children.get(k, []):
                        if c in bone_set or c in renderer_tks:
                            continue
                        if self.comps_of(c, "SkinnedMeshRenderer") or self.comps_of(c, "MeshRenderer"):
                            continue
                        bone_set.add(c)
                        stack.append(c)
            bone_set.discard(rk)
            rest = self._rest_matrices(rk, bone_set, skinned, smr_bones)
            arm_obj, bone_names = self._make_armature(name, rk, bone_set, rest)

        container = arm_obj
        if container is None and len(rends) > 1:
            container = bpy.data.objects.new(name, None)
            container.empty_display_type = "PLAIN_AXES"
            self.col.objects.link(container)
            self.root_objects.append(container)
            container.matrix_world = to_mu(self._b(root_world))
        if container is not None:
            container["unity_source"] = self.source_name
            if rk in self.root_reset:
                rd = self.root_reset[rk]
                container["unity_root_position"] = [rd["m_LocalPosition"][c] for c in "xyz"]
                container["unity_root_rotation"] = [rd["m_LocalRotation"][c] for c in "xyzw"]
                container["unity_root_scale"] = [rd["m_LocalScale"][c] for c in "xyz"]

        if not self.o.import_meshes:
            return
        for i, (r, d, tk) in enumerate(skinned):
            self._make_skinned(r, d, tk, smr_bones[i], rest, bone_names, arm_obj, container, rk)
        for r, d, tk in static:
            self._make_static(r, d, tk, arm_obj, container, rk, bone_names)
        if self.o.character_logic and not self.is_scene:
            try:
                self._character_logic(rk, arm_obj, bone_names)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.warn("character logic (%s): %s" % (self.tname(rk), e))

    def _b(self, m):
        """Unity world matrix -> Blender matrix with scale option."""
        mb = conv_matrix(m)
        if self.o.scale != 1.0:
            mb = mb.copy()
            mb[:3, 3] *= self.o.scale
        return mb

    # ---------------- skeleton ----------------

    def _rest_matrices(self, rk, bone_set, skinned, smr_bones):
        """Bone rest (Unity world space) from bind poses, falling back to the hierarchy."""
        rest = {}
        order = sorted(range(len(skinned)), key=lambda i: -len(smr_bones[i]))
        for i in order:
            r, d, tk = skinned[i]
            mo = self.env.resolve(r.file, d.get("m_Mesh"))
            if mo is None:
                continue
            m = mo.read()
            bps = m.get("m_BindPose", [])
            mw = self.world[tk]
            for j, bk in enumerate(smr_bones[i]):
                if bk is None or bk in rest or j >= len(bps):
                    continue
                bp = bps[j]
                bpm = np.array([[bp["e%d%d" % (a, c)] for c in range(4)] for a in range(4)])
                try:
                    rest[bk] = mw @ np.linalg.inv(bpm)
                except np.linalg.LinAlgError:
                    pass

        def resolve(k):
            if k in rest:
                return rest[k]
            p = self.parent.get(k)
            if p is None or p == rk or p not in self.tr:
                w = self.world[k]
            else:
                w = resolve(p) @ self.local[k]
            rest[k] = w
            return w

        for k in bone_set:
            resolve(k)
        return rest

    def _make_armature(self, name, rk, bone_set, rest):
        arm = bpy.data.armatures.new(name + "_Armature")
        obj = bpy.data.objects.new(name, arm)
        self.col.objects.link(obj)
        self.root_objects.append(obj)
        root_b = self._b(self.world[rk])
        root_b_inv = safe_inv(root_b)
        obj.matrix_world = to_mu(root_b)
        try:
            arm.display_type = "STICK"
        except Exception:
            pass
        obj.show_in_front = True

        # bone frames in armature space (Blender coords)
        frames = {}
        for k in bone_set:
            mb = root_b_inv @ self._b(rest[k])
            r = ortho(mb[:3, :3])
            frames[k] = (r, mb[:3, 3].copy())

        axes = self._choose_axes(bone_set, frames)
        self._axes.update(axes)

        view_layer = bpy.context.view_layer
        view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        ebs = arm.edit_bones
        names = {}
        used = set()
        for k in bone_set:
            n = self.tname(k)
            base = n
            i = 1
            while n in used:
                n = "%s.%03d" % (base, i)
                i += 1
            used.add(n)
            names[k] = n
        for k in bone_set:
            eb = ebs.new(names[k])
            eb.head = (0, 0, 0)
            eb.tail = (0, 1, 0)
        for k in bone_set:
            p = self.parent.get(k)
            if p in bone_set:
                ebs[names[k]].parent = ebs[names[p]]
        for k in bone_set:
            r, t = frames[k]
            rr = r @ _axis_correction(axes[k])
            m = np.eye(4)
            m[:3, :3] = rr
            m[:3, 3] = t
            eb = ebs[names[k]]
            eb.matrix = to_mu(m)
            # length
            kids = [c for c in self.children.get(k, []) if c in bone_set]
            L = 0.0
            ydir = rr[:, 1]
            main = self._main_child(k, bone_set)
            for c in ([main] if main is not None else kids):
                d = frames[c][1] - t
                L = max(L, float(np.dot(d, ydir)))
            if L < 1e-3:
                p = self.parent.get(k)
                L = 0.0
                if p in frames:
                    L = float(np.linalg.norm(t - frames[p][1])) * 0.5
                L = min(max(L, 0.02 * self.o.scale), 0.15 * self.o.scale)
            eb.length = L
        bpy.ops.object.mode_set(mode="OBJECT")
        for k in bone_set:
            b = arm.bones.get(names[k])
            if b is not None:
                b["unity_local_position"] = list(self.tr[k][1]["m_LocalPosition"].values())
                b["unity_local_rotation"] = list(self.tr[k][1]["m_LocalRotation"].values())
                b["unity_local_scale"] = list(self.tr[k][1]["m_LocalScale"].values())
                b["unity_bone_axis"] = axes[k]
        self.stats["armatures"] += 1
        self.stats["bones"] += len(bone_set)
        return obj, names

    def _subtree_size(self, k, bone_set, memo):
        if k in memo:
            return memo[k]
        n = 1 + sum(self._subtree_size(c, bone_set, memo) for c in self.children.get(k, []) if c in bone_set)
        memo[k] = n
        return n

    def _main_child(self, k, bone_set):
        """The child that continues the chain (largest sub-hierarchy, then furthest away)."""
        if not hasattr(self, "_st_memo"):
            self._st_memo = {}
        kids = [c for c in self.children.get(k, []) if c in bone_set]
        if not kids:
            return None
        return max(kids, key=lambda c: self._subtree_size(c, bone_set, self._st_memo))

    def _choose_axes(self, bone_set, frames):
        """Local axis per bone that becomes the Blender bone's Y (direction) axis."""
        if self.o.bone_axis != "AUTO":
            return {k: self.o.bone_axis for k in bone_set}
        axes = {}
        for k in bone_set:
            c = self._main_child(k, bone_set)
            if c is None:
                continue
            r, t = frames[k]
            d = frames[c][1] - t
            if np.linalg.norm(d) < 1e-5:
                continue
            loc = r.T @ d
            i = int(np.argmax(np.abs(loc)))
            axes[k] = ("-" if loc[i] < 0 else "") + "XYZ"[i]

        def inherit(k):
            if k in axes:
                return axes[k]
            p = self.parent.get(k)
            if p in bone_set:
                # express the parent's bone direction in this bone's local frame
                pa = inherit(p)
                pr = frames[p][0] @ _axis_correction(pa)[:, 1]
                loc = frames[k][0].T @ pr
                i = int(np.argmax(np.abs(loc)))
                axes[k] = ("-" if loc[i] < 0 else "") + "XYZ"[i]
            else:
                axes[k] = "Y"
            return axes[k]

        for k in bone_set:
            inherit(k)
        return axes

    # ---------------- meshes ----------------

    def _decode_mesh(self, mo):
        m = mo.read()
        return md.decode_mesh(m, mo.file.unity_version, mo.file.read_resource)

    def _make_skinned(self, r, d, tk, bones, rest, bone_names, arm_obj, container, rk):
        mo = self.env.resolve(r.file, d.get("m_Mesh"))
        if mo is None:
            self.warn("%s: mesh reference could not be resolved" % self.tname(tk))
            return
        dm = self._decode_mesh(mo)
        if dm.positions is None:
            self.warn("%s: mesh has no vertex positions" % dm.name)
            return
        mw = self.world[tk]
        # Bring bind pose into agreement with the armature rest pose (linear blend skinning).
        if dm.bone_indices is not None and rest and dm.bindposes:
            self._rebind(dm, mw, bones, rest)
        mats = [self.env.resolve(r.file, p) for p in d.get("m_Materials", [])]
        obj = self._mesh_object(dm, self.tname(tk), mats)
        if obj is None:
            return
        # vertex groups
        if dm.bone_indices is not None and bone_names:
            vg_names = []
            for bk in bones:
                vg_names.append(bone_names.get(bk) if bk is not None else None)
            self._assign_weights(obj, dm, vg_names)
        # blend shape weights from renderer
        bsw = d.get("m_BlendShapeWeights") or []
        if obj.data.shape_keys:
            kb = obj.data.shape_keys.key_blocks
            for i, w in enumerate(bsw):
                if i + 1 < len(kb):
                    kb[i + 1].value = max(0.0, min(1.0, w / 100.0))
        self._place(obj, mw, arm_obj, container, rk, bone_names)
        if arm_obj is not None:
            mod = obj.modifiers.new("Armature", "ARMATURE")
            mod.object = arm_obj
        self._finish_obj(obj, tk, r)

    def _make_static(self, r, d, tk, arm_obj, container, rk, bone_names):
        if (r.file.name, r.path_id) in self.lod_skip:
            self.stats["lod_skipped"] = self.stats.get("lod_skipped", 0) + 1
            return
        mf = self.comps_of(tk, "MeshFilter")
        if not mf:
            return
        mptr = mf[0].read().get("m_Mesh") or {}
        mo = self.env.resolve(mf[0].file, mptr)
        mats = [self.env.resolve(r.file, p) for p in d.get("m_Materials", [])]
        mat_key = tuple((m.file.name, m.path_id) if m is not None else None for m in mats)
        if self.is_scene and self.o.fx_volumes == "SKIP" and self._is_fx(mats):
            return
        name = self.tname(tk)
        mw = self.world[tk]
        sbi = d.get("m_StaticBatchInfo") or {}
        if is_singular(mw) and not sbi.get("subMeshCount", 0):
            self.stats["zero_scale_skipped"] = self.stats.get("zero_scale_skipped", 0) + 1
            return
        me = None
        if mo is None:
            ext = self._external_name(mf[0].file, mptr)
            if ext and "unity default resources" in ext.lower() and mptr.get("m_PathID") in BUILTIN_MESHES:
                key = ("builtin", mptr["m_PathID"], mat_key)
                me = self.mesh_cache.get(key)
                if me is None:
                    dm = builtin_mesh(mptr["m_PathID"])
                    me = self._mesh_data(dm, mats)
                    self.mesh_cache[key] = me
            else:
                self.stats["missing_meshes"] = self.stats.get("missing_meshes", 0) + 1
                return
        elif sbi.get("subMeshCount", 0) > 0:
            # Static batching: geometry lives (in world space) inside a combined mesh.
            full = self._decoded(mo)
            if full.positions is None:
                return
            root = self.env.resolve(r.file, d.get("m_StaticBatchRoot"))
            batch_w = self.world.get((root.file.name, root.path_id)) if root is not None else None
            if is_singular(mw):
                mw = np.eye(4)
            dm = slice_static_batch(full, mo.read().get("m_SubMeshes", []), sbi["firstSubMesh"],
                                    sbi["subMeshCount"], mw, batch_w)
            if dm is None:
                return
            me = self._mesh_data(dm, mats)
            self.stats["static_batched"] = self.stats.get("static_batched", 0) + 1
        else:
            key = ((mo.file.name, mo.path_id), mat_key)
            me = self.mesh_cache.get(key)
            if me is None:
                dm = self._decoded(mo)
                if dm.positions is None:
                    return
                me = self._mesh_data(dm, mats)
                self.mesh_cache[key] = me
            else:
                self.stats["instances"] = self.stats.get("instances", 0) + 1
        if me is None:
            return
        obj = bpy.data.objects.new(name, me)
        if self.is_scene and self.o.fx_volumes != "VISIBLE" and self._is_fx(mats):
            self._fx_collection().objects.link(obj)
            self.stats["fx_volumes"] = self.stats.get("fx_volumes", 0) + 1
        else:
            self.col.objects.link(obj)
        self.root_objects.append(obj)
        self._place(obj, mw, arm_obj, container, rk, bone_names)
        if not self._finish_obj(obj, tk, r):
            return
        if not d.get("m_Enabled", True):
            obj.hide_render = True
            try:
                obj.hide_set(True)
            except Exception:
                pass
            obj["unity_renderer_disabled"] = True

    FX_KEYS = ("glow", "andys", "shaft", "particle", "fog", "flame", "additive", "fullscreen", "outline")

    def _is_fx(self, mats):
        """True when every material is an atmospheric/VFX shader (glow volume, light shaft, particle)."""
        names = []
        for m in mats:
            if m is None:
                continue
            try:
                so = self.env.resolve(m.file, m.read().get("m_Shader"))
                names.append(self.shader_info(so)[0].lower())
            except Exception:
                names.append("")
        return bool(names) and all(any(k in n for k in self.FX_KEYS) for n in names)

    def _fx_collection(self):
        c = getattr(self, "_fx_col", None)
        if c is None:
            c = bpy.data.collections.new(self.source_name + " FX volumes")
            self.collection.children.link(c)
            if self.o.fx_volumes == "HIDDEN":
                c.hide_render = True
                try:
                    lc = bpy.context.view_layer.layer_collection
                    stack = [lc]
                    while stack:
                        x = stack.pop()
                        if x.collection == c:
                            x.hide_viewport = True
                            break
                        stack.extend(x.children)
                except Exception:
                    pass
            self._fx_col = c
        return c

    def _decoded(self, mo):
        key = (mo.file.name, mo.path_id)
        dm = self.decoded_cache.get(key)
        if dm is None:
            dm = self._decode_mesh(mo)
            self.decoded_cache[key] = dm
        return dm

    def _external_name(self, sf, pptr):
        fid = (pptr or {}).get("m_FileID", 0)
        if fid and fid - 1 < len(sf.externals):
            return sf.externals[fid - 1]
        return None

    def _finish_obj(self, obj, tk, r):
        """Returns False when the object was dropped (inactive and import_inactive is off)."""
        obj["unity_path_id"] = str(r.path_id)
        obj["unity_file"] = r.file.name
        if not self.go_active(tk):
            if not self.o.import_inactive:
                if obj in self.root_objects:
                    self.root_objects.remove(obj)
                bpy.data.objects.remove(obj)
                return False
            try:
                obj.hide_set(True)
            except Exception:
                obj.hide_viewport = True
            obj.hide_render = True
            obj["unity_inactive"] = True
        self.obj_of_tr.setdefault(tk, []).append(obj)
        return True

    def _place(self, obj, mw, arm_obj, container, rk, bone_names):
        mb = self._b(mw)
        if container is not None:
            obj.parent = container
            cb = self._b(self.world[rk])
            obj.matrix_parent_inverse = mathutils.Matrix.Identity(4)
            obj.matrix_basis = to_mu(safe_inv(cb) @ mb)
        else:
            obj.matrix_basis = to_mu(mb)

    def _rebind(self, dm, mw, bones, rest):
        mw_inv = safe_inv(mw)
        corr = []
        need = False
        for j, bk in enumerate(bones):
            if j >= len(dm.bindposes) or bk is None or bk not in rest:
                corr.append(np.eye(4))
                continue
            c = mw_inv @ rest[bk] @ dm.bindposes[j]
            corr.append(c)
            if np.abs(c - np.eye(4)).max() > 1e-4:
                need = True
        if not need:
            return
        corr = np.array(corr)
        bi = np.clip(dm.bone_indices, 0, len(corr) - 1)
        bw = dm.bone_weights
        p = np.concatenate([dm.positions.astype(np.float64), np.ones((len(dm.positions), 1))], 1)
        acc = np.zeros((len(p), 4))
        nacc = np.zeros((len(p), 3)) if dm.normals is not None else None
        for k in range(bi.shape[1]):
            m = corr[bi[:, k]]  # (n,4,4)
            acc += bw[:, k:k + 1] * np.einsum("nij,nj->ni", m, p)
            if nacc is not None:
                nacc += bw[:, k:k + 1] * np.einsum("nij,nj->ni", m[:, :3, :3], dm.normals)
        dm.positions = acc[:, :3].astype(np.float32)
        if nacc is not None:
            ln = np.linalg.norm(nacc, axis=1, keepdims=True)
            dm.normals = (nacc / np.maximum(ln, 1e-8)).astype(np.float32)
        self.report("  re-bound %s to the shared skeleton rest pose" % dm.name)

    def _mesh_object(self, dm, obj_name, mats):
        me = self._mesh_data(dm, mats)
        if me is None:
            return None
        obj = bpy.data.objects.new(obj_name, me)
        self.col.objects.link(obj)
        self.root_objects.append(obj)
        # blend shapes
        if self.o.import_blendshapes and dm.blendshapes:
            pos, weld_src = self._last_pos, self._weld_src
            obj.shape_key_add(name="Basis", from_mix=False)
            for name, frames in dm.blendshapes:
                for fi, (w, dp, dn) in enumerate(frames):
                    kname = name if len(frames) == 1 else "%s_%g" % (name, w)
                    kb = obj.shape_key_add(name=kname, from_mix=False)
                    co = (pos + (dp @ C3.T) * self.o.scale)[weld_src]
                    if self._vert_offsets is not None:
                        co = co + self._vert_offsets
                    kb.data.foreach_set("co", co.astype(np.float32).ravel())
                    kb.slider_max = 1.0
                    self.stats["shape_keys"] += 1
        return obj

    def _mesh_data(self, dm, mats):
        o = self.o
        pos = dm.positions @ C3.T * o.scale
        nv = len(pos)
        tris_all = []
        mat_idx = []
        for si, t in enumerate(dm.submeshes):
            if len(t):
                tris_all.append(t)
                mat_idx.append(np.full(len(t), si, np.int32))
        if not tris_all:
            self.warn("%s: no triangles" % dm.name)
            return None
        tris = np.concatenate(tris_all)
        mat_idx = np.concatenate(mat_idx)
        valid = (tris >= 0).all(1) & (tris < nv).all(1)
        tris, mat_idx = tris[valid], mat_idx[valid]
        tris = tris[:, [0, 2, 1]]  # flip winding (handedness change)

        # welding: map identical vertices (position + skin) together
        if o.weld_vertices:
            key = [pos.astype(np.float32)]
            if dm.bone_indices is not None:
                key.append(dm.bone_indices.astype(np.float32))
                key.append(np.round(dm.bone_weights, 4).astype(np.float32))
            for _, frames in dm.blendshapes:
                for w, dp, dn in frames:
                    key.append(dp.astype(np.float32))
            kk = np.ascontiguousarray(np.concatenate(key, 1))
            kv = kk.view(np.dtype((np.void, kk.dtype.itemsize * kk.shape[1]))).ravel()
            _, first, remap = np.unique(kv, return_index=True, return_inverse=True)
            remap = remap.ravel()
            order = np.argsort(first)
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            weld_map = rank[remap]           # original vertex -> welded index
            weld_src = first[order]          # welded index -> original vertex
        else:
            weld_map = np.arange(nv)
            weld_src = np.arange(nv)

        # drop degenerate faces created by welding
        ft = weld_map[tris]
        ok = (ft[:, 0] != ft[:, 1]) & (ft[:, 1] != ft[:, 2]) & (ft[:, 0] != ft[:, 2])
        tris, ft, mat_idx = tris[ok], ft[ok], mat_idx[ok]

        # Double-sided cloth/hair: two coincident layers with opposite winding.  Unity resolves
        # them with back-face culling; in Blender they z-fight, so the back layer gets its own
        # vertices, nudged 0.5 mm along its normal.
        wpos = pos[weld_src]
        offsets = None
        if o.weld_vertices and len(ft):
            sk = np.sort(ft, axis=1)
            _, inv_f, cnt = np.unique(sk, axis=0, return_inverse=True, return_counts=True)
            inv_f = inv_f.ravel()
            dup = cnt[inv_f] > 1
            if dup.any():
                fn = np.cross(wpos[ft[:, 1]] - wpos[ft[:, 0]], wpos[ft[:, 2]] - wpos[ft[:, 0]])
                first = {}
                back = np.zeros(len(ft), bool)
                for fi in np.nonzero(dup)[0]:
                    g = inv_f[fi]
                    if g not in first:
                        first[g] = fi
                    elif float(np.dot(fn[fi], fn[first[g]])) < 0:
                        back[fi] = True
                if back.any():
                    eps = 0.0005 * o.scale
                    bv = np.unique(ft[back])
                    newidx = np.arange(len(bv)) + len(wpos)
                    remap_b = dict(zip(bv.tolist(), newidx.tolist()))
                    nb = np.zeros((len(bv), 3))
                    pos_of = {v: i for i, v in enumerate(bv.tolist())}
                    for fi in np.nonzero(back)[0]:
                        n = fn[fi]
                        ln = np.linalg.norm(n)
                        if ln > 0:
                            for v in ft[fi]:
                                nb[pos_of[int(v)]] += n / ln
                    nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-9)
                    offsets = np.zeros((len(wpos) + len(bv), 3), np.float32)
                    offsets[len(wpos):] = nb * eps
                    weld_src = np.concatenate([weld_src, weld_src[bv]])
                    wpos = np.concatenate([wpos, wpos[bv]]) + offsets
                    ftb = ft[back]
                    ft[back] = np.vectorize(remap_b.get)(ftb)
                    self.stats["double_sided_faces"] = self.stats.get("double_sided_faces", 0) + int(back.sum())
        self._vert_offsets = offsets

        me = bpy.data.meshes.new(dm.name)
        nwv = len(wpos)
        nf = len(ft)
        me.vertices.add(nwv)
        me.vertices.foreach_set("co", wpos.astype(np.float32).ravel())
        me.loops.add(nf * 3)
        me.loops.foreach_set("vertex_index", ft.ravel().astype(np.int32))
        me.polygons.add(nf)
        me.polygons.foreach_set("loop_start", (np.arange(nf, dtype=np.int32) * 3))
        try:
            me.polygons.foreach_set("loop_total", np.full(nf, 3, np.int32))
        except Exception:
            pass
        me.polygons.foreach_set("material_index", mat_idx.astype(np.int32))
        me.update(calc_edges=True)
        loop_src = tris.ravel()  # original vertex for each loop

        for i, uv in dm.uvs:
            layer = me.uv_layers.new(name="UV%d" % i)
            if layer is not None:
                layer.data.foreach_set("uv", uv[loop_src].astype(np.float32).ravel())
        if dm.colors is not None:
            try:
                ca = me.color_attributes.new("Color", "FLOAT_COLOR", "CORNER")
                c = np.ones((len(loop_src), 4), np.float32)
                cc = dm.colors[loop_src]
                c[:, :cc.shape[1]] = cc[:, :4]
                ca.data.foreach_set("color", c.ravel())
            except Exception:
                pass
        me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
        if dm.normals is not None:
            ln = (dm.normals @ C3.T)[loop_src]
            ln /= np.maximum(np.linalg.norm(ln, axis=1, keepdims=True), 1e-8)
            if hasattr(me, "use_auto_smooth"):
                me.use_auto_smooth = True
            try:
                me.normals_split_custom_set(ln.astype(np.float32).tolist())
            except Exception as e:
                self.warn("custom normals failed on %s: %s" % (dm.name, e))
        me.validate(clean_customdata=False)
        me.update()

        if self.o.import_materials:
            for mo in mats:
                mat = self.material(mo) if mo is not None else None
                me.materials.append(mat)
        self._weld_src = weld_src
        self._last_pos = pos
        self.stats["meshes"] += 1
        return me

    def _assign_weights(self, obj, dm, vg_names):
        src = self._weld_src
        bi = dm.bone_indices[src]
        bw = dm.bone_weights[src]
        groups = {}
        for j, n in enumerate(vg_names):
            if n and n not in groups:
                groups[n] = obj.vertex_groups.new(name=n)
        nb = len(vg_names)
        for k in range(bi.shape[1]):
            col_i = bi[:, k]
            col_w = bw[:, k]
            mask = (col_w > 0) & (col_i >= 0) & (col_i < nb)
            vidx = np.nonzero(mask)[0]
            for b in np.unique(col_i[mask]):
                n = vg_names[b]
                if not n:
                    continue
                g = groups[n]
                sel = vidx[col_i[vidx] == b]
                ws = col_w[sel]
                # group by identical weights to minimise API calls
                uw, inv = np.unique(ws, return_inverse=True)
                for ui, wv in enumerate(uw):
                    g.add(sel[inv == ui].tolist(), float(wv), "ADD")

    # ---------------- textures ----------------

    def _prepare_texture_usage(self):
        for o in self.env.objects():
            if o.type_name != "Material":
                continue
            d = o.read()
            for slot, te in d.get("m_SavedProperties", {}).get("m_TexEnvs", []):
                if slot in NORMAL_SLOTS or "bump" in slot.lower() or "normal" in slot.lower():
                    t = self.env.resolve(o.file, te.get("m_Texture"))
                    if t is not None:
                        self.normal_textures.add((t.file.name, t.path_id))

    def _texdir(self):
        d = self.o.texture_dir
        if d:
            d = bpy.path.abspath(d)
        else:
            base = self.env.search_dirs[0] if self.env.search_dirs else tempfile.gettempdir()
            d = os.path.join(base, os.path.splitext(self.source_name)[0] + "_textures")
        try:
            os.makedirs(d, exist_ok=True)
            test = os.path.join(d, ".write_test")
            with open(test, "w") as f:
                f.write("x")
            os.remove(test)
        except Exception:
            d = os.path.join(tempfile.gettempdir(), os.path.splitext(self.source_name)[0] + "_textures")
            os.makedirs(d, exist_ok=True)
        self._texdir_cached = d
        return d

    def image(self, to):
        if to.type_name != "Texture2D":
            return None  # 3D textures / cubemaps have no Blender image-node equivalent
        key = (to.file.name, to.path_id)
        if key in self.images:
            return self.images[key]
        img = None
        try:
            img = self._load_image(to, key in self.normal_textures)
        except Exception as e:
            self.warn("texture %s: %s" % (to.file.peek_name(to) or to.path_id, e))
        self.images[key] = img
        return img

    def _tex_filename(self, to, d):
        name = safe_name(d.get("m_Name"), "Texture_%d" % to.path_id)
        if not hasattr(self, "_tex_names"):
            self._tex_names = {}
            for o in self.env.objects():
                if o.type_name == "Texture2D":
                    n = o.file.peek_name(o) or ""
                    self._tex_names.setdefault(n.lower(), set()).add((o.file.name, o.path_id))
        if len(self._tex_names.get(name.lower(), ())) > 1:
            name = "%s__%d" % (name, abs(to.path_id) % 1000000)
        return name

    def _texture_file(self, to, is_normal):
        """Decode one texture to disk (thread safe, no bpy). Returns (path, name, dict)."""
        d = to.read()
        name = self._tex_filename(to, d)
        w, h, fmt = d["m_Width"], d["m_Height"], d["m_TextureFormat"]
        hdr = fmt in td.HDR_FORMATS
        texdir = getattr(self, "_texdir_cached", None) or self._texdir()
        path = os.path.join(texdir, name + (".hdr" if hdr else ".png"))
        if not (self.o.reuse_textures and os.path.isfile(path)):
            if not td.is_supported(fmt):
                raise NotImplementedError("unsupported format %s" % td.FORMATS.get(fmt, fmt))
            size = td.mip0_size(fmt, w, h)
            sd = d.get("m_StreamData") or {}
            if sd.get("path") and sd.get("size"):
                raw = to.file.read_resource(sd["path"], sd["offset"], max(size, 0))
            else:
                raw = d.get("image data") or b""
            if len(raw) < size:
                raise ValueError("texture data truncated (%d < %d)" % (len(raw), size))
            img = td.decode(fmt, raw, w, h)
            if is_normal and img.dtype == np.uint8:
                img = _fix_normal(img, fmt)
            tmp = path + ".part"
            if hdr:
                td.write_hdr(tmp, img)
            else:
                td.write_png(tmp, img, self.o.png_compression)
            os.replace(tmp, path)
        return path, name, d

    def _prefetch_textures(self, roots):
        """Decode every texture the imported renderers need, in parallel threads."""
        mats = set()
        for rends in roots.values():
            for r, d, tk in rends:
                if (r.file.name, r.path_id) in self.lod_skip:
                    continue
                for p in d.get("m_Materials", []):
                    m = self.env.resolve(r.file, p)
                    if m is not None:
                        mats.add(m)
        texs = {}
        for m in mats:
            try:
                for slot, te in m.read().get("m_SavedProperties", {}).get("m_TexEnvs", []):
                    t = self.env.resolve(m.file, te.get("m_Texture"))
                    if t is not None and t.type_name == "Texture2D":
                        texs[(t.file.name, t.path_id)] = t
            except Exception:
                pass
        if not texs:
            return
        self._texdir()
        for t in texs.values():
            self._tex_filename(t, {"m_Name": t.file.peek_name(t)})
            break
        import concurrent.futures as cf
        workers = self.o.threads or max(1, min(8, (os.cpu_count() or 2)))
        t0 = time.time()
        self._prefetched = {}

        def job(item):
            key, t = item
            try:
                return key, self._texture_file(t, key in self.normal_textures), None
            except Exception as e:
                return key, None, e

        with cf.ThreadPoolExecutor(workers) as ex:
            for key, res, err in ex.map(job, list(texs.items())):
                if err is not None:
                    self.warn("texture %s: %s" % (texs[key].file.peek_name(texs[key]) or key[1], err))
                    self.images[key] = None
                else:
                    self._prefetched[key] = res
        self.report("  decoded %d textures in %.1fs (%d threads)" % (len(texs), time.time() - t0, workers))

    def _load_image(self, to, is_normal):
        pre = getattr(self, "_prefetched", {}).get((to.file.name, to.path_id))
        path, name, d = pre if pre else self._texture_file(to, is_normal)
        fmt = d["m_TextureFormat"]
        hdr = fmt in td.HDR_FORMATS
        bimg = bpy.data.images.load(path, check_existing=True)
        bimg.name = name
        if hdr:
            _set_colorspace(bimg, "linear")
        elif is_normal or d.get("m_ColorSpace", 1) == 0:
            _set_colorspace(bimg, "data")
        else:
            _set_colorspace(bimg, "srgb")
        if self.o.pack_images:
            try:
                bimg.pack()
            except Exception:
                pass
        bimg["unity_format"] = td.FORMATS.get(fmt, str(fmt))
        bimg["unity_path_id"] = str(to.path_id)
        try:
            bimg.alpha_mode = "CHANNEL_PACKED"
        except Exception:
            pass
        self.stats["textures"] += 1
        return bimg

    # ---------------- shaders ----------------

    def shader_info(self, so):
        if so is None:
            return "", []
        key = (so.file.name, so.path_id)
        if key in self.shader_names:
            return self.shader_names[key]
        cull = None
        try:
            d = so.read()
            pf = d.get("m_ParsedForm") or {}
            nm = pf.get("m_Name") or d.get("m_Name") or ""
            props = (pf.get("m_PropInfo") or {}).get("m_Props") or []
            try:
                st = pf["m_SubShaders"][0]["m_Passes"][0]["m_State"]
                cull = int(st["culling"]["val"])  # 0 off, 1 front, 2 back
            except Exception:
                cull = None
        except Exception:
            nm, props = "", []
        self.shader_cull[key] = cull
        self.shader_names[key] = (nm, props)
        return nm, props

    def _write_shader_text(self):
        lines = ["Unity shaders found in %s" % self.source_name, ""]
        ptypes = {0: "Color", 1: "Vector", 2: "Float", 3: "Range", 4: "Texture", 5: "Int"}
        for o in self.env.objects():
            if o.type_name != "Shader":
                continue
            nm, props = self.shader_info(o)
            lines.append("Shader \"%s\"  (path id %s)" % (nm, o.path_id))
            for p in props:
                dv = [p.get("m_DefValue[%d]" % i, 0) for i in range(4)]
                lines.append("    %-28s %-8s \"%s\"  default=%s" % (
                    p.get("m_Name"), ptypes.get(p.get("m_Type"), p.get("m_Type")),
                    p.get("m_Description", ""), dv if p.get("m_Type") in (0, 1) else dv[0]))
            lines.append("")
        lines.append("Materials:")
        for o in self.env.objects():
            if o.type_name != "Material":
                continue
            d = o.read()
            so = self.env.resolve(o.file, d.get("m_Shader"))
            nm, _ = self.shader_info(so)
            lines.append("  %s -> %s   keywords: %s" % (d.get("m_Name"), nm or "?", d.get("m_ShaderKeywords", "")))
        txt = bpy.data.texts.new(os.path.splitext(self.source_name)[0] + "_shaders.txt")
        txt.write("\n".join(lines))

    # ---------------- materials ----------------

    def material(self, mo):
        key = (mo.file.name, mo.path_id)
        if key in self.materials:
            return self.materials[key]
        d = mo.read()
        name = safe_name(d.get("m_Name"), "Material")
        mat = bpy.data.materials.new(name)
        self.materials[key] = mat
        self.stats["materials"] += 1
        try:
            MaterialBuilder(self, mo, d, mat).build()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.warn("material %s: %s" % (name, e))
        return mat


# --------------------------------------------------------------------------
# Static batching / built-in meshes
# --------------------------------------------------------------------------

def slice_static_batch(full, submeshes, first, count, world, batch_root_world=None):
    """Cut one renderer's sub-meshes out of a Unity 'Combined Mesh' and move them
    from world (or batch-root) space back into the renderer's local space."""
    sel = submeshes[first:first + count]
    if not sel:
        return None
    v0 = min(sm["firstVertex"] for sm in sel)
    v1 = max(sm["firstVertex"] + sm["vertexCount"] for sm in sel)
    out = md.DecodedMesh()
    out.name = full.name
    n = v1 - v0
    out.vertex_count = n
    to_local = safe_inv(world)
    if batch_root_world is not None:
        to_local = to_local @ batch_root_world
    p = full.positions[v0:v1].astype(np.float64)
    out.positions = (p @ to_local[:3, :3].T + to_local[:3, 3]).astype(np.float32)
    if full.normals is not None:
        # normals: inverse-transpose of to_local
        nm = safe_inv(to_local[:3, :3]).T
        nn = full.normals[v0:v1] @ nm.T
        out.normals = (nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-8)).astype(np.float32)
    if full.colors is not None:
        out.colors = full.colors[v0:v1]
    out.uvs = [(i, uv[v0:v1]) for i, uv in full.uvs]
    tri_all = full.submeshes
    for k in range(first, first + count):
        t = tri_all[k] if k < len(tri_all) else np.zeros((0, 3), np.int64)
        out.submeshes.append(t - v0)
    return out


BUILTIN_MESHES = {10202: "Cube", 10206: "Cylinder", 10207: "Sphere", 10208: "Capsule",
                  10209: "Plane", 10210: "Quad"}


def _orient(pos, nrm, tris):
    """Make triangle winding Unity-style (clockwise seen from the normal side)."""
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    cr = np.cross(b - a, c - a)
    ref = nrm[tris].sum(1)
    flip = (cr * ref).sum(1) > 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def _grid(nu, nv):
    q = []
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            b, c, d = a + 1, a + nu + 1, a + nu + 2
            q += [(a, c, b), (b, c, d)]
    return np.array(q, np.int64)


def builtin_mesh(pid):
    """Recreate Unity's built-in primitive meshes (unity default resources)."""
    kind = BUILTIN_MESHES[pid]
    P, N, U, T = [], [], [], []

    def add(pos, nrm, uv, tris):
        base = sum(len(x) for x in P)
        P.append(np.asarray(pos, np.float32))
        N.append(np.asarray(nrm, np.float32))
        U.append(np.asarray(uv, np.float32))
        T.append(np.asarray(tris, np.int64) + base)

    def sphere_part(r, y0, lat0, lat1, nu=24, nv=16):
        th = np.linspace(lat0, lat1, nv + 1)
        ph = np.linspace(0, 2 * np.pi, nu + 1)
        tt, pp = np.meshgrid(th, ph, indexing="ij")
        nrm = np.stack([np.sin(tt) * np.cos(pp), np.cos(tt), np.sin(tt) * np.sin(pp)], -1).reshape(-1, 3)
        pos = nrm * r + np.array([0, y0, 0])
        uv = np.stack([pp / (2 * np.pi), 1 - tt / np.pi], -1).reshape(-1, 2)
        add(pos, nrm, uv, _grid(nu, nv))

    if kind in ("Quad", "Plane"):
        n = 1 if kind == "Quad" else 10
        size = 1.0 if kind == "Quad" else 10.0
        g = np.linspace(-size / 2, size / 2, n + 1)
        yy, xx = np.meshgrid(g, g, indexing="ij")
        if kind == "Quad":
            pos = np.stack([xx, yy, np.zeros_like(xx)], -1).reshape(-1, 3)
            nrm = np.tile([0, 0, -1.0], (len(pos), 1))
            uv = np.stack([(xx + 0.5), (yy + 0.5)], -1).reshape(-1, 2)
        else:
            pos = np.stack([-xx, np.zeros_like(xx), -yy], -1).reshape(-1, 3)
            nrm = np.tile([0, 1.0, 0], (len(pos), 1))
            uv = np.stack([(xx + 5) / 10, (yy + 5) / 10], -1).reshape(-1, 2)
        add(pos, nrm, uv, _grid(n, n))
    elif kind == "Cube":
        for ax in range(3):
            for sgn in (1, -1):
                nrm = np.zeros(3)
                nrm[ax] = sgn
                u = np.zeros(3)
                v = np.zeros(3)
                u[(ax + 1) % 3] = 1
                v[(ax + 2) % 3] = 1
                c = nrm * 0.5
                pos = [c - u / 2 - v / 2, c + u / 2 - v / 2, c - u / 2 + v / 2, c + u / 2 + v / 2]
                add(pos, [nrm] * 4, [(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 2, 1), (1, 2, 3)])
    elif kind == "Sphere":
        sphere_part(0.5, 0, 0, np.pi)
    elif kind in ("Cylinder", "Capsule"):
        nu = 24
        ph = np.linspace(0, 2 * np.pi, nu + 1)
        h = 1.0 if kind == "Cylinder" else 0.5
        nrm = np.stack([np.cos(ph), np.zeros_like(ph), np.sin(ph)], -1)
        pos = np.concatenate([nrm * 0.5 + [0, -h, 0], nrm * 0.5 + [0, h, 0]])
        uv = np.concatenate([np.stack([ph / (2 * np.pi), np.zeros_like(ph)], -1),
                             np.stack([ph / (2 * np.pi), np.ones_like(ph)], -1)])
        add(pos, np.concatenate([nrm, nrm]), uv, _grid(nu, 1))
        if kind == "Cylinder":
            for y, sgn in ((h, 1), (-h, -1)):
                rim = np.stack([np.cos(ph[:-1]) * 0.5, np.full(nu, y), np.sin(ph[:-1]) * 0.5], -1)
                pos = np.concatenate([[[0, y, 0]], rim])
                uv = np.concatenate([[[0.5, 0.5]], rim[:, [0, 2]] + 0.5])
                tris = [(0, 1 + i, 1 + (i + 1) % nu) for i in range(nu)]
                add(pos, [[0, sgn, 0]] * (nu + 1), uv, tris)
        else:
            sphere_part(0.5, h, 0, np.pi / 2, nu, 8)
            sphere_part(0.5, -h, np.pi / 2, np.pi, nu, 8)
    dm = md.DecodedMesh()
    dm.name = "Unity_" + kind
    pos = np.concatenate(P)
    nrm = np.concatenate(N)
    tris = _orient(pos, nrm, np.concatenate(T))
    dm.positions, dm.normals = pos, nrm
    dm.uvs = [(0, np.concatenate(U))]
    dm.submeshes = [tris]
    dm.vertex_count = len(pos)
    return dm


def _axis_correction(axis):
    """3x3 matrix A so that (R @ A)'s Y column equals the chosen local axis of R."""
    sign = -1.0 if axis.startswith("-") else 1.0
    a = axis.strip("-")
    e = {"X": np.array([1.0, 0, 0]), "Y": np.array([0, 1.0, 0]), "Z": np.array([0, 0, 1.0])}
    y = e[a] * sign
    z = e["Z"] if a != "Z" else e["X"]
    x = np.cross(y, z)
    return np.stack([x, y, z], 1)


def _fix_normal(img, fmt):
    """Convert Unity packed normal maps (DXT5nm 'AG' / BC5 'RG') to regular RGB normals."""
    r = img[..., 0]
    a = img[..., 3]
    if fmt == 27:  # BC5
        x = img[..., 0].astype(np.float32) / 127.5 - 1
        y = img[..., 1].astype(np.float32) / 127.5 - 1
    elif r.mean() > 250 and r.std() < 3 and a.std() > 0.5 or (r.mean() > 250 and fmt in (12, 25)):
        x = a.astype(np.float32) / 127.5 - 1
        y = img[..., 1].astype(np.float32) / 127.5 - 1
    else:
        return img
    z = np.sqrt(np.clip(1 - x * x - y * y, 0, 1))
    out = np.empty_like(img)
    out[..., 0] = np.clip((x + 1) * 127.5 + 0.5, 0, 255)
    out[..., 1] = np.clip((y + 1) * 127.5 + 0.5, 0, 255)
    out[..., 2] = np.clip((z + 1) * 127.5 + 0.5, 0, 255)
    out[..., 3] = 255
    return out


class MaterialBuilder:
    def __init__(self, builder, mo, d, mat):
        self.b = builder
        self.mo = mo
        self.d = d
        self.mat = mat
        sp = d.get("m_SavedProperties", {})
        self.tex = {}
        for slot, te in sp.get("m_TexEnvs", []):
            t = builder.env.resolve(mo.file, te.get("m_Texture"))
            if t is not None:
                self.tex[slot] = (t, te.get("m_Scale", {"x": 1, "y": 1}), te.get("m_Offset", {"x": 0, "y": 0}))
        self.f = dict(sp.get("m_Floats", []))
        self.c = {k: (v["r"], v["g"], v["b"], v["a"]) for k, v in sp.get("m_Colors", [])}
        kw = d.get("m_ShaderKeywords", "")
        self.kw = set(kw.split()) if isinstance(kw, str) else set(kw)
        self.tags = dict(d.get("stringTagMap", []))
        so = builder.env.resolve(mo.file, d.get("m_Shader"))
        self.shader, _ = builder.shader_info(so)
        self.cull = builder.shader_cull.get((so.file.name, so.path_id)) if so is not None else None

    # --- helpers ---
    def color(self, k, default=(1, 1, 1, 1)):
        return self.c.get(k, default)

    def flt(self, k, default=0.0):
        return self.f.get(k, default)

    def tex_node(self, slot, x, y):
        if slot not in self.tex or not self.b.o.import_textures:
            return None
        t, sc, of = self.tex[slot]
        img = self.b.image(t)
        if img is None:
            return None
        n = self.N.new("ShaderNodeTexImage", x, y, slot)
        n.image = img
        n.hide = False
        n.width = 220
        uv_index = int(self.flt("_UVSec", 0)) if slot.startswith("_Detail") else 0
        if (sc["x"], sc["y"]) != (1, 1) or (of["x"], of["y"]) != (0, 0) or uv_index:
            uvn = self.N.new("ShaderNodeUVMap", x - 420, y - 60)
            uvn.uv_map = "UV%d" % uv_index
            mp = self.N.new("ShaderNodeMapping", x - 240, y)
            mp.inputs["Location"].default_value = (of["x"], of["y"], 0)
            mp.inputs["Scale"].default_value = (sc["x"], sc["y"], 1)
            self.N.link(uvn.outputs[0], mp.inputs[0])
            self.N.link(mp.outputs[0], n.inputs[0])
        self.used.add(slot)
        return n

    def build(self):
        mat = self.mat
        self.N = N = Nodes(mat)
        for n in list(N.nodes):
            N.nodes.remove(n)
        self.used = set()
        out = N.new("ShaderNodeOutputMaterial", 900, 300)
        bsdf = N.new("ShaderNodeBsdfPrincipled", 500, 300)
        bsdf.width = 260
        N.link(bsdf.outputs[0], out.inputs[0])
        self.bsdf = bsdf
        self.out = out
        self.force_cutout = False
        self.custom_blend = None

        sh = self.shader.lower()
        if any(k in sh for k in ("fullscreen", "uianimatedoutline", "outline")):
            self.build_invisible()
        elif "multiplydecal" in sh:
            self.build_decal()
        elif any(k in sh for k in ("unlit", "particle", "glow", "skydome", "moon", "flame", "additive", "andysblend", "shaft")):
            self.build_unlit("additive" in sh or "glow" in sh or "shaft" in sh)
        elif "terrain" in sh and ("_MainTex1" in self.tex or "_MainTexR" in self.tex or "_MainTexG" in self.tex):
            self.build_terrain()
        elif ("sireneye" in sh or ("eye" in sh and "_ScleraTex" in self.tex)) and "_IrisColorTex" not in self.tex:
            self.build_eye()
        elif "liseyeshader" in sh or ("eye" in sh and "_IrisColorTex" in self.tex):
            self.build_eye_dawn()
        elif "hair" in sh:
            self.build_hair()
        elif "skin" in sh or "_PropMap" in self.tex:
            self.build_skin()
        else:
            if any(k in sh for k in ("grass", "leaf", "foliage", "bush")):
                self.force_cutout = True
            self.build_standard()
            if "water" in sh:
                _inp(self.bsdf, "Roughness").default_value = 0.05
        try:
            self.add_cry_layer()
        except Exception as e:
            self.b.warn("cry layer on %s: %s" % (self.mat.name, e))
        self.leftovers()
        self.blend_mode()
        if self.cull == 2 and self.b.o.backface_culling:
            self.apply_backface_culling()
        self.custom_props()

    def base_color(self, y=500, alpha_from_tex=True):
        N = self.N
        col = self.color("_Color")
        tn = self.tex_node(self.main_slot(), -700, y)
        base_in = _inp(self.bsdf, "Base Color")
        alpha_sock = None
        if tn is not None:
            if col[:3] != (1, 1, 1):
                _, _, _, o = N.mix(-300, y, "MULTIPLY", 1.0, tn.outputs[0], tuple(col[:3]) + (1,), "_Color tint")
                rgb = o
            else:
                rgb = tn.outputs[0]
            alpha_sock = tn.outputs[1] if alpha_from_tex else None
            if alpha_sock is not None and col[3] != 1:
                alpha_sock = N.math(-300, y - 200, "MULTIPLY", alpha_sock, col[3], "_Color alpha")
        else:
            base_in.default_value = col
            rgb = None
        # occlusion baked into albedo (optional)
        if self.b.o.ao_in_basecolor and rgb is not None:
            for slot in ("_OcclusionMap", "_AOMap"):
                ao = self.tex_node(slot, -700, y - 900)
                if ao is not None:
                    strength = self.flt("_OcclusionStrength", 1.0)
                    _, _, _, o = N.mix(-120, y + 60, "MULTIPLY", strength, rgb, ao.outputs[0], "AO (" + slot + ")")
                    rgb = o
                    break
        if rgb is not None:
            N.link(rgb, base_in)
        return rgb, alpha_sock, tn

    def main_slot(self):
        for k in ("_MainTex", "_BaseMap", "_BaseColorMap", "_Albedo", "_AlbedoMap", "_Diffuse", "_ColorTex"):
            if k in self.tex:
                return k
        return "_MainTex"

    def normal(self, slot=None, y=-300, strength=None):
        if slot is None:
            slot = next((k for k in ("_BumpMap", "_MainNormal", "_NormalMap", "_Normal", "_NormalTex")
                         if k in self.tex), "_BumpMap")
        tn = self.tex_node(slot, -700, y)
        if tn is None:
            return None
        nm = self.N.new("ShaderNodeNormalMap", 100, y)
        nm.inputs[0].default_value = self.flt("_BumpScale", 1.0) if strength is None else strength
        self.N.link(tn.outputs[0], nm.inputs[1])
        self.N.link(nm.outputs[0], _inp(self.bsdf, "Normal"))
        return nm

    def set_specular_color(self, spec_rgb):
        lum = 0.2126 * spec_rgb[0] + 0.7152 * spec_rgb[1] + 0.0722 * spec_rgb[2]
        s = _inp(self.bsdf, "Specular IOR Level", "Specular")
        if s is not None:
            s.default_value = min(1.0, lum / 0.08)

    def build_standard(self):
        N = self.N
        rgb, alpha, main = self.base_color()
        if alpha is not None and self.uses_alpha():
            N.link(alpha, _inp(self.bsdf, "Alpha"))
        smooth_from_albedo = int(self.flt("_SmoothnessTextureChannel", 0)) == 1
        rough_in = _inp(self.bsdf, "Roughness")
        spec_in = _inp(self.bsdf, "Specular IOR Level", "Specular")
        sg = self.tex_node("_SpecGlossMap", -700, 100)
        mg = self.tex_node("_MetallicGlossMap", -700, 100) if sg is None else None
        if sg is not None:
            gscale = self.flt("_GlossMapScale", 1.0)
            src = main.outputs[1] if (smooth_from_albedo and main is not None) else sg.outputs[1]
            sm = N.math(-300, 100, "MULTIPLY", src, gscale, "smoothness")
            N.link(N.math(-120, 100, "SUBTRACT", 1.0, sm, "1 - smoothness"), rough_in)
            # specular colour -> IOR level (F0 / 0.08)
            bw = N.new("ShaderNodeRGBToBW", -300, -60)
            N.link(sg.outputs[0], bw.inputs[0])
            if spec_in is not None:
                N.link(N.math(-120, -60, "MULTIPLY", bw.outputs[0], 12.5, "F0 -> specular", True), spec_in)
        elif mg is not None:
            sep = N.separate(-300, 100, mg.outputs[0])
            N.link(sep[0], _inp(self.bsdf, "Metallic"))
            gscale = self.flt("_GlossMapScale", 1.0)
            src = main.outputs[1] if (smooth_from_albedo and main is not None) else mg.outputs[1]
            sm = N.math(-120, 0, "MULTIPLY", src, gscale, "smoothness")
            N.link(N.math(60, 0, "SUBTRACT", 1.0, sm, "1 - smoothness"), rough_in)
        else:
            gl = self.flt("_Glossiness", 0.5)
            if smooth_from_albedo and main is not None:
                sm = N.math(-300, 100, "MULTIPLY", main.outputs[1], gl, "smoothness")
                N.link(N.math(-120, 100, "SUBTRACT", 1.0, sm), rough_in)
            else:
                rough_in.default_value = 1.0 - gl
            _inp(self.bsdf, "Metallic").default_value = self.flt("_Metallic", 0.0)
            # Specular-workflow shaders (LISStandardSpec, ...): _SpecColor is the reflectance even when a
            # stale _METALLICGLOSSMAP keyword is present. Black = no reflection (eye shadow, lashes).
            spec_wf = "spec" in self.shader.lower() or "_METALLICGLOSSMAP" not in self.kw
            if "_SpecColor" in self.c and spec_wf and "_MetallicGlossMap" not in self.tex:
                self.set_specular_color(self.c["_SpecColor"])
        self.normal()
        self.emission()

    def emission(self):
        N = self.N
        ec = self.color("_EmissionColor", (0, 0, 0, 1))
        em_in = _inp(self.bsdf, "Emission Color", "Emission")
        if em_in is None:
            return
        et = self.tex_node("_EmissionMap", -700, -650) if "_EMISSION" in self.kw else None
        if max(ec[:3]) <= 0 and et is None:
            return
        if et is not None:
            _, _, _, o = N.mix(-300, -650, "MULTIPLY", 1.0, et.outputs[0], tuple(ec[:3]) + (1,), "Emission")
            N.link(o, em_in)
        else:
            em_in.default_value = tuple(ec[:3]) + (1,)
        s = _inp(self.bsdf, "Emission Strength")
        if s is not None:
            s.default_value = self.flt("_EmissionScale", 1.0)

    def build_skin(self):
        N = self.N
        self.base_color(alpha_from_tex=False)
        pm = self.tex_node("_PropMap", -700, 100)
        rough_in = _inp(self.bsdf, "Roughness")
        if pm is not None:
            r, g, bch = N.separate(-300, 100, pm.outputs[0])
            # LiS "Siren" prop map: R = smoothness (glossy lips/forehead), G/B = masks
            N.link(N.math(-120, 120, "SUBTRACT", 1.0, r, "roughness = 1 - R"), rough_in)
        else:
            rough_in.default_value = 0.55
        self.normal()
        # subsurface
        w = _inp(self.bsdf, "Subsurface Weight", "Subsurface")
        if w is not None:
            w.default_value = 0.2 if "simple" not in self.shader.lower() else 0.1
        rad = _inp(self.bsdf, "Subsurface Radius")
        if rad is not None:
            rad.default_value = (1.0, 0.35, 0.2)
        sc = _inp(self.bsdf, "Subsurface Scale")
        if sc is not None:
            sc.default_value = 0.005 * self.b.o.scale
        spec = _inp(self.bsdf, "Specular IOR Level", "Specular")
        if spec is not None:
            spec.default_value = 0.45

    def add_cry_layer(self):
        """Crying layer of Siren/SH_SirenSkinCry (_CryMap R=tears G=wet B=channel A=redness) and
        Custom/LISCharacterCrying (_TearsMap, r=tear g=wet b=redness).  Strengths live in value
        nodes named lis_cry_tears / lis_cry_wet / lis_cry_red, driven by the character's sliders."""
        if "_CryMap" in self.tex:
            mslot, nslot, sv = "_CryMap", "_CryNormalMap", self.color("_CryStrength", (0, 0, 0, 0))
            red_col = self.color("_RedSkinColor", (0.73, 0.3, 0.39, 1))
        elif "_TearsMap" in self.tex:
            mslot, nslot, sv = "_TearsMap", "_TearsMap_N", self.color("_TearsStrength", (0, 0, 0, 0))
            red_col = (0.73, 0.3, 0.39, 1)
        else:
            return
        N = self.N
        base_in = _inp(self.bsdf, "Base Color")
        rough_in = _inp(self.bsdf, "Roughness")
        nrm_in = _inp(self.bsdf, "Normal")
        if base_in is None or rough_in is None:
            return
        x0, y0 = -2400, -1600
        frame = N.new("NodeFrame", x0, y0)
        frame.label = "Crying (CryController: tears / wet / redness)"
        mask = self.tex_node(mslot, x0, y0)
        if mask is None:
            return
        mask.parent = frame
        vals = {}
        for i, (key, lab) in enumerate((("tears", "Tears"), ("wet", "Wet"), ("red", "Redness"))):
            v = N.new("ShaderNodeValue", x0 + 300, y0 - 120 * i - 300, lab)
            v.name = "lis_cry_" + key
            v.outputs[0].default_value = float(sv[i])
            v.parent = frame
            vals[key] = v.outputs[0]
        r, g, b_ = N.separate(x0 + 300, y0, mask.outputs[0])
        a = mask.outputs[1]
        if mslot == "_TearsMap":
            red_mask = b_
        else:
            red_mask = a
        tears = N.math(x0 + 500, y0, "MULTIPLY", r, vals["tears"], "tear amount")
        wet = N.math(x0 + 500, y0 - 150, "MULTIPLY", g, vals["wet"], "wet amount")
        red = N.math(x0 + 500, y0 - 300, "MULTIPLY", red_mask, vals["red"], "red amount")
        gloss = N.math(x0 + 700, y0 - 75, "MAXIMUM", tears, wet, "wet/tear gloss")
        # redness: tint base colour
        if base_in.is_linked:
            src = base_in.links[0].from_socket
            mx, ia, ib, o = N.mix(x0 + 900, y0 + 200, "MULTIPLY", 0.0, src, tuple(red_col[:3]) + (1,), "red skin")
            N.link(red, mx.inputs[0])
            N.link(o, base_in)
        # wet: very low roughness
        if rough_in.is_linked:
            rsrc = rough_in.links[0].from_socket
        else:
            rv = N.new("ShaderNodeValue", x0 + 700, y0 - 450, "roughness")
            rv.outputs[0].default_value = rough_in.default_value
            rsrc = rv.outputs[0]
        rm = N.new("ShaderNodeMix", x0 + 900, y0 - 100, "wet roughness")
        rm.data_type = "FLOAT"
        N.link(gloss, rm.inputs[0])
        N.link(rsrc, rm.inputs[2])
        rm.inputs[3].default_value = 0.05
        N.link(rm.outputs[0], rough_in)
        # tear normals
        cn = self.tex_node(nslot, x0, y0 - 350)
        if cn is not None and nrm_in is not None and nrm_in.is_linked:
            cn.parent = frame
            nmap = nrm_in.links[0].from_node
            if nmap.bl_idname == "ShaderNodeNormalMap" and nmap.inputs[1].is_linked:
                base_n = nmap.inputs[1].links[0].from_socket
                nm, _, _, o = N.mix(x0 + 900, y0 - 350, "MIX", 0.0, base_n, cn.outputs[0], "tear normals")
                N.link(tears, nm.inputs[0])
                N.link(o, nmap.inputs[1])
        for n in N.nodes:
            if n.location.y <= y0 + 300 and n.location.x < x0 + 1100 and n.location.x >= x0 and n != frame and n.parent is None:
                n.parent = frame
        self.mat["lis_cry"] = 1

    def build_hair(self):
        N = self.N
        rgb, alpha, main = self.base_color()
        if alpha is not None and self.uses_alpha():
            N.link(alpha, _inp(self.bsdf, "Alpha"))
        rmin, rmax = self.flt("_RoughnessMin", 0.35), self.flt("_RoughnessMax", 0.55)
        _inp(self.bsdf, "Roughness").default_value = (rmin + rmax) * 0.5
        spec = _inp(self.bsdf, "Specular IOR Level", "Specular")
        if spec is not None:
            spec.default_value = min(1.0, 0.5 * self.flt("_SpecularWeight", 0.5) / 0.2)
        an = _inp(self.bsdf, "Anisotropic")
        if an is not None:
            an.default_value = 0.3
        self.normal()

    def _pupil_scale(self, iris_uv):
        """Radial pupil remap used by the Siren eye shader (same as UE's 'Scale Pupils'):
        c = uv - 0.5;  f = saturate((1 - 2|c|) * PupilScale);  uv' = normalize(c) * 0.5 * (1 - f) + 0.5
        The value node '_PupilScale' can be edited to dilate / contract the pupil."""
        N = self.N
        x0, y0 = -1100, 950
        frame = N.new("NodeFrame", x0, y0)
        frame.label = "Pupil scale (_PupilScale)"
        ps = N.new("ShaderNodeValue", x0, y0, "_PupilScale")
        ps.outputs[0].default_value = self.flt("_PupilScale", 1.0)
        c = N.new("ShaderNodeVectorMath", x0 + 180, y0)
        c.operation = "SUBTRACT"
        c.inputs[1].default_value = (0.5, 0.5, 0.0)
        N.link(iris_uv, c.inputs[0])
        ln = N.new("ShaderNodeVectorMath", x0 + 360, y0 - 150)
        ln.operation = "LENGTH"
        N.link(c.outputs[0], ln.inputs[0])
        nr = N.new("ShaderNodeVectorMath", x0 + 360, y0 + 100)
        nr.operation = "NORMALIZE"
        N.link(c.outputs[0], nr.inputs[0])
        one_minus = N.math(x0 + 540, y0 - 150, "MULTIPLY_ADD", ln.outputs["Value"], -2.0)
        one_minus.node.inputs[2].default_value = 1.0
        f = N.math(x0 + 720, y0 - 150, "MULTIPLY", one_minus, ps.outputs[0], "f", clamp=True)
        rad = N.math(x0 + 900, y0 - 150, "MULTIPLY_ADD", f, -0.5)
        rad.node.inputs[2].default_value = 0.5
        sc = N.new("ShaderNodeVectorMath", x0 + 1080, y0)
        sc.operation = "SCALE"
        N.link(nr.outputs[0], sc.inputs[0])
        N.link(rad, sc.inputs["Scale"])
        add = N.new("ShaderNodeVectorMath", x0 + 1260, y0)
        add.operation = "ADD"
        add.inputs[1].default_value = (0.5, 0.5, 0.0)
        N.link(sc.outputs[0], add.inputs[0])
        for n in (ps, c, ln, nr, one_minus.node, f.node, rad.node, sc, add):
            n.parent = frame
        return add.outputs[0]

    def build_eye_dawn(self):
        """Dawn/LISEyeShader (shared CH_Eye_*_Mat of background/'M'-tier characters):
        _MainTex sclera, _IrisColorTex iris tile, _IrisTex mask (G = iris disc, B = pupil),
        iris space = (uv - 0.5) * _irisSize, pupil space = (uv - 0.5) * _irisSize / _pupilSize."""
        N = self.N
        f = self.flt
        isz = f("_irisSize", 1.88) or 1.88
        psz = max(0.05, f("_pupilSize", 0.27))
        # "Eye Iris Size": larger = bigger iris.  Calibrated so the iris tile's limbal ring
        # (r ~0.28 in tile space) sits at r ~0.17 of the eyeball UVs for the common value 2.03.
        r_iris = 0.17 * isz / 2.03
        iscale = 0.28 / r_iris
        # "Pupil Dilation": pupil radius as a fraction of the iris; mask B pupil edge is r ~0.16
        r_pupil = r_iris * (0.22 + 0.4 * psz)
        pscale = 0.16 / r_pupil
        uv = N.new("ShaderNodeUVMap", -1700, 400)
        uv.uv_map = "UV0"

        def space(scale, y, label):
            v = N.new("ShaderNodeVectorMath", -1450, y, label)
            v.operation = "MULTIPLY_ADD"
            v.inputs[1].default_value = (scale, scale, 1.0)
            v.inputs[2].default_value = (0.5 - 0.5 * scale, 0.5 - 0.5 * scale, 0.0)
            N.link(uv.outputs[0], v.inputs[0])
            return v.outputs[0]

        q_iris = space(iscale, 600, "iris space (_irisSize)")
        q_pupil = space(pscale, 200, "pupil space (_pupilSize)")
        mask_i = self.tex_node("_IrisTex", -1150, 700)
        iris_col = self.tex_node("_IrisColorTex", -1150, 400)
        sclera = self.tex_node("_MainTex", -1150, 1000)
        base_in = _inp(self.bsdf, "Base Color")
        if mask_i is None or iris_col is None:
            if sclera is not None:
                N.link(sclera.outputs[0], base_in)
            return
        for t in (mask_i, iris_col):
            t.extension = "EXTEND"
            N.link(q_iris, t.inputs[0])
        mask_p = N.new("ShaderNodeTexImage", -1150, 100, "_IrisTex (pupil)")
        mask_p.image = mask_i.image
        mask_p.extension = "EXTEND"
        N.link(q_pupil, mask_p.inputs[0])
        if mask_i.image is not None:
            _set_colorspace(mask_i.image, "data")  # packed mask, not a colour
        _, g, _ = N.separate(-850, 700, mask_i.outputs[0])
        # G is a soft iris disc (0.74 at centre); sharpen so the edge meets the tile's limbal ring
        mr = N.new("ShaderNodeMapRange", -650, 700, "iris mask")
        try:
            mr.interpolation_type = "SMOOTHSTEP"
        except Exception:
            pass
        mr.inputs["From Min"].default_value = 0.2
        mr.inputs["From Max"].default_value = 0.42
        N.link(g, mr.inputs["Value"])
        iris = mr.outputs[0]
        _, _, pb = N.separate(-850, 100, mask_p.outputs[0])
        # limbal ring: darken the soft edge of the iris disc
        ring = N.math(-650, 500, "MULTIPLY", iris, N.math(-800, 500, "SUBTRACT", 1.0, iris), "ring")
        dark = N.math(-480, 500, "MULTIPLY_ADD", ring, -4.0 * 0.6 * min(1.0, f("_limbus", 0.5)))
        dark.node.inputs[2].default_value = 1.0
        shade = N.math(-320, 300, "MULTIPLY", dark, pb, "limbus x pupil")
        mx, _, _, ic = N.mix(-250, 400, "MULTIPLY", 1.0, iris_col.outputs[0], None, "iris shading")
        N.link(shade, mx.inputs[7] if mx.bl_idname == "ShaderNodeMix" else mx.inputs[2])
        scl = sclera.outputs[0] if sclera is not None else (0.85, 0.82, 0.78, 1.0)
        if sclera is not None:
            _, _, _, scl = N.mix(-600, 1000, "MULTIPLY", 1.0, sclera.outputs[0], (1.45, 1.45, 1.45, 1.0), "sclera brightness")
        m2, _, _, o = N.mix(-50, 600, "MIX", 1.0, scl, ic, "iris / sclera")
        N.link(iris, m2.inputs[0])
        N.link(o, base_in)
        _inp(self.bsdf, "Roughness").default_value = 0.06
        spec = _inp(self.bsdf, "Specular IOR Level", "Specular")
        if spec is not None:
            spec.default_value = 0.5
        cb = self.tex_node("_CorneaBump", -700, -300)
        if cb is not None:
            nm = self.N.new("ShaderNodeNormalMap", 100, -300)
            nm.inputs[0].default_value = 0.3
            N.link(cb.outputs[0], nm.inputs[1])
            N.link(nm.outputs[0], _inp(self.bsdf, "Normal"))

    def build_eye(self):
        """Approximation of SH_SirenEye: sclera texture with the iris projected in the middle."""
        N = self.N
        f = self.flt
        iris_s = f("_IrisScale", 1.0) or 1.0
        # _IrisRadius is the fixed iris/cornea region of the eyeball UVs.  _IrisScale only zooms the
        # iris texture inside it (>1 = smaller texture, < 1 = magnified); the iris never grows past
        # _IrisRadius.  Limbal darkening sits on the region edge.  Checked against in-game close-ups.
        r_mask = f("_IrisRadius", 0.18)
        r_tex = r_mask / iris_s
        iris_r = r_mask
        uv = N.new("ShaderNodeUVMap", -1500, 500)
        uv.uv_map = "UV0"
        # centered = uv - 0.5
        sub = N.new("ShaderNodeVectorMath", -1300, 500)
        sub.operation = "SUBTRACT"
        sub.inputs[1].default_value = (0.5, 0.5, 0.0)
        N.link(uv.outputs[0], sub.inputs[0])
        # iris uv = centered / (2 * radius * scale) + 0.5
        scl = N.new("ShaderNodeVectorMath", -1100, 600)
        scl.operation = "MULTIPLY_ADD"
        k = 1.0 / (2.0 * r_tex)
        scl.inputs[1].default_value = (k, k, 1.0)
        scl.inputs[2].default_value = (0.5, 0.5, 0.0)
        N.link(sub.outputs[0], scl.inputs[0])
        length = N.new("ShaderNodeVectorMath", -1100, 350)
        length.operation = "LENGTH"
        N.link(sub.outputs[0], length.inputs[0])
        # mask with soft limbus
        mr = N.new("ShaderNodeMapRange", -900, 350, "iris mask")
        try:
            mr.interpolation_type = "SMOOTHSTEP"
        except Exception:
            pass
        fall = max(0.005, iris_r * 0.08 * (f("_LimbusScale", 2.0) / 2.0))
        mr.inputs["From Min"].default_value = iris_r - fall
        mr.inputs["From Max"].default_value = iris_r + fall * 0.25
        mr.inputs["To Min"].default_value = 1.0
        mr.inputs["To Max"].default_value = 0.0
        N.link(length.outputs["Value"], mr.inputs["Value"])
        iris = self.tex_node("_MainTex", -700, 600)
        if iris is not None:
            iris.extension = "EXTEND"
            N.link(self._pupil_scale(scl.outputs[0]), iris.inputs[0])
        iris_col = iris.outputs[0] if iris is not None else None
        if iris_col is not None:
            # limbus: darken towards the iris edge (_LimbusFalloff), then _IrisBrightness
            rn = N.math(-700, 900, "DIVIDE", length.outputs["Value"], r_mask, "r / iris radius")
            rn = N.math(-550, 900, "MINIMUM", rn, 1.0)
            lp_ = N.math(-400, 900, "POWER", rn, max(1.0, f("_LimbusFalloff", 4.0) * 1.5), "_LimbusFalloff")
            dark = N.math(-250, 900, "MULTIPLY_ADD", lp_, -0.85 * min(1.0, f("_LimbusScale", 2.0) / 2.0))
            dark.node.inputs[2].default_value = 1.0
            fac = N.math(-100, 900, "MULTIPLY", dark, f("_IrisBrightness", 1.0), "limbus x _IrisBrightness")
            lm, _, ib_sock, iris_col = N.mix(-400, 700, "MULTIPLY", 1.0, iris_col, None, "iris shading")
            N.link(fac, ib_sock)
        sclera = self.tex_node("_ScleraTex", -700, 250)
        scol = self.color("_ScleraColor", (1, 1, 1, 1))
        sb = f("_ScleraBrightness", 1.0)
        scol_b = tuple(min(1.0, c * sb) for c in scol[:3]) + (1,)
        if sclera is not None:
            _, _, _, sclera_out = N.mix(-400, 250, "MULTIPLY", 1.0, sclera.outputs[0], scol_b,
                                        "_ScleraColor x _ScleraBrightness")
        else:
            # No _ScleraTex: Unity binds its default white texture, so the sclera is _ScleraColor.
            sc_node = N.new("ShaderNodeRGB", -400, 250, "_ScleraColor (no _ScleraTex)")
            sc_node.outputs[0].default_value = scol_b
            sclera_out = sc_node.outputs[0]
        # Sclera shadow: warm darkening towards the eye corners (_ScleraShadow*)
        sh_r = f("_ScleraShadowRadius", 0.0)
        if sh_r > 0 and "_ScleraShadowColor" in self.c:
            shc = self.color("_ScleraShadowColor")
            hard = min(0.95, max(0.0, f("_ScleraShadowHardness", 0.35)))
            srm = N.new("ShaderNodeMapRange", -500, 50, "sclera shadow (_ScleraShadowRadius)")
            try:
                srm.interpolation_type = "SMOOTHSTEP"
            except Exception:
                pass
            srm.inputs["From Min"].default_value = sh_r * (0.35 + 0.6 * hard)
            srm.inputs["From Max"].default_value = sh_r
            N.link(length.outputs["Value"], srm.inputs["Value"])
            shm, _, _, sclera_out = N.mix(-250, 120, "MIX", 0.0, sclera_out, tuple(shc[:3]) + (1,),
                                          "_ScleraShadowColor")
            amt = N.math(-350, 0, "MULTIPLY", srm.outputs[0], 0.6, "shadow strength")
            N.link(amt, shm.inputs[0])
        if sclera_out is not None:
            # red eyes (CryController red-eye / _EyeRednessWeight): tint the sclera from the rim inward
            rv = N.new("ShaderNodeValue", -700, -150, "Red eyes")
            rv.name = "lis_cry_redeye"
            rv.outputs[0].default_value = f("_EyeRednessWeight", 0.0)
            rr = N.new("ShaderNodeMapRange", -500, -150, "redness mask (_EyeRednessRadius)")
            rr.inputs["From Min"].default_value = f("_EyeRednessRadius", 0.31)
            rr.inputs["From Max"].default_value = f("_EyeRednessRadius", 0.31) + max(0.02, 0.6 * f("_EyeRednessHardness", 0.06) + 0.1)
            N.link(length.outputs["Value"], rr.inputs["Value"])
            ramt = N.math(-300, -150, "MULTIPLY", rr.outputs[0], rv.outputs[0], "red eye amount")
            rc = self.color("_EyeRednessColor", (0.46, 0.21, 0.0, 1))
            rmx, _, _, sclera_out = N.mix(-250, 250, "MULTIPLY", 0.0, sclera_out,
                                          (0.6 + rc[0], 0.35 + rc[1], 0.35 + rc[2], 1), "red eyes")
            N.link(ramt, rmx.inputs[0])
            self.mat["lis_cry"] = 1
        mix, ia, ib, o = N.mix(-150, 450, "MIX", 1.0, sclera_out, iris_col, "iris / sclera")
        N.link(mr.outputs[0], mix.inputs[0])
        N.link(o, _inp(self.bsdf, "Base Color"))
        rough = N.new("ShaderNodeMapRange", 100, 100, "roughness")
        rough.inputs["To Min"].default_value = max(0.05, f("_ScleraRoughness", 0.1))
        rough.inputs["To Max"].default_value = max(0.03, f("_IrisRoughness", 0.05))
        N.link(mr.outputs[0], rough.inputs["Value"])
        N.link(rough.outputs[0], _inp(self.bsdf, "Roughness"))
        ss = _inp(self.bsdf, "Subsurface Weight", "Subsurface")
        if ss is not None:
            ss.default_value = 0.1
        self.normal("_BumpMap", -300, 0.5)

    def apply_backface_culling(self):
        """Unity 'Cull Back': hide back faces from the camera (shadows/light unaffected)."""
        N = self.N
        links = self.out.inputs[0].links
        if not links:
            return
        src = links[0].from_socket
        geo = N.new("ShaderNodeNewGeometry", 600, 700, "Cull Back (Unity)")
        lp = N.new("ShaderNodeLightPath", 600, 500)
        fac = N.math(780, 650, "MULTIPLY", geo.outputs["Backfacing"], lp.outputs["Is Camera Ray"], "backface & camera")
        tr = N.new("ShaderNodeBsdfTransparent", 780, 450)
        mx = N.new("ShaderNodeMixShader", 960, 450)
        N.link(fac, mx.inputs[0])
        N.link(src, mx.inputs[1])
        N.link(tr.outputs[0], mx.inputs[2])
        N.link(mx.outputs[0], self.out.inputs[0])
        self.out.location = (1150, 450)
        try:
            self.mat.use_backface_culling = True
        except Exception:
            pass

    def _replace_surface(self, shader_socket):
        self.N.nodes.remove(self.bsdf)
        self.bsdf = self.N.new("ShaderNodeBsdfPrincipled", 500, -900, "unused")
        self.N.link(shader_socket, self.out.inputs[0])

    def build_unlit(self, additive):
        """Unlit / particle / glow shaders: texture x colour as emission."""
        N = self.N
        col = self.color("_TintColor", self.color("_Color"))
        tn = self.tex_node(self.main_slot(), -700, 300)
        em = N.new("ShaderNodeEmission", 200, 300)
        if tn is not None:
            _, _, _, o = N.mix(-300, 300, "MULTIPLY", 1.0, tn.outputs[0], tuple(col[:3]) + (1,), "colour")
            N.link(o, em.inputs[0])
            alpha = N.math(-300, 50, "MULTIPLY", tn.outputs[1], col[3], "alpha")
        else:
            em.inputs[0].default_value = tuple(col[:3]) + (1,)
            alpha = None
        if "skydome" in self.shader.lower() or "moon" in self.shader.lower():
            self._replace_surface(em.outputs[0])
            return
        if any(k in self.shader.lower() for k in ("glow", "andys", "shaft")):
            # Dawn/Glows/AndysGlow: fake volumetric glow, strongest facing the viewer.
            lw = N.new("ShaderNodeLayerWeight", -300, -200, "view facing")
            lw.inputs[0].default_value = 0.5
            facing = N.math(-100, -200, "SUBTRACT", 1.0, lw.outputs["Facing"], "1 - facing")
            expo = max(0.5, self.flt("_RimPow", 3.0) * self.flt("_RimScale", 1.0))
            fall = N.math(80, -200, "POWER", facing, expo, "rim falloff (_RimPow x _RimScale)")
            N.link(fall, em.inputs["Strength"])
            if not additive:
                alpha = N.math(260, -200, "MULTIPLY", alpha if alpha is not None else col[3], fall, "alpha x falloff")
        tr = N.new("ShaderNodeBsdfTransparent", 200, 100)
        if additive:
            add = N.new("ShaderNodeAddShader", 450, 250)
            N.link(tr.outputs[0], add.inputs[0])
            N.link(em.outputs[0], add.inputs[1])
            self._replace_surface(add.outputs[0])
        else:
            mx = N.new("ShaderNodeMixShader", 450, 250)
            if alpha is not None:
                N.link(alpha, mx.inputs[0])
            else:
                mx.inputs[0].default_value = col[3]
            N.link(tr.outputs[0], mx.inputs[1])
            N.link(em.outputs[0], mx.inputs[2])
            self._replace_surface(mx.outputs[0])
        self.custom_blend = True

    def build_decal(self):
        """Unlit/MultiplyDecal: darkens what is behind it by the texture colour."""
        N = self.N
        tn = self.tex_node(self.main_slot(), -700, 300)
        tr = N.new("ShaderNodeBsdfTransparent", 200, 300)
        if tn is not None:
            N.link(tn.outputs[0], tr.inputs[0])
        self._replace_surface(tr.outputs[0])
        self.custom_blend = True

    def build_invisible(self):
        tr = self.N.new("ShaderNodeBsdfTransparent", 200, 300)
        self._replace_surface(tr.outputs[0])
        self.custom_blend = True

    def build_terrain(self):
        """Two-layer vertex-blended ground shaders (SH_DawnTerrain*, SH_SirenTerrain2).
        Layer weight comes from vertex colour R (approximation of the game's height blend)."""
        N = self.N
        if "_MainTexR" in self.tex or "_MainTexG" in self.tex:
            base = ("_MainTexG", "_BumpMapG", None)
            over = ("_MainTexR", "_BumpMapR", None)
        else:
            base = ("_MainTex", "_BumpMap", "_SpecGlossMap")
            over = ("_MainTex1", "_BumpMap1", "_SpecGlossMap1")
        try:
            va = N.new("ShaderNodeVertexColor", -1500, 0, "vertex colour (blend)")
            va.layer_name = "Color"
            vc = va.outputs[0]
        except Exception:
            va = N.new("ShaderNodeAttribute", -1500, 0, "vertex colour (blend)")
            va.attribute_name = "Color"
            vc = va.outputs[0]
        fac = N.separate(-1300, 0, vc)[0]
        b0 = self.tex_node(base[0], -900, 600)
        b1 = self.tex_node(over[0], -900, 300)
        col = self.color("_Color")
        if b0 is not None or b1 is not None:
            mix, ia, ib, o = N.mix(-400, 500, "MIX", 1.0,
                                   b0.outputs[0] if b0 else tuple(col[:3]) + (1,),
                                   b1.outputs[0] if b1 else (b0.outputs[0] if b0 else None), "layer blend")
            N.link(fac, mix.inputs[0])
            N.link(o, _inp(self.bsdf, "Base Color"))
        n0 = self.tex_node(base[1], -900, -100)
        n1 = self.tex_node(over[1], -900, -400)
        if n0 is not None or n1 is not None:
            a = n0.outputs[0] if n0 else (0.5, 0.5, 1.0, 1.0)
            b = n1.outputs[0] if n1 else (0.5, 0.5, 1.0, 1.0)
            mix, ia, ib, o = N.mix(-400, -200, "MIX", 1.0, a, b, "normal blend")
            N.link(fac, mix.inputs[0])
            nm = N.new("ShaderNodeNormalMap", 100, -200)
            nm.inputs[0].default_value = self.flt("_BumpScale", 1.0)
            N.link(o, nm.inputs[1])
            N.link(nm.outputs[0], _inp(self.bsdf, "Normal"))
        s0 = self.tex_node(base[2], -900, -700) if base[2] else None
        s1 = self.tex_node(over[2], -900, -1000) if over[2] else None
        rough = _inp(self.bsdf, "Roughness")
        if s0 is not None or s1 is not None:
            a = s0.outputs[1] if s0 else None
            b = s1.outputs[1] if s1 else None
            mr = N.new("ShaderNodeMix", -400, -800, "smoothness blend")
            mr.data_type = "FLOAT"
            N.link(fac, mr.inputs[0])
            if a is not None:
                N.link(a, mr.inputs[2])
            else:
                mr.inputs[2].default_value = self.flt("_Glossiness", 0.3)
            if b is not None:
                N.link(b, mr.inputs[3])
            else:
                mr.inputs[3].default_value = self.flt("_Glossiness", 0.3)
            sm = N.math(-150, -800, "MULTIPLY", mr.outputs[0], self.flt("_GlossMapScale", 1.0))
            N.link(N.math(50, -800, "SUBTRACT", 1.0, sm, "1 - smoothness"), rough)
        else:
            rough.default_value = 1.0 - self.flt("_Glossiness", 0.2)

    def uses_alpha(self):
        if self.force_cutout:
            return True
        mode = int(self.flt("_Mode", 0))
        rt = self.tags.get("RenderType", "")
        return (mode != 0 or "_ALPHATEST_ON" in self.kw or "_ALPHABLEND_ON" in self.kw or
                "_ALPHAPREMULTIPLY_ON" in self.kw or rt.startswith("Transparent") or
                "sprite" in self.shader.lower())

    def blend_mode(self):
        mat = self.mat
        mode = int(self.flt("_Mode", 0))
        rt = self.tags.get("RenderType", "")
        if self.custom_blend:
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            else:
                mat.blend_method = "BLEND"
            return
        cutout = ("_ALPHATEST_ON" in self.kw or mode == 1 or rt == "TransparentCutout" or self.force_cutout)
        blended = (("_ALPHABLEND_ON" in self.kw or "_ALPHAPREMULTIPLY_ON" in self.kw or mode in (2, 3) or
                    rt == "Transparent" or "sprite" in self.shader.lower()) and not cutout)
        alpha_in = _inp(self.bsdf, "Alpha")
        if cutout and alpha_in is not None and alpha_in.is_linked:
            thr = self.flt("_Cutoff", 0.5)
            if hasattr(mat, "surface_render_method"):
                # Blender 4.2+: no CLIP mode - threshold in the node tree and dither.
                src = alpha_in.links[0].from_socket
                g = self.N.math(300, -100, "GREATER_THAN", src, thr, "alpha clip (_Cutoff)")
                self.N.link(g, alpha_in)
                mat.surface_render_method = "DITHERED"
            else:
                mat.blend_method = "CLIP"
                mat.alpha_threshold = thr
        elif blended:
            if alpha_in is not None and not alpha_in.is_linked:
                alpha_in.default_value = self.color("_Color")[3]
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            else:
                mat.blend_method = "BLEND"
            for attr, val in (("show_transparent_back", False), ("use_backface_culling", False)):
                if hasattr(mat, attr):
                    setattr(mat, attr, val)
            if hasattr(mat, "shadow_method"):
                mat.shadow_method = "HASHED"
        # viewport colour
        try:
            mat.diffuse_color = self.color("_Color")
        except Exception:
            pass

    def leftovers(self):
        """Add every texture slot the Blender approximation does not use, inside a frame."""
        rest = [s for s in self.tex if s not in self.used]
        if not rest or not self.b.o.import_textures:
            return
        frame = self.N.new("NodeFrame", -1400, -1200)
        frame.label = "Unconnected Unity maps (%s)" % (self.shader or "unknown shader")
        y = -1300
        for slot in sorted(rest):
            n = self.tex_node(slot, -1300, y)
            if n is not None:
                n.parent = frame
                y -= 300

    def custom_props(self):
        m = self.mat
        m["unity_shader"] = self.shader or ""
        m["unity_keywords"] = " ".join(sorted(self.kw))
        for k, v in self.f.items():
            m["f" + k] = float(v)
        for k, v in self.c.items():
            m["c" + k] = list(v)
        for k, (t, sc, of) in self.tex.items():
            m["t" + k] = "%s  scale=(%g,%g) offset=(%g,%g)" % (
                t.file.peek_name(t) or t.path_id, sc["x"], sc["y"], of["x"], of["y"])
        for k, v in self.tags.items():
            m["tag_" + k] = v
