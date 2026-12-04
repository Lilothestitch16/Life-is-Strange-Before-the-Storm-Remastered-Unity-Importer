"""Blender operators and menu entries."""

import os

import bpy
from . import unity_bundle, texture_decode, blender_build
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty,
                       CollectionProperty)
from bpy_extras.io_utils import ImportHelper


AXIS_ITEMS = [
    ("AUTO", "Auto (per bone)", "For every bone use the local axis that points closest to its child; frames stay exact"),
    ("X", "X", ""), ("-X", "-X", ""), ("Y", "Y (Unity native)", ""), ("-Y", "-Y", ""),
    ("Z", "Z", ""), ("-Z", "-Z", ""),
]


class IMPORT_OT_lis_unity_bytes(bpy.types.Operator, ImportHelper):
    """Import a Unity asset bundle (.bytes) from Life is Strange: Before the Storm Remastered"""
    bl_idname = "import_scene.lis_unity_bytes"
    bl_label = "Import Unity AssetBundle"
    bl_options = {"REGISTER", "UNDO", "PRESET"}

    filename_ext = ".bytes"
    filter_glob: StringProperty(default="*.bytes;*.unity3d;*.bundle;*.assets;*.ab;*.asset", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement, options={"HIDDEN", "SKIP_SAVE"})
    directory: StringProperty(subtype="DIR_PATH", options={"HIDDEN", "SKIP_SAVE"})

    import_meshes: BoolProperty(name="Meshes", default=True)
    import_static: BoolProperty(name="Static Meshes", default=True,
                                description="Also import MeshFilter/MeshRenderer (non-skinned) objects")
    import_armature: BoolProperty(name="Skeleton", default=True)
    import_sockets: BoolProperty(name="Socket / Helper Bones", default=True,
                                 description="Keep non-deforming helper transforms (sockets, cameras) as bones")
    import_blendshapes: BoolProperty(name="Blend Shapes", default=True)
    import_materials: BoolProperty(name="Materials", default=True)
    import_textures: BoolProperty(name="Textures", default=True)
    import_inactive: BoolProperty(name="Inactive Objects (hidden)", default=True,
                                  description="Import GameObjects that are disabled in Unity, hidden")
    weld_vertices: BoolProperty(name="Weld Vertices", default=True,
                                description="Merge vertices Unity split at UV/normal seams (custom normals keep shading)")
    bone_axis: EnumProperty(name="Bone Axis", items=AXIS_ITEMS, default="AUTO",
                            description="Unity local axis that becomes the Blender bone direction")
    scale: FloatProperty(name="Scale", default=1.0, min=0.0001, max=10000.0)
    ao_in_basecolor: BoolProperty(name="Multiply AO into Base Color", default=True)
    shader_text: BoolProperty(name="Shader Report Text", default=True,
                              description="Write a text datablock listing every shader, its properties and material keywords")
    texture_dir: StringProperty(name="Texture Folder", subtype="DIR_PATH", default="",
                                description="Where decoded textures are written. Empty: '<bundle>_textures' next to the file")
    reuse_textures: BoolProperty(name="Reuse Extracted Textures", default=True)
    pack_images: BoolProperty(name="Pack Images into .blend", default=False)
    png_compression: IntProperty(name="PNG Compression", default=3, min=0, max=9)
    backface_culling: BoolProperty(name="Cull Back Faces like Unity", default=True,
                                   description="Hide back faces from the camera for shaders that use 'Cull Back' (glow/fog volumes, single-sided walls)")
    fx_volumes: EnumProperty(name="Glow / Fog FX Volumes", default="HIDDEN", items=[
        ("HIDDEN", "Import Hidden", "Put fake light shafts, glow and fog volumes in a hidden 'FX volumes' collection"),
        ("VISIBLE", "Import Visible", "Show them like the game (tuned for Unity's renderer, often too strong in Cycles/EEVEE)"),
        ("SKIP", "Skip", "Do not import them")],
        description="Levels contain fake volumetric meshes (light shafts, glow spheres, fog capsules)")
    import_sky: BoolProperty(name="Sky / World (levels)", default=True,
                             description="Build the Blender World from the level's skybox and ambient settings")
    lod0_only: BoolProperty(name="Highest LOD Only", default=True,
                            description="Skip the lower-detail copies listed in LOD Groups")
    import_lights: BoolProperty(name="Lights & Cameras (levels)", default=True)
    light_scale: FloatProperty(name="Light Intensity Scale", default=1.0, min=0.0, max=1000.0)
    arrange_prefabs: BoolProperty(name="Arrange Prefabs in a Row", default=True,
                                  description="Content bundles: place each prefab side by side instead of all at the origin")

    def draw(self, context):
        l = self.layout
        b = l.box()
        b.label(text="Include", icon="IMPORT")
        c = b.column(align=True)
        for p in ("import_meshes", "import_static", "import_armature", "import_sockets",
                  "import_blendshapes", "import_materials", "import_textures", "import_inactive"):
            c.prop(self, p)
        b = l.box()
        b.label(text="Geometry / Skeleton", icon="ARMATURE_DATA")
        b.prop(self, "weld_vertices")
        b.prop(self, "lod0_only")
        b.prop(self, "fx_volumes")
        b.prop(self, "arrange_prefabs")
        b.prop(self, "import_lights")
        b.prop(self, "import_sky")
        b.prop(self, "light_scale")
        b.prop(self, "bone_axis")
        b.prop(self, "scale")
        b = l.box()
        b.label(text="Materials / Textures", icon="MATERIAL")
        b.prop(self, "ao_in_basecolor")
        b.prop(self, "backface_culling")
        b.prop(self, "shader_text")
        b.prop(self, "texture_dir")
        b.prop(self, "reuse_textures")
        b.prop(self, "pack_images")
        b.prop(self, "png_compression")

    def execute(self, context):
        paths = []
        if self.files and self.directory:
            paths = [os.path.join(self.directory, f.name) for f in self.files if f.name]
        if not paths:
            paths = [self.filepath]
        paths = [p for p in paths if os.path.isfile(p)]
        if not paths:
            self.report({"ERROR"}, "No file selected")
            return {"CANCELLED"}
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")

        env = unity_bundle.Environment()
        for p in paths:
            try:
                env.load_path(p)
            except Exception as e:
                self.report({"ERROR"}, "%s: %s" % (os.path.basename(p), e))
                return {"CANCELLED"}

        opts = blender_build.Options()
        for k in ("import_meshes", "import_static", "import_armature", "import_sockets",
                  "import_blendshapes", "import_materials", "import_textures", "import_inactive",
                  "weld_vertices", "bone_axis", "scale", "ao_in_basecolor", "shader_text",
                  "texture_dir", "reuse_textures", "pack_images", "png_compression",
                  "lod0_only", "import_lights", "light_scale", "arrange_prefabs", "backface_culling", "fx_volumes", "import_sky"):
            setattr(opts, k, getattr(self, k))

        name = os.path.basename(paths[0])
        msgs = []
        builder = blender_build.Builder(env, opts, name, report=lambda m: (print("[LiS importer]", m), msgs.append(m)))
        try:
            stats = builder.build()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.report({"ERROR"}, "Import failed: %s" % e)
            return {"CANCELLED"}
        for m in msgs:
            if m.startswith("WARNING"):
                self.report({"WARNING"}, m)
        extra = ""
        if stats.get("scene"):
            extra = " | level: %d static-batched, %d instanced, %d LODs skipped, %d FX volumes, %d lights" % (
                stats.get("static_batched", 0), stats.get("instances", 0), stats.get("lod_skipped", 0),
                stats.get("fx_volumes", 0), stats.get("lights", 0))
        self.report({"INFO"}, "Imported %d meshes, %d bones, %d materials, %d textures, %d shape keys in %.1fs%s" % (
            stats["meshes"], stats["bones"], stats["materials"], stats["textures"],
            stats["shape_keys"], stats["time"], extra))
        return {"FINISHED"}


class IMPORT_OT_lis_unity_list(bpy.types.Operator, ImportHelper):
    """List every asset inside a Unity bundle into a text datablock (no import)"""
    bl_idname = "import_scene.lis_unity_list"
    bl_label = "List Unity Bundle Contents"
    filename_ext = ".bytes"
    filter_glob: StringProperty(default="*.bytes;*.unity3d;*.bundle;*.assets;*.ab;*.asset", options={"HIDDEN"})

    def execute(self, context):
        env = unity_bundle.Environment()
        try:
            env.load_path(self.filepath)
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        lines = []
        for sf in env.files:
            lines.append("%s  (SerializedFile v%d, Unity %s, %d objects)" % (
                sf.name, sf.version, sf.unity_version, len(sf.objects)))
            for ext in sf.externals:
                lines.append("    external: %s" % ext)
            for o in sorted(sf.object_list, key=lambda o: (o.type_name, o.path_id)):
                nm = sf.peek_name(o) or ""
                extra = ""
                if o.type_name == "Texture2D":
                    try:
                        d = o.read()
                        extra = "%dx%d %s" % (d["m_Width"], d["m_Height"],
                                               texture_decode.FORMATS.get(d["m_TextureFormat"], d["m_TextureFormat"]))
                    except Exception:
                        pass
                lines.append("    %-22s %-22d %-40s %s" % (o.type_name, o.path_id, nm, extra))
        txt = bpy.data.texts.new(os.path.basename(self.filepath) + "_contents.txt")
        txt.write("\n".join(lines))
        self.report({"INFO"}, "Wrote %s (%d lines)" % (txt.name, len(lines)))
        return {"FINISHED"}


def menu_func_import(self, context):
    self.layout.operator(IMPORT_OT_lis_unity_bytes.bl_idname, text="Unity AssetBundle - LiS:BtS Remastered (.bytes)")
    self.layout.operator(IMPORT_OT_lis_unity_list.bl_idname, text="Unity AssetBundle - List Contents (.bytes)")


classes = (IMPORT_OT_lis_unity_bytes, IMPORT_OT_lis_unity_list)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)

