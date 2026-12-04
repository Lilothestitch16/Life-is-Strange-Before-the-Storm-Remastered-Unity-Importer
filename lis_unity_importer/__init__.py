bl_info = {
    "name": "Life is Strange: Before the Storm Remastered - Unity .bytes Importer",
    "author": "Claude",
    "version": (1, 2, 0),
    "blender": (3, 6, 0),
    "location": "File > Import > Unity AssetBundle - LiS:BtS Remastered (.bytes)",
    "description": "Import Unity asset bundles (.bytes) from Life is Strange: Before the Storm "
                   "Remastered with meshes, materials, textures, shaders, UVs, weights, skeleton "
                   "and blend shapes",
    "category": "Import-Export",
}

try:
    import bpy  # noqa: F401
except ImportError:  # imported as a plain Python library outside Blender
    bpy = None

if bpy is not None:
    if "operators" in locals():
        import importlib
        for _m in (unity_bundle, mesh_decode, texture_decode, blender_build, operators):  # noqa: F821
            importlib.reload(_m)
    else:
        from . import unity_bundle, mesh_decode, texture_decode, blender_build, operators

    def register():
        operators.register()

    def unregister():
        operators.unregister()
