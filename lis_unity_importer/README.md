# Life is Strange: Before the Storm Remastered – Unity `.bytes` Importer for Blender

Imports the game's Unity asset bundles (`*.bytes`, UnityFS, Unity 2019.4) straight into Blender:
no AssetStudio, no FBX round trip, and no extra Python packages to install.

## Install

**Edit › Preferences › Add-ons › Install from Disk…** → pick `lis_unity_importer.zip` → enable it.
Tested on Blender **4.2 LTS** and **5.0** (it installs as an extension or as a legacy add-on).

## Use

**File › Import › Unity AssetBundle – LiS:BtS Remastered (.bytes)**

* You can select several bundles at once. References between them (for example a shared shader
  or texture bundle) are then resolved.
* **File › Import › Unity AssetBundle – List Contents** writes every asset in a bundle to a text
  block without importing anything.

## Bundle types

The game ships two kinds of `.bytes` bundle, and both are supported:

| Bundle | Example | What you get |
|---|---|---|
| **Level / scene** (`*_loc.bytes`) | `e1_s01_a_loc` (Mill exterior), `e1_s02_build_ab_loc` (Chloe's room), `e1_s04_a_loc` (Blackwell) | The whole level, with every placed object at its world position: statically batched geometry split back into separate objects with proper pivots, repeated props sharing mesh data (instances), Unity built-in cubes/spheres/planes recreated, lights, the level camera, and the sky as a Blender World. |
| **Content** (`e1_s01_a.bytes`, `ch_*.bytes`…) | characters, props, trains, cars | Every prefab in its own collection, laid out side by side so they don't overlap at the origin. |

Select a level and its content bundle together to import both into one scene.

## Raw player data (stripped type trees)

The game's own data folder (`Life is Strange - Before the Storm_Data/`) holds player-build files rather than bundles: `globalgamemanagers`, `globalgamemanagers.assets`, `level0`, `sharedassets0.assets`, `resources.assets` and their `.resS` streams. Unity strips the type trees (field layouts) from these files, so the add-on ships its own database, `typetrees_2019_4.json.gz`:

* 42 classes were harvested from the type trees embedded in the game's bundles (same game, same Unity 2019.4.36f1).
* The remaining 34 come from the UnityPy 2019.4.36f1 database, which matched the harvested trees on all 42 overlapping classes.
* All 2,249 objects in those files read back to exactly their stored size.

Select any of these files and the files it references in the same folder are loaded automatically. `levelN` files are imported as scenes. MonoBehaviours in stripped files expose only their base fields (owner, script, name), because the game's script layouts aren't stored anywhere.

`level0` (`StoryTellerEntry.unity`) is the game's boot scene: StoryTeller root, Steam, UI and cameras, plus the debug transform gizmo. The real levels and characters live in the `.bytes` bundles.

**File › Import › Unity Assets – Extract Textures / Text / Report** works on bundles and player data alike. It writes:

* every texture as PNG (HDR formats as `.hdr`)
* every TextAsset (e.g. the Terms of Service and Privacy Policy in each language), named by the game's Resources paths when `globalgamemanagers` is loaded
* `report.txt` with player settings, the build's scene list, files and dependencies, all shaders, every Resources path, and object counts

It also runs without Blender:

    python -m lis_unity_importer.extract globalgamemanagers -o out_folder

## What gets imported

| Data | Details |
|---|---|
| Models | Skinned (SkinnedMeshRenderer) and static (MeshFilter/MeshRenderer) meshes, with one material slot per sub-mesh. Inactive GameObjects are imported but hidden. |
| UVs | Every UV set in the vertex data (`UV0`…`UV7`), stored as half or full floats. |
| Normals | Unity's split normals are kept as custom normals, so seams welded for editing still shade correctly. |
| Vertex colours | Imported as a corner colour attribute named `Color`. |
| Weights | Up to 4 influences per vertex (variable 1/2/4 supported), one vertex group per bone. |
| Skeleton | An armature built from the Transform hierarchy, with rest poses taken from the mesh bind poses. A mesh whose bind pose disagrees with the shared rest pose is re-bound exactly. Sockets and helper transforms (BatSocket, ShoulderCam…) become bones. |
| Blend shapes | Shape keys, including multi-frame channels, with the default weights from the renderer. |
| Materials | Principled BSDF networks rebuilt for the game's shaders, including `Dawn/LISEyeShader` (the shared `CH_Eye_*_Mat` eyes of background characters: sclera + iris tile + mask, `_irisSize`, `_pupilSize`, `_limbus`): `Custom/LISStandardSpec`, `Custom/LISCharacterDeferred`, `Siren/SH_SirenSkin` (+Cry/Simple), `SH_SirenHair`, `SH_SirenEye` (iris projected onto the sclera using `_IrisRadius`/`_IrisScale`, iris region `_IrisRadius` with `_IrisScale` zooming the iris texture inside it, limbus darkening from `_LimbusFalloff`/`_LimbusScale`, `_IrisBrightness`/`_ScleraBrightness`, pupil size from `_PupilScale` (editable value node), sclera from `_ScleraTex` or, when unset (Rose, Skip), `_ScleraColor`, plus the `_ScleraShadow*` corner shading), `Sprites/Default`, and Unity Standard as a fallback. Handles alpha-test (`_Cutoff`), blended/premultiplied transparency, tiling/offset and colour tints. Every original float, colour, texture slot, keyword and tag is stored as a custom property on the material. Maps without a Blender equivalent (wrinkle maps, cry maps, strand maps…) are added in an "Unconnected Unity maps" frame. |
| Shaders | A text block `<bundle>_shaders.txt` lists every shader with its declared properties, types, descriptions and defaults, plus each material's shader and keywords. |
| Textures | DXT1/3/5, BC4, BC5, BC6H (HDR → `.hdr`), BC7, RGB(A)24/32, ARGB/BGRA, RGB565, 4444, R8/R16/RG16, Alpha8, half/float formats and RGB9e5. Images are written as PNG/HDR to `<bundle>_textures` next to the file (or the folder you choose) and reused on re-import. Unity's DXT5nm/BC5 packed normal maps are converted to ordinary RGB normal maps. |

### Character logic (LiS sidebar panel)

The game's character scripts (MonoBehaviours) are rebuilt for every character that has them. All 18 Chloe outfit bundles (`ch_m_chloe_deluxe01…05`, `du1…du3c(_hat)`, `punk`) were checked. Select the character and open **3D View › Sidebar (N) › LiS**:

* **Game States** come from `CharMaterialSwap` and `MeshSwap`, with the game's own variable names and evaluation order (later rules win):
  * `E3_S02A_CHLOEGOTDRESSED`: blue hair streak
  * `CHLOE_BRUISE`: black eye
  * `CHLOE_GREASE` / `CHLOE_PAINTHAND`: greasy or paint-covered skin
  * `E2_S06_BraceletChloe` / `E3_s07_givebracelet`: Rachel's bracelet on / given back

  Alternate materials are imported and kept in the file (fake user) even while unused.
* **Crying** (`CryController`): **Tears**, **Wet** and **Redness** sliders drive the cry shaders. `SH_SirenSkinCry` uses `_CryMap` R = tears, G = wet, A = redness, plus `_CryNormalMap` and `_RedSkinColor`. `LISCharacterCrying` uses `_TearsMap`/`_TearsMap_N`. Redness also tints the sclera (red eyes).
* **Blink** (`EyeAndHeadAnimator`): rotates the four eyelid bones to the game's calibrated closed-eyelid rotations.
* **Eye look-at**: a `<character>_LookTarget` empty that the eyeballs track (Damped Track). Use the **Follow Target** slider and **Select Look Target**.
* **Reset Prefab Root**: some prefabs were saved with a leftover root rotation (`CH_M_Chloe_DU1` is turned about 95°). It is ignored by default, since the game re-places characters when it spawns them. The original values are stored on the armature.

All sliders are plain custom properties with simple drivers, so they work without "Auto Run Python Scripts" and can be keyframed.

### Levels in detail

* **Static batching.** Unity merges most level geometry into world-space "Combined Mesh" buffers at build time. The importer cuts each object's piece back out and returns it to local space.
* **LOD groups.** Only the highest-detail LOD is imported by default.
* **Lights and cameras.** Unity point, spot, directional and area lights and the level camera(s) are created. Light power is calibrated to Cycles, measured so a white surface matches Unity's built-in pipeline at a quarter of the light's range.
* **Sky.** The `LISSkyDomeShaderUnity` dome texture (a fisheye projection) is mapped onto the World with the level's rotation, exposure, tint and ground colour. Ambient intensity drives lighting only. Fog settings are stored as custom properties on the World.
* **Glow / fog FX volumes** (AndysGlow, AndysBlend, LightShaft, particles). These are fake volumetric meshes tuned for Unity's renderer. They go into a hidden "FX volumes" collection by default, recreated with view-facing falloff so they're usable if you switch them on.
* **Terrain** (`SH_DawnTerrain*`, `SH_SirenTerrain2`): two layers blended by vertex colour R. Foliage (grass, leaves) uses alpha cutout. Decals multiply what's behind them.
* **Back-face culling.** Shaders that use Unity's `Cull Back` hide back faces from the camera only, so shadows and light are unaffected. Double-sided cloth and hair cards (two coincident layers) are separated by 0.5 mm so they don't z-fight.

## Options

* **Weld Vertices** merges vertices Unity duplicated at UV/normal seams (this file: 44,940 → 32,654 vertices on the body).
* **Bone Axis: Auto (per bone)** makes each bone point along whichever local axis is closest to its child. The bone keeps its exact Unity frame apart from a 90° axis swap, which is stored per bone as `unity_bone_axis`. The original local TRS is stored as well. Choose `Y` to use Unity's raw axes.
* **Multiply AO into Base Color** applies `_OcclusionMap`/`_AOMap`.
* **Highest LOD Only**, **Glow / Fog FX Volumes** (hidden / visible / skip), **Lights & Cameras**, **Light Intensity Scale**, **Sky / World**, **Cull Back Faces like Unity**, **Arrange Prefabs in a Row**.
* **Scale**, **Texture Folder**, **Pack Images**, **PNG Compression**, **Reuse Extracted Textures**.

## Decompiling shaders and materials

**File > Import > Unity Assets - Decompile Shaders & Materials** (or
`python -m lis_unity_importer.shader_decompile <files> -o <out>`) writes:

```
<out>/Shaders/<Shader_Name>/<Shader_Name>.shader      ShaderLab: Properties (attributes, defaults, flags),
                                                      SubShader/Pass tags, LOD, Blend/ZWrite/ZTest/Cull/
                                                      ColorMask/Offset/Stencil (incl. [_Property] driven
                                                      states), keywords per pass, Fallback, CustomEditor
<out>/Shaders/<Shader_Name>/SubShaderN_PassN_<pass>_<vs|ps|gs>_<KEYWORDS>.hlsl   one file per compiled variant
<out>/Shaders/<Shader_Name>/...asm                    DXBC disassembly of the same variant
<out>/Materials/<Material>.mat (+ .meta, .json)       Unity material assets linked by GUID to the
                                                      exported .shader and Textures/*.png
<out>/Textures/*.png|*.hdr (+ .meta)
```

The game ships its shaders only as compiled Direct3D 11 bytecode (no source). The decompiler:

* unpacks the LZ4 program blob and every keyword/hardware-tier variant,
* parses DXBC (SM4.0-5.0) fully: all ALU, integer, flow control, sampling/gather/load,
  structured/raw buffers, UAV counters and geometry shader streams,
* restores names Unity strips from the bytecode (constant buffer members such as `_IrisRadius`,
  textures `_MainTex`, samplers `sampler_MainTex`, Unity built-ins) from the material binding tables,
* emits register-level HLSL that is bit-exact to the bytecode (float4 temporaries, `asint`/`asuint`
  for integer ops, exact float literals). It is not the original source: variable names and
  high-level structure (functions, structs) are gone, but the math is complete and compiles.

Tested on every shader in the files supplied so far: 331 shaders, ~30,000 variants, 2.7 million
instructions; every variant decodes with no unknown opcodes and compiles as HLSL (glslang).

## Coordinate system

Unity is left-handed and Y-up, while Blender is right-handed and Z-up. Points are mapped
`(x, y, z) → (-x, -z, y)`, so the character faces −Y (Blender's front view), and triangle winding
is flipped to match.

## Limitations

* The materials are approximations of the game's custom shaders. Blender cannot run Unity
  shader code, so effects like wrinkle-map blending, tear scrolling and hair strand
  highlights are not recreated. Their maps are still loaded, ready to wire up by hand.
* AnimationClips are not imported yet. The content bundles hold many (for example
  `chloe@lib_g_knucklecrack`), together with the game's baked cinematic animation data.
* Baked lightmaps, reflection probes and particle systems are not imported. Levels are lit
  by the imported lights and the sky instead.
* Crunch-compressed textures (`DXT1Crunched`/`DXT5Crunched`) and type-tree-stripped bundles
  are not supported. The importer reports them instead of failing.
* In `ch_m_chloe_deluxe01`, `Head_Mesh` is a second "crying" head shell (`SH_SirenSkinCry`)
  that sits about 6 mm outside the body's head. It is enabled in the prefab, so it is imported
  as-is; hide it if you only want the regular head.

## Using the parser outside Blender

`unity_bundle`, `mesh_decode` and `texture_decode` only need NumPy:

```python
from lis_unity_importer import unity_bundle, texture_decode
env = unity_bundle.Environment(); env.load_path("ch_m_chloe_deluxe01.bytes")
for o in env.objects():
    if o.type_name == "Texture2D":
        d = o.read(); sd = d["m_StreamData"]
        raw = o.file.read_resource(sd["path"], sd["offset"], sd["size"])
        img = texture_decode.decode(d["m_TextureFormat"], raw, d["m_Width"], d["m_Height"])
        texture_decode.write_png(d["m_Name"] + ".png", img)
```
