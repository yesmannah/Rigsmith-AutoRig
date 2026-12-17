"""Blender: blender -b --factory-startup -P to_fbx.py -- <in model> <out.fbx>
Writes the model's meshes only (no skeleton, no animation, in its rest pose) as FBX, the input other
auto-riggers (AccuRIG) take.  The same mesh is what AutoRig rigs, so both tools start from the same thing."""
import bpy, sys, os

src, dst = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
ext = os.path.splitext(src)[1].lower()
if ext == ".fbx":
    bpy.ops.import_scene.fbx(filepath=src)
elif ext in (".glb", ".gltf"):
    bpy.ops.import_scene.gltf(filepath=src)
elif ext == ".obj":
    bpy.ops.wm.obj_import(filepath=src)
elif ext == ".dae":
    bpy.ops.wm.collada_import(filepath=src)
for o in list(bpy.data.objects):
    if o.animation_data:
        o.animation_data_clear()
    if o.type == "ARMATURE":
        o.data.pose_position = "REST"
bpy.context.view_layer.update()
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
dg = bpy.context.evaluated_depsgraph_get()
for o in meshes:  # bake the rest-pose shape (armature at rest, shape keys at their current values) into the mesh
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    o.modifiers.clear()
    o.shape_key_clear() if o.data.shape_keys else None
    o.data = me
    mw = o.matrix_world.copy()
    o.parent = None
    o.matrix_world = mw
    o.vertex_groups.clear()
for o in list(bpy.data.objects):
    if o.type != "MESH":
        bpy.data.objects.remove(o)
os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
bpy.ops.export_scene.fbx(filepath=dst, use_selection=False, object_types={"MESH"}, add_leaf_bones=False,
                         bake_anim=False, path_mode="COPY", embed_textures=True)
print("@@OK", dst, len(meshes))
