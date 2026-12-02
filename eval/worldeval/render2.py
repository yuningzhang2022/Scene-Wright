"""Scoring appearance renders and depth/normal/index passes from held-out cameras in Blender.
    blender -b --factory-startup --disable-autoexec X.blend -P eval/worldeval/render2.py -- CAMERAS.json OUTDIR [--grey] [--only nv]"""
import sys, json, os, time, math, bpy, bmesh, numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_recipe as RR
a = sys.argv[sys.argv.index("--") + 1:]; cams, out = json.load(open(a[0])), a[1]; os.makedirs(out, exist_ok=True)
only = a[a.index("--only") + 1] if "--only" in a else ""
sc = bpy.context.scene
trees = [m.node_tree for m in bpy.data.materials if m.use_nodes and m.node_tree] + [g for g in bpy.data.node_groups if g.bl_idname == "ShaderNodeTree"]
nz = 0
for nt in trees:
    for n in nt.nodes:
        s = n.inputs.get("Strength") if n.bl_idname == "ShaderNodeEmission" else (n.inputs.get("Emission Strength") if n.bl_idname == "ShaderNodeBsdfPrincipled" else None)
        if s is None or (not s.is_linked and s.default_value == 0): continue
        for l in list(s.links): nt.links.remove(l)
        s.default_value = 0.0; nz += 1
print("SCORING_RULES emission zeroed", nz, flush=True)
# Remap external textures saved under /work in the container to <run>/work/ on the host.
run_dir = os.path.dirname(os.path.dirname(bpy.data.filepath)); remapped = []
for im in bpy.data.images:
    if im.packed_file is not None or im.source != "FILE" or not im.filepath_raw: continue
    pth = bpy.path.abspath(im.filepath_raw)
    if pth.startswith("/work/") and not os.path.exists(pth):
        q = os.path.join(run_dir, pth[1:])
        if os.path.exists(q): im.filepath = q; im.reload(); remapped.append(pth)
if remapped: print("REMAP /work textures", len(remapped), flush=True)
def root(o):
    while o.parent: o = o.parent
    return o
for o in sc.objects:
    if o.type in ("CAMERA", "LIGHT") or root(o).name == "G-context": o.hide_render = True
    o.pass_index = 0
import ctxcrop; ctxcrop.crop(a)
if "--grey" in a:
    gm = bpy.data.materials.new("we_grey"); gm.use_nodes = True; G = gm.node_tree.nodes["Principled BSDF"]
    G.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1); G.inputs["Roughness"].default_value = 0.8
    for o in bpy.data.objects:
        if o.type == "MESH": o.data.materials.clear(); o.data.materials.append(gm)
me = bpy.data.meshes.new("we_context"); bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=3000); bm.to_mesh(me); bm.free()
po = bpy.data.objects.new("we_context", me); po.location.z = -0.05; po.pass_index = 1; sc.collection.objects.link(po)
mat = bpy.data.materials.new("we_context"); mat.use_nodes = True; P = mat.node_tree.nodes["Principled BSDF"]
P.inputs["Base Color"].default_value = (0.07, 0.07, 0.068, 1); P.inputs["Roughness"].default_value = 0.9; me.materials.append(mat)
cd = bpy.data.cameras.new("we_cam"); co = bpy.data.objects.new("we_cam", cd); sc.collection.objects.link(co); sc.camera = co
sc.render.use_persistent_data = True; sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGB"; sc.render.resolution_percentage = 100
# passes: Z, Normal, IndexOB -> compositor File Output (EXR float, one file per pass per frame)
sc.render.engine = "CYCLES"; vl = bpy.context.view_layer; vl.use_pass_z = True; vl.use_pass_normal = True; vl.use_pass_object_index = True
bpy.context.view_layer.update(); sc.use_nodes = True; nt = sc.node_tree
for n in list(nt.nodes): nt.nodes.remove(n)
rl = nt.nodes.new("CompositorNodeRLayers"); rl.scene = sc; rl.layer = vl.name; print("RL outputs", [o.name for o in rl.outputs], flush=True); comp = nt.nodes.new("CompositorNodeComposite"); nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
fo = nt.nodes.new("CompositorNodeOutputFile"); fo.base_path = os.path.join(out, "_exr"); fo.format.file_format = "OPEN_EXR"; fo.format.color_depth = "32"; fo.format.color_mode = "RGBA"
try: fo.format.exr_codec = "ZIP"
except Exception: pass
slots = fo.file_slots; slots.clear()
for nm, src in (("depth", "Depth"), ("normal", "Normal"), ("index", "IndexOB")):
    slots.new(nm); nt.links.new(rl.outputs[src], fo.inputs[-1])
sc.render.use_compositing = True; os.makedirs(fo.base_path, exist_ok=True)

def read_exr(path, w, h):
    img = bpy.data.images.load(path, check_existing=False); img.colorspace_settings.name = "Non-Color"
    px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px); bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1]            # Blender stores bottom row first

DIRS = [Vector(d).normalized() for d in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
kind_now = None
for c in cams:
    if only and not c["name"].startswith(only): continue
    f = os.path.join(out, c["name"] + ".png"); fz = os.path.join(out, c["name"] + ".npz")
    if os.path.exists(f) and os.path.exists(fz): continue
    if c["kind"] != kind_now:
        RR.apply(sc, c["kind"]); kind_now = c["kind"]; sc.cycles.seed = 0; sc.use_nodes = True; sc.render.use_compositing = True
        if os.environ.get("TEX"): sc.render.use_simplify = True; sc.cycles.texture_limit_render = os.environ["TEX"]
    co.matrix_world = Matrix(c["matrix_world"]); cd.lens = c["lens_mm"]; cd.sensor_width = c["sensor_width_mm"]; cd.sensor_fit = "HORIZONTAL"
    cd.clip_start, cd.clip_end = 0.1, 5000
    w, h = c["width"], c["height"]; sc.render.resolution_x, sc.render.resolution_y = w, h; sc.render.filepath = f
    sc.frame_set(1)
    dg = bpy.context.evaluated_depsgraph_get(); p = co.matrix_world.translation
    clear = min([(hh[1] - p).length for hh in (sc.ray_cast(dg, p, d) for d in DIRS) if hh[0]] or [99.0])
    if clear < 0.3: print("BLOCKED", c["name"], f"{clear:.2f} m", flush=True)
    t = time.time(); bpy.ops.render.render(write_still=True)
    ex = lambda nm: os.path.join(fo.base_path, f"{nm}0001.exr")
    z = read_exr(ex("depth"), w, h)[..., 0]; nrm = read_exr(ex("normal"), w, h)[..., :3]; idx = read_exr(ex("index"), w, h)[..., 0]
    # Cycles' Z is the distance along the camera's -Z axis; the metric we want is the distance along each pixel's ray
    fx = cd.lens / cd.sensor_width * w; u = (np.arange(w) + 0.5 - w / 2) / fx; v = (np.arange(h) + 0.5 - h / 2) / fx
    ray = np.sqrt(1 + u[None, :] ** 2 + v[:, None] ** 2); depth = np.where(z < 1e9, z * ray, 0.0).astype(np.float32)
    ctx = idx > 0.5; depth_scene = np.where(ctx, 0.0, depth)      # the context plane does not count as a hit
    np.savez_compressed(fz, depth=depth_scene, normal=nrm.astype(np.float16), ctx=ctx, depth_raw=depth)
    for nm in ("depth", "normal", "index"): os.remove(ex(nm))
    print("RENDERED", c["name"], f"{time.time() - t:.1f}s hit {float((depth_scene > 0).mean()):.3f} ctx {float(ctx.mean()):.3f}", flush=True)
print("RENDER_DONE", out, flush=True)
