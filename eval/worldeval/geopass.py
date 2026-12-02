"""Plain-material geometry passes (depth, normal, object index) for L3 evaluation in Blender.
    blender -b --factory-startup --disable-autoexec X.blend -P eval/worldeval/geopass.py -- CAMERAS.json OUTDIR [--only nv]"""
import sys, json, os, time, bpy, bmesh, numpy as np
from mathutils import Matrix
a = sys.argv[sys.argv.index("--") + 1:]; cams, out = json.load(open(a[0])), a[1]; os.makedirs(out, exist_ok=True)
only = a[a.index("--only") + 1] if "--only" in a else ""
sc = bpy.context.scene
def root(o):
    while o.parent: o = o.parent
    return o
for o in sc.objects:
    if o.type in ("CAMERA", "LIGHT") or root(o).name == "G-context": o.hide_render = True
    o.pass_index = 0
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctxcrop; ctxcrop.crop(a)
me = bpy.data.meshes.new("we_context"); bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=3000); bm.to_mesh(me); bm.free()
po = bpy.data.objects.new("we_context", me); po.location.z = -0.05; po.pass_index = 1; sc.collection.objects.link(po)
plain = bpy.data.materials.new("we_plain"); plain.use_nodes = True
vl = bpy.context.view_layer; vl.material_override = plain
cd = bpy.data.cameras.new("we_cam"); co = bpy.data.objects.new("we_cam", cd); sc.collection.objects.link(co); sc.camera = co
sc.render.engine = "CYCLES"; prefs = bpy.context.preferences.addons["cycles"].preferences
for dev in ("OPTIX", "CUDA"):
    prefs.compute_device_type = dev; prefs.get_devices()
    if any(d.type == dev for d in prefs.devices): break
for d in prefs.devices: d.use = d.type == dev
sc.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"; sc.cycles.samples = 1; sc.cycles.use_denoising = False; sc.cycles.seed = 0
sc.cycles.use_adaptive_sampling = False; sc.cycles.filter_width = 0.01; sc.cycles.max_bounces = 0
sc.render.use_persistent_data = True; sc.render.resolution_percentage = 100; sc.render.film_transparent = True
vl.use_pass_z = True; vl.use_pass_normal = True; vl.use_pass_object_index = True
sc.use_nodes = True; nt = sc.node_tree
for n in list(nt.nodes): nt.nodes.remove(n)
rl = nt.nodes.new("CompositorNodeRLayers"); rl.scene = sc; rl.layer = vl.name; comp = nt.nodes.new("CompositorNodeComposite"); nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
fo = nt.nodes.new("CompositorNodeOutputFile"); fo.base_path = os.path.join(out, "_exr"); fo.format.file_format = "OPEN_EXR"; fo.format.color_depth = "32"; fo.format.color_mode = "RGBA"
fo.file_slots.clear()
for nm, src in (("depth", "Depth"), ("normal", "Normal"), ("index", "IndexOB")): fo.file_slots.new(nm); nt.links.new(rl.outputs[src], fo.inputs[-1])
sc.render.use_compositing = True; os.makedirs(fo.base_path, exist_ok=True); sc.render.image_settings.file_format = "PNG"
def read_exr(path, w, h):
    img = bpy.data.images.load(path, check_existing=False); img.colorspace_settings.name = "Non-Color"
    px = np.empty(w * h * 4, np.float32); img.pixels.foreach_get(px); bpy.data.images.remove(img); return px.reshape(h, w, 4)[::-1]
for c in cams:
    if only and not c["name"].startswith(only): continue
    fz = os.path.join(out, c["name"] + ".npz")
    if os.path.exists(fz): continue
    co.matrix_world = Matrix(c["matrix_world"]); cd.lens = c["lens_mm"]; cd.sensor_width = c["sensor_width_mm"]; cd.sensor_fit = "HORIZONTAL"; cd.clip_start, cd.clip_end = 0.1, 5000
    w, h = c["width"], c["height"]; sc.render.resolution_x, sc.render.resolution_y = w, h; sc.render.filepath = os.path.join(fo.base_path, "_beauty.png"); sc.frame_set(1)
    t = time.time(); bpy.ops.render.render(write_still=True)
    ex = lambda nm: os.path.join(fo.base_path, f"{nm}0001.exr")
    z = read_exr(ex("depth"), w, h)[..., 0]; nrm = read_exr(ex("normal"), w, h)[..., :3]; idx = read_exr(ex("index"), w, h)[..., 0]
    fx = cd.lens / cd.sensor_width * w; u = (np.arange(w) + 0.5 - w / 2) / fx; v = (np.arange(h) + 0.5 - h / 2) / fx
    ray = np.sqrt(1 + u[None, :] ** 2 + v[:, None] ** 2); depth = np.where(z < 1e9, z * ray, 0.0).astype(np.float32); ctx = idx > 0.5
    np.savez_compressed(fz, depth=np.where(ctx, 0.0, depth), normal=nrm.astype(np.float16), ctx=ctx, depth_raw=depth)
    for nm in ("depth", "normal", "index"): os.remove(ex(nm))
    print("GEO", c["name"], f"{time.time() - t:.1f}s hit {float((depth > 0).mean()):.3f}", flush=True)
print("GEO_DONE", out, flush=True)
