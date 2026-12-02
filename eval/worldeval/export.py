"""Export rendered triangles and root semantic classes from a Blender scene to NPZ.
    blender -b --factory-startup --disable-autoexec X.blend -P eval/worldeval/export.py -- OUT.npz [--gt] [--nature]"""
import bpy, sys, json, time, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
from scenewright import scene_format as F                                    # noqa: E402
a = sys.argv[sys.argv.index("--") + 1:]; out = a[0]; GT = "--gt" in a
NATURE = "--nature" in a
CI = {"ground": 0, "building": 1, "object": 2, "untagged": 3}
TYPE_KEY = "sw_type"

def nature_class(raw):
    v = str(raw).strip().lower()
    if v == "water": return "building"   # slot 1 = water in natural scenes
    if v in ("ground", "object"): return v
    c = F.coarse_class(raw)
    return "object" if c == "building" else c
t = time.time(); sc = bpy.context.scene
for o in sc.objects:
    if o.hide_render or o.type in ("CAMERA", "LIGHT"): o.hide_set(True)
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
scale = sc.unit_settings.scale_length if sc.unit_settings.system != "NONE" else 1.0

def tag_of(o):
    """(class, ignored, valley) from the nearest tagged object up the parent chain. Natural scenes (--nature): the GT's
    readable tags are sw_class ground / object, its water surface is the root named "water"; its context ring
    ("context_ground", untagged, flat at z = 0) is ground like any untagged GT part: inside the site rectangle it is the
    flat land the input images show around the channel band (the grid drops what lies outside); valley = sw_type
    "valley" on the tagged object or an ancestor."""
    val = False
    while o is not None:
        if o.get("sw_ignore"): return None, True, False
        if NATURE and str(o.get(TYPE_KEY, "")).strip().lower() == "valley": val = True
        if NATURE and GT and o.parent is None and o.name == "water": return "building", False, False
        for k in (F.KEY,) + F.LEGACY_KEYS + (("sw_class",) if NATURE else ()):   # the S5 GT is tagged with sw_class
            if k in o.keys():
                if NATURE:
                    p = o.parent
                    while p is not None and not val:
                        val = str(p.get(TYPE_KEY, "")).strip().lower() == "valley"; p = p.parent
                    return nature_class(o[k]), False, val
                return F.coarse_class(o[k]), False, False
        o = o.parent
    return "untagged", False, False

tris, cls, vals, cache, tagc = [], [], [], {}, {}
for inst in dg.object_instances:
    ob = inst.object
    if ob.type not in ("MESH", "CURVE", "FONT", "SURFACE", "META"): continue
    src = inst.parent.original if inst.is_instance and inst.parent is not None else ob.original
    if src.hide_render or src.hide_get(): continue
    if src.name not in tagc: tagc[src.name] = tag_of(src)
    c, ign, val = tagc[src.name]
    if ign: continue
    if GT and c == "untagged": c = "ground"
    key = ob.original.name
    if key not in cache:
        try: m = ob.to_mesh()
        except Exception: continue
        if m is None: continue
        m.calc_loop_triangles()
        v = np.empty(len(m.vertices) * 3, np.float32); m.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
        f = np.empty(len(m.loop_triangles) * 3, np.int32); m.loop_triangles.foreach_get("vertices", f)
        cache[key] = v[f.reshape(-1, 3)]; ob.to_mesh_clear()
    T = cache[key]
    if not len(T): continue
    M = np.array(inst.matrix_world, np.float32)
    v_ = bool(val and c == "ground"); c = "building" if v_ else c   # S5: the valley floor joins the water in the channel class
    tris.append((T @ M[:3, :3].T + M[:3, 3]) * scale); cls.append(np.full(len(T), CI[c], np.uint8)); vals.append(np.full(len(T), v_))
V = np.concatenate(tris) if tris else np.zeros((0, 3, 3), np.float32)
C = np.concatenate(cls) if cls else np.zeros(0, np.uint8)
VAL = np.concatenate(vals) if vals else np.zeros(0, bool)
summ = {"triangles": int(len(V)), "over_limit": bool(len(V) > F.MAX_TRIANGLES), "by_class": {k: int((C == i).sum()) for k, i in CI.items()},
        "contract": F.VERSION, "seconds": round(time.time() - t, 1)}
if NATURE: summ.update({"nature": True, "class_names": {"building": "channel"}, "valley_triangles": int(VAL.sum())})
np.savez(out, V=V, cls=C, summary=json.dumps(summ), **({"val": VAL} if NATURE else {}))
print("EXPORT", json.dumps(summ))
