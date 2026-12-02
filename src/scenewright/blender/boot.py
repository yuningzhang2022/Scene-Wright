"""Blender-side RPC service (runs inside the blender container on 127.0.0.1:SW_BLENDER_PORT).

Accepts one JSON request per line from the MCP proxy and replies with one JSON line:
    exec    {code, step}          execute agent Python in a persistent bpy namespace
    state   {}                    extract scene roots, categories, and footprints
    info    {}                    summarize scene for get_scene_info
    object  {name}                inspect one object for get_object_info
    render  {camera, path, kind}  render Cycles still under benchmark scoring lighting
    save    {path}                save a copy of the open .blend
"""

import contextlib
import faulthandler
import io
import json
import math
import os
import socket
import sys
import time
import traceback

import bpy

sys.path.insert(0, os.environ.get("SW4_CODE_PARENT", "/opt/scenewright"))
from scenewright.blender import items, render  # noqa: E402
from scenewright.blender import render_recipe as recipe  # noqa: E402

PORT = int(os.environ.get("SW_BLENDER_PORT", "9876"))
OUT_LIMIT = 20000
NS = {"bpy": bpy, "math": math, "__name__": "__agent__"}


def clip(s: str) -> str:
    return s if len(s) <= OUT_LIMIT else s[: OUT_LIMIT // 2] + f"\n... [{len(s) - OUT_LIMIT} characters cut] ...\n" + s[-OUT_LIMIT // 2:]


def op_exec(req):
    out, err = io.StringIO(), io.StringIO()
    t0 = time.time()
    error = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            exec(compile(req["code"], f"<execute_python step {req.get('step', 0)}>", "exec"), NS)
        except BaseException:  # noqa: BLE001 — the agent sees its own errors, SystemExit included
            error = traceback.format_exc()
    try:
        bpy.context.view_layer.update()
    except Exception:  # noqa: BLE001
        pass
    return {"ok": error is None, "stdout": clip(out.getvalue()), "stderr": clip(err.getvalue()),
            "error": clip(error) if error else None, "seconds": round(time.time() - t0, 3)}


def op_info(req):
    st = items.extract()
    by = {}
    for r in st["items"]:
        by[r["category"]] = by.get(r["category"], 0) + 1
    allb = st["items"] + st["ground"] + st["untagged"]
    ext = None
    if allb:
        ext = {"min": [round(min(r["bbox_min"][i] for r in allb), 2) for i in range(3)],
               "max": [round(max(r["bbox_max"][i] for r in allb), 2) for i in range(3)]}
    brief = lambda r: {"name": r["name"], "centre": r["footprint"]["centre"], "size": [r["footprint"]["long"], r["footprint"]["short"],  # noqa: E731
                                                                                  round(r["top_z"] - r["base_z"], 3)],
                       "base_z": r["base_z"], "yaw_deg": r["yaw_deg"]}
    return {
        "objects": len(bpy.context.scene.objects), "items_by_category": by, "extent": ext,
        "items": [{"category": r["category"], **({"type": r["type"]} if "type" in r else {}), **brief(r)} for r in st["items"][:400]],
        "items_listed": min(400, len(st["items"])), "items_total": len(st["items"]),
        "ground": [{"kind": r["ground"], **brief(r)} for r in st["ground"][:200]],
        "untagged_roots": [r["name"] for r in st["untagged"][:100]],
        "lights": [o.name for o in bpy.context.scene.objects if o.type == "LIGHT"],
        "units": {"system": bpy.context.scene.unit_settings.system, "scale_length": bpy.context.scene.unit_settings.scale_length},
    }


def op_object(req):
    ob = bpy.data.objects.get(req["name"])
    if ob is None:
        return {"error": f"no object named {req['name']!r}"}
    rec = {
        "name": ob.name, "type": ob.type, "parent": ob.parent.name if ob.parent else None,
        "children": [c.name for c in ob.children][:100], "location": [round(v, 4) for v in ob.location],
        "rotation_euler_deg": [round(math.degrees(v), 3) for v in ob.rotation_euler], "scale": [round(v, 4) for v in ob.scale],
        "dimensions": [round(v, 4) for v in ob.dimensions], "hide_render": ob.hide_render,
        "custom_properties": {k: str(ob[k]) for k in ob.keys() if not k.startswith("_")},
        "collections": [c.name for c in ob.users_collection],
    }
    if ob.type == "MESH":
        rec.update(vertices=len(ob.data.vertices), faces=len(ob.data.polygons),
                   materials=[m.name if m else None for m in ob.data.materials], modifiers=[m.type for m in ob.modifiers])
    top = ob
    while top.parent is not None:
        top = top.parent
    rec["item"] = items.record(top)
    return rec


def _scoring_rules(kind: str = "aerial", exposure: float | None = None):
    """Temporarily apply benchmark scoring render rules (zero emission, no compositing, hide user
    lights, apply benchmark sky/sun/AgX colour management, add context plane) and return a restore callback."""
    undo, sc = [], bpy.context.scene
    trees = [m.node_tree for m in bpy.data.materials if m.use_nodes and m.node_tree]
    trees += [g for g in bpy.data.node_groups if g.bl_idname == "ShaderNodeTree"]
    for nt in trees:
        for n in nt.nodes:
            sock = n.inputs.get("Strength") if n.bl_idname == "ShaderNodeEmission" else (
                n.inputs.get("Emission Strength") if n.bl_idname == "ShaderNodeBsdfPrincipled" else None)
            if sock is None or (not sock.is_linked and sock.default_value == 0):
                continue
            undo.append((nt, sock, sock.default_value, [l.from_socket for l in sock.links]))
            for l in list(sock.links):
                nt.links.remove(l)
            sock.default_value = 0.0
    comp, use_comp = sc.use_nodes, sc.render.use_compositing
    sc.use_nodes, sc.render.use_compositing = False, False
    lights = [(o, o.hide_render) for o in sc.objects if o.type == "LIGHT"]
    for o, _ in lights:
        o.hide_render = True
    vs = sc.view_settings
    view = (vs.view_transform, vs.look, vs.exposure, vs.gamma, vs.use_curve_mapping, sc.display_settings.display_device,
            sc.sequencer_colorspace_settings.name, sc.render.film_transparent)
    world = sc.world
    denoiser = sc.cycles.denoiser
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    device = (sc.cycles.device, sc.cycles.denoising_use_gpu)
    if render.gpu() and device != ("GPU", True):
        sc.cycles.device, sc.cycles.denoising_use_gpu = "GPU", True
    sc.world = recipe.world_ortho() if kind == "ortho" else recipe.world_aerial()
    temp = [sc.world]
    sun = recipe.sun(sc) if kind != "ortho" else None
    sc.display_settings.display_device = "sRGB"
    vs.gamma, vs.use_curve_mapping, sc.render.film_transparent = 1.0, False, False
    recipe.colour(sc, kind)
    if exposure is not None:
        vs.exposure = float(exposure)
    me = bpy.data.meshes.new("sw4_render_context")
    me.from_pydata([(-3000, -3000, 0), (3000, -3000, 0), (3000, 3000, 0), (-3000, 3000, 0)], [], [(0, 1, 2, 3)])
    plane = bpy.data.objects.new("sw4_render_context", me)
    plane.location.z = -0.05  # Surroundings plane 5 cm below the road surface
    sc.collection.objects.link(plane)
    mat = bpy.data.materials.new("sw4_render_context")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.07, 0.07, 0.068, 1)
    bsdf.inputs["Roughness"].default_value = 0.9
    me.materials.append(mat)

    def restore():
        bpy.data.objects.remove(plane)
        bpy.data.meshes.remove(me)
        bpy.data.materials.remove(mat)
        if sun is not None:
            ld = sun.data
            bpy.data.objects.remove(sun)
            bpy.data.lights.remove(ld)
        sc.world = world
        sc.cycles.denoiser = denoiser
        if (sc.cycles.device, sc.cycles.denoising_use_gpu) != device:
            sc.cycles.device, sc.cycles.denoising_use_gpu = device
        for w in temp:
            bpy.data.worlds.remove(w)
        (vs.view_transform, vs.look, vs.exposure, vs.gamma, vs.use_curve_mapping, sc.display_settings.display_device,
         sc.sequencer_colorspace_settings.name, sc.render.film_transparent) = view
        for o, h in lights:
            o.hide_render = h
        sc.use_nodes, sc.render.use_compositing = comp, use_comp
        for nt, sock, val, srcs in undo:
            sock.default_value = val
            for fs in srcs:
                nt.links.new(fs, sock)
    return restore


def op_render(req):
    os.makedirs(os.path.dirname(req["path"]), exist_ok=True)
    keep = bpy.context.scene.camera
    t0 = time.time()
    cam = req["camera"]
    if "matrix_world" not in cam:  # render_view's own camera: position and look_at
        lk = cam["look"]
        cam = render.spec("custom", render.look_matrix(lk["position"], lk["look_at"]), cam["width"], cam["height"],
                          cam["lens_mm"], clip_end=cam.get("clip_end", 5000.0))
    restore = _scoring_rules(req.get("kind", "aerial"), req.get("exposure"))
    try:
        render.render(cam, req["path"], samples=int(req.get("samples", 16)))
    finally:
        restore()
    cam = bpy.data.objects.get("sw4_camera")
    if cam is not None:
        bpy.data.objects.remove(cam)
    bpy.context.scene.camera = keep
    return {"path": req["path"], "seconds": round(time.time() - t0, 2)}


def op_save(req):
    os.makedirs(os.path.dirname(req["path"]), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=req["path"], copy=True, compress=True, relative_remap=False)
    return {"path": req["path"]}


OPS = {"exec": op_exec, "state": lambda r: items.extract(), "info": op_info, "object": op_object,
       "render": op_render, "save": op_save}


def serve():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", PORT))
    srv.listen(4)
    print(f"SW4_BLENDER_READY {PORT}", flush=True)
    while True:
        conn, _ = srv.accept()
        f = conn.makefile("rwb")
        try:
            for line in f:
                req = None
                try:
                    req = json.loads(line)
                    print(f"SW4_OP begin {req.get('op')} {req.get('step', '-')}", flush=True)
                    res = OPS[req["op"]](req)
                except Exception:  # noqa: BLE001
                    res = {"error": traceback.format_exc()[-4000:]}
                finally:
                    if req is not None:
                        print("SW4_OP end", flush=True)
                f.write((json.dumps(res, ensure_ascii=False, default=str) + "\n").encode())
                f.flush()
        except (ConnectionError, OSError):
            pass
        finally:
            with contextlib.suppress(OSError):
                f.close()
                conn.close()


faulthandler.enable(all_threads=True)
if os.path.basename(bpy.data.filepath) != "restore.blend":  # the task's start scene: Cycles on the GPU; a restart (proxy/serve.py
    render.gpu_defaults(bpy.context.scene)                     # RESTORE) reopens the agent's last scene with its own settings
serve()
