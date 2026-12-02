"""Cameras and renders, inside Blender 4.5: the inputs, the agents' render_view and the scorer all use this.

A camera is a dict (schema sw4-camera-v1): width, height, lens_mm, sensor_width_mm (sensor fit horizontal),
clip_start/clip_end, position, matrix_world (camera to world, Blender's convention: looks down -Z, +Y up),
and, for readers who think in pixels, K (OpenCV intrinsics) and world_to_camera_cv (3x4 [R|t], OpenCV axes:
x right, y down, z forward).
Renders are Cycles on the GPU (OptiX), the pack's colour settings (AgX), seed 0.
"""

from __future__ import annotations

import glob
import math
import os
import shutil
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector

SENSOR_W = 36.0
CV_FROM_BLENDER = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))


def look_matrix(position, target, roll_deg: float = 0.0) -> Matrix:
    pos, tgt = Vector(position), Vector(target)
    quat = (tgt - pos).to_track_quat("-Z", "Y")
    m = Matrix.Translation(pos) @ quat.to_matrix().to_4x4()
    if roll_deg:
        m = m @ Matrix.Rotation(math.radians(roll_deg), 4, "Z")
    return m


def spec(name: str, matrix: Matrix, width: int, height: int, lens_mm: float, clip_end: float = 2000.0, **extra) -> dict:
    fx = lens_mm / SENSOR_W * width
    w2c = CV_FROM_BLENDER @ matrix.inverted()
    return {
        "schema": "sw4-camera-v1", "name": name, "width": width, "height": height, "lens_mm": round(lens_mm, 4),
        "sensor_width_mm": SENSOR_W, "clip_start": 0.1, "clip_end": clip_end,
        "position": [round(v, 4) for v in matrix.translation],
        "forward": [round(v, 5) for v in (matrix.to_3x3() @ Vector((0, 0, -1)))],
        "matrix_world": [[round(v, 6) for v in row] for row in matrix],
        "K": [[round(fx, 3), 0.0, width / 2], [0.0, round(fx, 3), height / 2], [0.0, 0.0, 1.0]],
        "hfov_deg": round(math.degrees(2 * math.atan(SENSOR_W / 2 / lens_mm)), 3),
        "world_to_camera_cv": [[round(v, 6) for v in w2c[i]] for i in range(3)],
        **extra,
    }


def camera_object(cam: dict, name: str = "sw4_camera"):
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        bpy.context.scene.collection.objects.link(ob)
    data = ob.data
    data.type = "PERSP"
    data.lens, data.sensor_width, data.sensor_fit = cam["lens_mm"], cam.get("sensor_width_mm", SENSOR_W), "HORIZONTAL"
    data.clip_start, data.clip_end = cam.get("clip_start", 0.1), cam.get("clip_end", 2000.0)
    ob.matrix_world = Matrix(cam["matrix_world"])
    return ob


_ready: dict = {}


def gpu() -> bool:
    """Cycles' preferences: OptiX (else CUDA) with every GPU; whether there is one."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dt in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dt
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == dt for d in prefs.devices):
            break
    for d in prefs.devices:
        d.use = d.type != "CPU"
    return any(d.use for d in prefs.devices)


def gpu_defaults(sc) -> None:
    """Configure a fresh scene to use Cycles on GPU with GPU OpenImageDenoise when available."""
    on = gpu()
    sc.render.engine = "CYCLES"
    sc.cycles.device = "GPU" if on else "CPU"
    sc.cycles.denoising_use_gpu = on


def setup(samples: int = 32, denoise: bool = True) -> None:
    """Render settings; the device and engine once per process (touching them again makes Cycles rebuild its scene)."""
    sc = bpy.context.scene
    if sc.cycles.samples != samples:
        sc.cycles.samples = samples
    if sc.cycles.use_denoising != denoise:
        sc.cycles.use_denoising = denoise
    if _ready.get("scene") == sc.name:
        return
    _ready["scene"] = sc.name
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.seed = 0
    sc.cycles.use_denoising = denoise
    sc.render.use_persistent_data = True
    sc.render.film_transparent = False
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "AgX"
    sc.cycles.device = "GPU" if gpu() else "CPU"
    sc.cycles.denoising_use_gpu = sc.cycles.device == "GPU"
    if denoise:
        try:
            sc.cycles.denoiser = "OPENIMAGEDENOISE"
        except TypeError:
            pass


def _passes(enable: bool) -> None:
    sc = bpy.context.scene
    if _ready.get("passes") == enable:
        return
    _ready["passes"] = enable
    vl = sc.view_layers[0]
    vl.use_pass_z = enable
    vl.use_pass_object_index = enable
    sc.use_nodes = enable
    if not enable:
        return
    nt = sc.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], comp.inputs["Image"])
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.name = "sw4_passes"
    fo.format.file_format, fo.format.color_depth, fo.format.color_mode = "OPEN_EXR", "32", "RGB"
    fo.file_slots.clear()
    for name in ("Depth", "IndexOB"):
        fo.file_slots.new(name)
        nt.links.new(rl.outputs[name], fo.inputs[name])


def _read_exr(path: str) -> np.ndarray:
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    a = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, 0]  # top row first
    bpy.data.images.remove(img)
    return a


def render(cam: dict, rgb_path: str | None, samples: int = 32, passes: bool = False, denoise: bool = True) -> dict:
    """Render cam; RGB to rgb_path (PNG) when given; with passes, also depth (m along the view axis, inf where
    nothing) and the object index (int32), returned as arrays."""
    sc = bpy.context.scene
    setup(samples, denoise)
    sc.camera = camera_object(cam)
    if (sc.render.resolution_x, sc.render.resolution_y) != (cam["width"], cam["height"]):
        sc.render.resolution_x, sc.render.resolution_y = cam["width"], cam["height"]
    jpeg = bool(rgb_path) and rgb_path.lower().endswith((".jpg", ".jpeg"))
    sc.render.image_settings.file_format = "JPEG" if jpeg else "PNG"
    sc.render.image_settings.color_mode = "RGB"
    if jpeg:
        sc.render.image_settings.quality = 90
    _passes(passes)
    tmp = tempfile.mkdtemp(prefix="sw4_")
    if passes:
        sc.node_tree.nodes["sw4_passes"].base_path = tmp + "/"
    sc.render.filepath = rgb_path or os.path.join(tmp, "rgb.png")
    bpy.ops.render.render(write_still=True)
    out = {"rgb": sc.render.filepath}
    if passes:
        depth = _read_exr(glob.glob(os.path.join(tmp, "Depth*.exr"))[0])
        index = _read_exr(glob.glob(os.path.join(tmp, "IndexOB*.exr"))[0])
        depth[depth > 1e9] = np.inf
        out["depth"], out["index"] = depth, np.rint(index).astype(np.int32)
    if not rgb_path:
        out["rgb"] = None
    shutil.rmtree(tmp, ignore_errors=True)
    return out
