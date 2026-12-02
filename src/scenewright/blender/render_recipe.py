"""Benchmark lighting and Cycles render recipe shared by the agent render_view tool and evaluator.

Two lighting modes:
  - "aerial": soft sun + Nishita physical sky (oblique views, video frames, start scene)
  - "ortho":  uniform sky, no sun, no shadows (top-down map view)

    import render_recipe as R
    R.apply(bpy.context.scene, "aerial")
    R.describe("aerial")
"""
import math
import bpy

RECIPE = "sw4-light-v3"
SUN_ELEVATION, SUN_AZIMUTH, SUN_ANGLE = 65.0, 235.0, 30.0   # deg; azimuth as Blender's sun rotation about Z
SUN_STRENGTH, SKY_SUN_INTENSITY = 2.5, 0.4                 # W/m2 of the sun lamp; Nishita sky's own sun
ORTHO_SKY, ORTHO_STRENGTH = (0xD8, 0xDC, 0xE0), 1.2        # the uniform sky of the map view
EXPOSURE = {"aerial": -2.0, "ortho": 2.0}  # v3: aerial 0.3 -> -2.0 (2.3 stops), the map view unchanged
LOOK = {"aerial": "AgX - Medium Low Contrast", "ortho": "AgX - Medium High Contrast"}
SAMPLES, DENOISE = 32, True
JPEG_QUALITY = 90


def _srgb(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _clear_lights(sc):
    for o in list(sc.objects):
        if o.type == "LIGHT":
            o.hide_render = True
    for o in list(sc.objects):
        if o.name.startswith("sw4_light_"):
            bpy.data.objects.remove(o, do_unlink=True)


def world_aerial():
    w = bpy.data.worlds.new("sw4_sky_aerial"); w.use_nodes = True; nt = w.node_tree; bg = nt.nodes["Background"]
    sky = nt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "NISHITA"
    sky.sun_elevation = math.radians(SUN_ELEVATION); sky.sun_rotation = math.radians(SUN_AZIMUTH); sky.sun_intensity = SKY_SUN_INTENSITY
    nt.links.new(sky.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = 1.0
    return w


def world_ortho():
    w = bpy.data.worlds.new("sw4_sky_ortho"); w.use_nodes = True; bg = w.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*[_srgb(c) for c in ORTHO_SKY], 1.0); bg.inputs[1].default_value = ORTHO_STRENGTH
    return w


def sun(sc):
    ld = bpy.data.lights.new("sw4_light_sun", "SUN"); ld.energy = SUN_STRENGTH; ld.angle = math.radians(SUN_ANGLE)
    lo = bpy.data.objects.new("sw4_light_sun", ld); sc.collection.objects.link(lo)
    lo.rotation_euler = (math.radians(90.0 - SUN_ELEVATION), 0.0, math.radians(SUN_AZIMUTH))
    return lo


def colour(sc, kind):
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = LOOK[kind]
    except Exception:
        pass
    sc.view_settings.exposure = EXPOSURE[kind]


def cycles(sc, samples=SAMPLES):
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
        prefs.compute_device_type = dev; prefs.get_devices()
        if any(d.type == dev for d in prefs.devices):
            break
    for d in prefs.devices:
        d.use = d.type == dev
    sc.cycles.device = "GPU" if any(d.use for d in prefs.devices) else "CPU"
    sc.cycles.samples = samples; sc.cycles.use_denoising = DENOISE; sc.cycles.seed = 0
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.denoising_use_gpu = sc.cycles.device == "GPU"
    sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.05
    sc.render.film_transparent = False


def apply(sc, kind, samples=SAMPLES, engine=True):
    """Lights, world, colour management (and Cycles unless engine=False) for one kind of input."""
    assert kind in ("aerial", "ortho")
    _clear_lights(sc)
    sc.world = world_aerial() if kind == "aerial" else world_ortho()
    if kind == "aerial":
        sun(sc)
    colour(sc, kind)
    if engine:
        cycles(sc, samples)


def describe(kind):
    d = {"recipe": RECIPE, "kind": kind, "exposure": EXPOSURE[kind], "look": LOOK[kind]}
    if kind == "aerial":
        d.update({"sun_elevation_deg": SUN_ELEVATION, "sun_azimuth_deg": SUN_AZIMUTH, "sun_angle_deg": SUN_ANGLE, "sky": "nishita"})
    else:
        d.update({"sun": None, "sky": "uniform #%02X%02X%02X x %.1f" % (*ORTHO_SKY, ORTHO_STRENGTH), "shadows": False})
    return d
