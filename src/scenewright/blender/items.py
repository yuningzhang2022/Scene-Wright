"""A scene as the scorer reads it, inside Blender 4.5: items measured from their geometry (scene format sw4-scene-v1).

An item is a root object (no parent, not hidden from rendering) with its parts (children, recursively; a collection
instance's objects count as parts). Roots carry sw_category (an object category, plus sw_type on natural scenes) or sw_ground (a ground kind);
untagged roots with geometry are listed as "untagged" and not scored. Every number comes from the evaluated
geometry's bounding boxes (modifiers applied), the same way for GT (linked asset instances) and for an agent's
scene (anything it built), so the two are measured alike:

  bbox_min / bbox_max   world-axis box of all parts
  footprint             the min-area rectangle around the parts' boxes seen from above: centre, long, short, angle
  base_z / top_z        the box's bottom and top
  yaw_deg               the root's rotation about +Z (an item's front faces its local -Y)
"""

from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector
from mathutils.geometry import convex_hull_2d

GEOMETRY = {"MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES", "POINTCLOUD", "VOLUME"}
SCHEMA = "sw4-scene-v1"


def _top(ob):
    while ob.parent is not None:
        ob = ob.parent
    return ob


def corners_by_root(scene=None) -> dict[str, list[Vector]]:
    """Root name -> world corners of the evaluated bounding boxes of every part with geometry, from the depsgraph's
    object instances: collection instances, geometry-nodes instances and particles included, each at the matrix
    Blender renders it at (a linked asset's stored matrix_world can be stale; the evaluated one never is)."""
    dg = bpy.context.evaluated_depsgraph_get()
    out: dict[str, list[Vector]] = {}
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in GEOMETRY:
            continue
        src = inst.parent.original if inst.is_instance and inst.parent is not None else ob.original
        root = _top(src)
        if root.hide_render or (not inst.is_instance and ob.original.hide_render):
            continue
        mw = inst.matrix_world.copy()
        out.setdefault(root.name, []).extend(mw @ Vector(c) for c in ob.bound_box)
    return out


def footprint(pts2) -> dict:
    hull = [pts2[i] for i in convex_hull_2d(pts2)] if len(pts2) >= 3 else pts2
    xs, ys = [p[0] for p in pts2], [p[1] for p in pts2]
    best = ((max(xs) - min(xs)) * (max(ys) - min(ys)), 0.0, max(xs) - min(xs), max(ys) - min(ys),
            ((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2))
    for i in range(len(hull)):
        p, q = hull[i], hull[(i + 1) % len(hull)]
        if p == q:
            continue
        a = math.atan2(q[1] - p[1], q[0] - p[0])
        c, s = math.cos(-a), math.sin(-a)
        rx = [x * c - y * s for x, y in hull]
        ry = [x * s + y * c for x, y in hull]
        area = (max(rx) - min(rx)) * (max(ry) - min(ry))
        if area < best[0] - 1e-9:
            mx, my = (max(rx) + min(rx)) / 2, (max(ry) + min(ry)) / 2
            cc, ss = math.cos(a), math.sin(a)
            best = (area, a, max(rx) - min(rx), max(ry) - min(ry), (mx * cc - my * ss, mx * ss + my * cc))
    _, a, L, W, ctr = best
    if L < W:
        L, W, a = W, L, a + math.pi / 2
    ang = (math.degrees(a) + 90) % 180 - 90
    return {"centre": [round(ctr[0], 4), round(ctr[1], 4)], "long": round(L, 4), "short": round(W, 4), "angle_deg": round(ang, 3)}


def record(root, pts: list[Vector] | None = None) -> dict | None:
    if pts is None:
        pts = corners_by_root().get(root.name, [])
    if not pts:
        return None
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    rec = {
        "name": root.name,
        "bbox_min": [round(v, 4) for v in lo], "bbox_max": [round(v, 4) for v in hi],
        "footprint": footprint([(p.x, p.y) for p in pts]),
        "base_z": round(lo[2], 4), "top_z": round(hi[2], 4),
        "yaw_deg": round(math.degrees(root.matrix_world.to_euler().z), 3),
        "parts": len(pts) // 8,
    }
    for k in ("sw_category", "sw_type", "sw_ground", "sw_id", "sw_asset"):
        if k in root.keys():
            rec[k.removeprefix("sw_")] = str(root[k])
    return rec


def extract(scene=None) -> dict:
    sc = scene or bpy.context.scene
    items, ground, untagged = [], [], []
    pts = corners_by_root(sc)
    for ob in sc.objects:
        if ob.parent is not None or ob.hide_render or ob.type in ("CAMERA", "LIGHT"):
            continue
        rec = record(ob, pts.get(ob.name, []))
        if rec is None:
            continue
        if "ground" in rec:
            ground.append(rec)
        elif "category" in rec:
            items.append(rec)
        else:
            untagged.append(rec)
    return {"schema": SCHEMA, "items": items, "ground": ground, "untagged": untagged}
