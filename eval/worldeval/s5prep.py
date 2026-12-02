"""Helpers for S5 natural-scene metadata (`readable.json` lookup and dry-channel BEV mask).
    python3 eval/worldeval/s5prep.py S5_001 [...]"""
import sys, json, pathlib, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
GT_DIR = ROOT / "data/bench-formal-gt"
GT_BLEND = {}   # internal only (the S5 GT .blend paths); evaluation does not need them
DRY = ("S5_001", "S5_010")

def is_nature(s):
    return s.startswith("S5_")

def readable(s):
    """the readable.json of a scene: data/gt_readable/<S> (S1-S4), else data/worldeval/<S> (S5, written here)."""
    f = ROOT / f"data/gt_readable/{s}/readable.json"
    return json.load(open(f if f.exists() else ROOT / f"data/worldeval/{s}/readable.json"))

def gt_valley(s, g, cell=1.0):
    """bool (ny, nx) BEV mask on the bev3 grid (grid.json lo, cell size): the GT's dry channel (wash paths), empty if wet."""
    nx, ny = int(np.ceil(g["dims"][0] * g["h"] / cell)), int(np.ceil(g["dims"][1] * g["h"] / cell))
    m = np.zeros((ny, nx), bool)
    if s not in DRY: return m
    sg = json.load(open(GT_DIR / f"{s}_T1/scene_graph.json")); x0, y0 = g["lo"][:2]
    X, Y = np.meshgrid(x0 + (np.arange(nx) + .5) * cell, y0 + (np.arange(ny) + .5) * cell)
    for p in sg["paths"]:
        if p.get("kind") != "wash": continue
        pts = np.array([q[:2] for q in p["centerline"]], float); d = np.full(X.shape, 1e9)
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a; t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / max(ab @ ab, 1e-9), 0, 1)
            d = np.minimum(d, np.hypot(X - a[0] - t * ab[0], Y - a[1] - t * ab[1]))
        m |= d <= p.get("width_m", 3) / 2
    return m

if __name__ == "__main__":
    for s in sys.argv[1:]:
        sg = json.load(open(GT_DIR / f"{s}_T1/scene_graph.json")); it = json.load(open(GT_DIR / f"{s}_T1/gt_items.json"))["items"]
        O = ROOT / f"data/worldeval/{s}"; O.mkdir(parents=True, exist_ok=True)
        r = {"scene": s, "site": {"bounds": sg["site"]["bounds"]}, "units": [{"name": u["name"], "category": "object", "role": u.get("role")} for u in it],
             "nature": True, "dry": s in DRY, "class_names": {"building": "channel"}, "gt_blend": (json.load(open(O / "readable.json")).get("gt_blend") if (O / "readable.json").exists() else None) or GT_BLEND[s],
             "wash_paths": [{"width_m": p.get("width_m")} for p in sg["paths"] if p.get("kind") == "wash"]}
        json.dump(r, open(O / "readable.json", "w"), indent=1)
        print(s, "readable", r["site"]["bounds"], len(r["units"]), "units", "dry" if r["dry"] else "wet", r["wash_paths"])
