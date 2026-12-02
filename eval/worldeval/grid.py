"""Build a shared 0.2 m voxel grid (grid.json) for a scene from site bounds and triangle heights.
    python3 eval/worldeval/grid.py S1_001 [...] [--gt-margin M] [--force]"""
import json, sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
H, Z0, ZMAX = 0.2, -1.0, 300.0
ROOT = pathlib.Path(__file__).resolve().parents[2]
args = sys.argv[1:]; MARGIN = float(args[args.index("--gt-margin") + 1]) if "--gt-margin" in args else None; FORCE = "--force" in args
for s in [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--gt-margin")]:
    O = ROOT / f"data/worldeval/{s}"
    if (O / "grid.json").exists() and not FORCE: print(s, "grid.json kept"); continue
    x0, y0, x1, y1 = __import__("s5prep").readable(s)["site"]["bounds"]
    files = [O / "export/gt.npz"] if MARGIN is not None else sorted((O / "export").glob("*.npz"))
    zt = max(float(np.load(f)["V"][..., 2].max()) if len(np.load(f)["V"]) else 0.0 for f in files)
    top = min(ZMAX, zt + (MARGIN if MARGIN is not None else 1.0))
    dims = [int(np.ceil((x1 - x0) / H)), int(np.ceil((y1 - y0) / H)), int(np.ceil((top - Z0) / H))]
    json.dump({"scene": s, "lo": [x0, y0, Z0], "dims": dims, "h": H, "z_top": round(zt, 2), **({"gt_margin": MARGIN} if MARGIN is not None else {})}, open(O / "grid.json", "w"))
    print(s, dims, f"{np.prod(dims) / 1e6:.0f} M voxels")
