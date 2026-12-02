"""Compute exterior-visible 0.2 m surface voxels by class on GPU (81 parallel ray directions).
    python3 eval/worldeval/seen.py SCENE NAME [NAME ...]"""
import sys, json, time, pathlib, numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from geom import voxelize, visible
ROOT = pathlib.Path(__file__).resolve().parents[2]
s = sys.argv[1]; O = ROOT / f"data/worldeval/{s}"; g = json.load(open(O / "grid.json")); lo, dims = np.array(g["lo"]), tuple(g["dims"])
(O / "seen").mkdir(exist_ok=True)
for name in sys.argv[2:]:
    t = time.time(); d = np.load(O / "export" / f"{name}.npz")
    occ = voxelize(d["V"], d["cls"], lo, dims); anyo = occ[0] | occ[1] | occ[2] | occ[3]; vis = visible(anyo, lo, dims)
    idx = vis.nonzero().squeeze(1); c = torch.zeros(len(idx), dtype=torch.uint8, device=idx.device)
    for k in range(4): c |= occ[k][idx].to(torch.uint8) << k
    if "val" in d.files and d["val"].any():
        ov = voxelize(d["V"][d["val"]], np.zeros(int(d["val"].sum()), np.uint8), lo, dims)[0]; c |= ov[idx].to(torch.uint8) << 4; del ov
    ny, nz = dims[1], dims[2]; ijk = torch.stack([idx // (ny * nz), idx % (ny * nz) // nz, idx % nz], 1).to(torch.int16)
    info = {"surface_voxels": int(anyo.sum()), "seen_voxels": int(len(idx)), "summary": json.loads(str(d["summary"])), "seconds": round(time.time() - t, 1)}
    np.savez_compressed(O / "seen" / f"{name}.npz", ijk=ijk.cpu().numpy(), cls=c.cpu().numpy(), info=json.dumps(info))
    print("SEEN", s, name, info["seen_voxels"], info["seconds"], "s", flush=True)
    del occ, anyo, vis, idx, c, ijk; torch.cuda.empty_cache()
