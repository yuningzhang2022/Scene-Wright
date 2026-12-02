"""Surface voxelization, exterior visibility raycasting, and exact Wasserstein-1 (EMD) geometry distance.
    python3 eval/worldeval/geom.py SCENE OUTDIR GT.npz [ANSWER.npz ...] [--cell 3.2]"""
import os, sys, json, time, pathlib, numpy as np, torch
H, Z0, ZMAX = 0.2, -1.0, 300.0
S = float(sys.argv[sys.argv.index("--cell") + 1]) if "--cell" in sys.argv else 3.2
CLASSES = ("ground", "building", "object")
ROOT = pathlib.Path(__file__).resolve().parents[2]

def dirs():
    out = [(0.0, 0.0, 1.0)]
    for el in (5, 15, 30, 50, 70):
        for k in range(16):
            az = 2 * np.pi * (k + 0.5 * (el // 10 % 2)) / 16; e = np.radians(el)
            out.append((np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)))
    return np.array(out)
DIRS = dirs()

def voxelize(V, C, lo, dims):
    """per-class bool grids (4: ground building object untagged) of surface voxels, on the GPU"""
    dev = "cuda"; lo_t = torch.tensor(lo, device=dev, dtype=torch.float32); dims_t = torch.tensor(dims, device=dev)
    hi_t = lo_t + dims_t * H; n = int(np.prod(dims))
    occ = [torch.zeros(n, dtype=torch.bool, device=dev) for _ in range(4)]
    def mark(P, c):
        ijk = ((P - lo_t) / H).floor().long(); ok = ((ijk >= 0) & (ijk < dims_t)).all(1); ijk = ijk[ok]
        occ[c][(ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]] = True
    for c in range(4):
        Tc = V[C == c]
        if not len(Tc): continue
        stack = list(torch.tensor(Tc, device=dev).split(1_000_000))
        while stack:
            T = stack.pop(); T = T[((T.max(1).values >= lo_t) & (T.min(1).values <= hi_t)).all(1)]
            if not len(T): continue
            mark(T.reshape(-1, 3), c); mark(T.mean(1), c)
            e = torch.stack([(T[:, 0] - T[:, 1]).norm(dim=1), (T[:, 1] - T[:, 2]).norm(dim=1), (T[:, 2] - T[:, 0]).norm(dim=1)], 1).max(1).values
            T = T[e > H / 2]
            if not len(T): continue
            a, b, cc = T[:, 0], T[:, 1], T[:, 2]; ab, bc, ca = (a + b) / 2, (b + cc) / 2, (cc + a) / 2
            stack += list(torch.cat([torch.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (ca, bc, cc), (ab, bc, ca))]).split(1_000_000))
    return occ

def visible(any_occ, lo, dims, seed=0):
    """voxels hit first by parallel rays from DIRS (spacing H, jittered per direction)"""
    dev = any_occ.device; g = torch.Generator(device="cpu").manual_seed(seed)
    lo_t = torch.tensor(lo, device=dev, dtype=torch.float32); ext = torch.tensor(dims, device=dev, dtype=torch.float32) * H
    hi_t = lo_t + ext; ctr = (lo_t + hi_t) / 2; diag = float(ext.norm())
    corners = torch.stack([lo_t + ext * torch.tensor([i, j, k], device=dev, dtype=torch.float32) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    vis = torch.zeros_like(any_occ); step = H / 2; ny, nz = dims[1], dims[2]
    dims_l = torch.tensor(dims, device=dev)
    for d in DIRS:
        d = torch.tensor(d, device=dev, dtype=torch.float32)
        up = torch.tensor([0, 0, 1.0], device=dev) if abs(float(d[2])) < 0.99 else torch.tensor([1.0, 0, 0], device=dev)
        U = torch.linalg.cross(up, d); U = U / U.norm(); Vv = torch.linalg.cross(d, U)
        pu, pv = (corners - ctr) @ U, (corners - ctr) @ Vv
        j0, j1 = torch.rand(2, generator=g).tolist()
        us = torch.arange(float(pu.min()) + j0 * H, float(pu.max()), H, device=dev); vs = torch.arange(float(pv.min()) + j1 * H, float(pv.max()), H, device=dev)
        K = int(np.ceil(diag / step)) + 1
        chunk = max(1, int(6e7 // K))
        uu, vv = torch.meshgrid(us, vs, indexing="ij"); uu, vv = uu.reshape(-1), vv.reshape(-1)
        for s0 in range(0, len(uu), chunk):
            O = ctr + uu[s0:s0 + chunk, None] * U + vv[s0:s0 + chunk, None] * Vv + d * diag     # ray origins, outside the box
            R = -d
            with torch.no_grad():
                inv = 1.0 / torch.where(R.abs() < 1e-9, torch.full_like(R, 1e-9), R)
                t1 = (lo_t - O) * inv; t2 = (hi_t - O) * inv
                tn = torch.minimum(t1, t2).max(1).values.clamp(min=0); tf = torch.maximum(t1, t2).min(1).values
                ok = tf > tn
                if not ok.any(): continue
                O, tn, tf = O[ok], tn[ok], tf[ok]
                k = torch.arange(K, device=dev, dtype=torch.float32)
                t = tn[:, None] + (k[None] + 0.5) * step                                        # (r, K)
                inside = t < tf[:, None]
                P = O[:, None, :] + t[..., None] * R                                            # (r, K, 3)
                ijk = ((P - lo_t) / H).floor().long()
                valid = inside & ((ijk >= 0) & (ijk < dims_l)).all(-1)
                flat = (ijk[..., 0].clamp(0, dims[0] - 1) * ny + ijk[..., 1].clamp(0, ny - 1)) * nz + ijk[..., 2].clamp(0, nz - 1)
                hit = valid & any_occ[flat]
                anyh = hit.any(1); first = hit.to(torch.uint8).argmax(1)
                vis[flat[anyh, first[anyh]]] = True
                del P, ijk, flat, hit, t, inside, valid
    return vis

def cells(idx, lo, dims):
    """seen voxel indices -> S cells: centroid (m) and area (m2)"""
    ny, nz = dims[1], dims[2]
    i = idx // (ny * nz); r = idx % (ny * nz); j = r // nz; k = r % nz
    P = (np.stack([i, j, k], 1) + 0.5) * H + lo
    key = np.floor((P - lo) / S).astype(np.int64)
    u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    cen = np.zeros((len(u), 3)); np.add.at(cen, inv.reshape(-1), P); cen /= cnt[:, None]
    return cen, cnt * H * H

def wdist(X, a, Y, b, diag, root_area):
    """balanced W1 between two weighted point sets (masses normalised), exact EMD"""
    A, G = float(a.sum()), float(b.sum())
    if A == 0 or G == 0:
        w = diag if A + G > 0 else 0.0
        return {"w_m": round(w, 3), "w_norm": round(w / root_area, 5), "answer_m2": round(A, 1), "gt_m2": round(G, 1), "area_ratio": round(A / G, 3) if G else None, "empty": True}
    import ot                                                    # POT, only where W is computed (seen.py imports this file on GPU boxes)
    w = float(ot.emd2(a / A, b / G, ot.dist(X, Y, metric="euclidean"), numItermax=200_000_000))
    return {"w_m": round(w, 4), "w_norm": round(w / root_area, 5), "answer_m2": round(A, 1), "gt_m2": round(G, 1), "area_ratio": round(A / G, 3), "cells": [len(a), len(b)]}

def world(npz, lo, dims):
    d = np.load(npz); occ = voxelize(d["V"], d["cls"], lo, dims)
    anyo = occ[0] | occ[1] | occ[2] | occ[3]
    vis = visible(anyo, lo, dims)
    out = {"surface_voxels": int(anyo.sum()), "seen_voxels": int(vis.sum()), "summary": json.loads(str(d["summary"]))}
    seen = {}
    for c, nm in enumerate(CLASSES + ("untagged",)):
        seen[nm] = (vis & occ[c]).nonzero().squeeze(1).cpu().numpy()
    seen["all"] = vis.nonzero().squeeze(1).cpu().numpy()
    del occ, anyo, vis; torch.cuda.empty_cache()
    return out, seen

if __name__ == "__main__":
    args = [x for i, x in enumerate(sys.argv) if x != "--cell" and (i == 0 or sys.argv[i - 1] != "--cell")]
    scene, outdir, gtz, answers = args[1], pathlib.Path(args[2]), args[3], args[4:]
    x0, y0, x1, y1 = json.load(open(ROOT / f"data/gt_readable/{scene}/readable.json"))["site"]["bounds"]
    (outdir / "geom").mkdir(parents=True, exist_ok=True)
    zt = max(float(np.load(gtz)["V"][..., 2].max()), *[float(np.load(a)["V"][..., 2].max()) if len(np.load(a)["V"]) else 0 for a in answers])
    lo = np.array([x0, y0, Z0]); dims = (int(np.ceil((x1 - x0) / H)), int(np.ceil((y1 - y0) / H)), int(np.ceil((min(ZMAX, zt + 1) - Z0) / H)))
    t = time.time(); g_info, g_seen = world(gtz, lo, dims); print("GT", g_info["seen_voxels"], f"{time.time() - t:.0f}s", flush=True)
    G = {k: cells(v, lo, dims) for k, v in g_seen.items() if k != "untagged"}
    diag = float(np.hypot(x1 - x0, y1 - y0)); root_area = float(np.sqrt((x1 - x0) * (y1 - y0)))
    for a in answers:
        t = time.time(); name = pathlib.Path(a).stem
        info, seen = world(a, lo, dims); res = {"name": name, "cell_m": S, "voxel_m": H, "directions": len(DIRS), **info,
                                                  "untagged_m2": round(len(seen["untagged"]) * H * H, 1)}
        for k in CLASSES + ("all",):
            X, wa = cells(seen[k], lo, dims) if len(seen[k]) else (np.zeros((0, 3)), np.zeros(0))
            res[k] = wdist(X, wa, *G[k], diag, root_area)
        res["geometry_w"] = round(float(np.mean([res[k]["w_m"] for k in CLASSES])), 4)
        res["geometry_w_norm"] = round(float(np.mean([res[k]["w_norm"] for k in CLASSES])), 5); res["sqrt_site_area_m"] = round(root_area, 2)
        json.dump(res, open(outdir / "geom" / f"{name}_c{S}.json", "w"), indent=1)
        print(name, "W mean", res["geometry_w"], "norm", res["geometry_w_norm"], {k: res[k]["w_m"] for k in CLASSES + ("all",)}, f"{time.time() - t:.0f}s", flush=True)
