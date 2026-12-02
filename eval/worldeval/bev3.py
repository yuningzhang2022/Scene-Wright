"""BEV semantic map with three coarse classes (1 m cells, highest visible voxel per cell).

For S1-S4 classes are ground / building / object; for S5 natural scenes they are ground / channel / object.
    python3 eval/worldeval/bev3.py S1_001 [...]"""
import sys, json, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import s5prep
ROOT = pathlib.Path(__file__).resolve().parents[2]; CELL = 1.0; NAMES = {1: "ground", 2: "building", 3: "object"}
NAMES_S5 = {1: "ground", 2: "channel", 3: "object"}

def bevmap(S, name, g):
    d = np.load(ROOT / f"data/worldeval/{S}/seen/{name}.npz"); ijk = d["ijk"].astype(np.int64); c = d["cls"]
    if s5prep.is_nature(S):   # object > water > valley ground > ground
        lab = np.where((c & 4) > 0, 3, np.where((c & 2) > 0, 2, np.where((c & 16) > 0, 2, np.where((c & 1) > 0, 1, 0)))).astype(np.int8)
    else:
        lab = np.where((c & 2) > 0, 2, np.where((c & 4) > 0, 3, np.where((c & 1) > 0, 1, 0))).astype(np.int8)
    keep = lab > 0; ijk, lab = ijk[keep], lab[keep]
    nx, ny = int(np.ceil(g["dims"][0] * g["h"] / CELL)), int(np.ceil(g["dims"][1] * g["h"] / CELL))
    cx = np.minimum((ijk[:, 0] * g["h"] / CELL).astype(int), nx - 1); cy = np.minimum((ijk[:, 1] * g["h"] / CELL).astype(int), ny - 1)
    cell = cy * nx + cx; o = np.lexsort((ijk[:, 2], cell)); cell, lab = cell[o], lab[o]
    if not len(cell): return np.zeros((ny, nx), np.int8)
    last = np.r_[cell[1:] != cell[:-1], True]; m = np.zeros(nx * ny, np.int8); m[cell[last]] = lab[last]
    return m.reshape(ny, nx)

for S in sys.argv[1:]:
    g = json.load(open(ROOT / f"data/worldeval/{S}/grid.json")); G = bevmap(S, "gt", g); D = ROOT / f"data/worldeval/{S}/metrics_v2"
    names = NAMES_S5 if s5prep.is_nature(S) else NAMES
    np.save(ROOT / f"data/worldeval/{S}/bev3_gt.npy", G)
    for f in sorted(D.glob("*.json")):
        r = json.load(open(f)); n = r["name"]; src = "gt" if n in ("ref__gt_grey", "ref__gt_self") else n
        if not (ROOT / f"data/worldeval/{S}/seen/{src}.npz").exists(): continue
        A = G if src == "gt" else bevmap(S, src, g); iou = {}
        for k, nm in names.items():
            a, b = A == k, G == k; u = (a | b).sum()
            if u: iou[nm] = round(float((a & b).sum() / u), 4)
        r["bev3"] = {"iou": iou, "cells": {nm: [int((G == k).sum()), int((A == k).sum())] for k, nm in names.items()}}
        r["scores"]["bev3_miou"] = round(float(np.mean(list(iou.values()))), 4) if iou else None
        for nm in names.values(): r["scores"][f"bev3_{nm}"] = iou.get(nm)
        json.dump(r, open(f, "w"), indent=1)
    print(S, "bev3 done")
