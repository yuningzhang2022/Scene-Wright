"""Core per-world WorldEval metrics (per-class F-score, W1, object F1, held-out ray depth/normal, DINO, chroma).
    python3 eval/worldeval/metrics_v2.py S1_001 [...] [-j 8] [-p prefix]"""
import sys, json, pathlib, csv, numpy as np
from multiprocessing import Pool
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import geom
ROOT = pathlib.Path(__file__).resolve().parents[2]
TAU, BEV, TAU_H, LAMBDA_W1, CELLS, TAU_N, GATE, MIN_INST = (0.5, 1.0, 2.0), 1.0, 3.0, 5.0, (3.2,), 1.0, 3.0, 50
BITS = {"ground": 1, "building": 2, "object": 4}; CAMS = [f"nv{k}" for k in range(1, 9)]; CHROMA = 12.0
M_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]); WHITE = np.array([0.95047, 1.0, 1.08883])

def load(s, name):
    g = json.load(open(ROOT / f"data/worldeval/{s}/grid.json")); d = np.load(ROOT / f"data/worldeval/{s}/seen/{name}.npz")
    ijk = d["ijk"].astype(np.int64); P = (ijk.astype(np.float32) + 0.5) * g["h"] + np.array(g["lo"], np.float32)
    sets = {k: P[(d["cls"] & b) > 0] for k, b in BITS.items()}; sets["all"] = P
    return sets, ijk[(d["cls"] & 4) > 0], json.loads(str(d["info"])), g

try:
    import faiss
    _FAISS = faiss.get_num_gpus() > 0 and __import__("os").environ.get("WE_KNN", "kdtree") == "faiss"
except Exception:
    _FAISS = False
_RES = None
def nn_dist(Q, R):
    """distance from every point of Q to its nearest point of R (exact)."""
    global _RES
    if _RES is None: _RES = faiss.StandardGpuResources()
    idx = faiss.GpuIndexFlatL2(_RES, 3); idx.add(np.ascontiguousarray(R, dtype=np.float32)); out = np.empty(len(Q), np.float32)
    for s in range(0, len(Q), 2_000_000):
        d, _ = idx.search(np.ascontiguousarray(Q[s:s + 2_000_000], dtype=np.float32), 1); out[s:s + 2_000_000] = np.sqrt(np.maximum(d[:, 0], 0))
    return out

def fscore(A, G, TG):
    if not len(A) and not len(G): return None, None
    if not len(A) or not len(G): return {"f": 0.0, **{f"f@{t}": 0.0 for t in TAU}, "missing": "answer" if not len(A) else "gt"}, None
    if _FAISS: dA, dG = nn_dist(A, G), nn_dist(G, A); r = {}
    else: TA = cKDTree(A); dA, _ = (TG if TG is not None else cKDTree(G)).query(A, workers=4); dG, _ = TA.query(G, workers=4); r = {}
    for t in TAU:
        p, q = float((dA <= t).mean()), float((dG <= t).mean()); r[f"f@{t}"] = round(2 * p * q / (p + q), 4) if p + q else 0.0; r[f"p@{t}"], r[f"r@{t}"] = round(p, 4), round(q, 4)
    r["f"] = round(float(np.mean([r[f"f@{t}"] for t in TAU])), 4); return r, (float(dA.mean()) + float(dG.mean())) / 2

def cells(P, lo, S):
    key = np.floor((P - lo) / S).astype(np.int64); u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    cen = np.zeros((len(u), 3)); np.add.at(cen, inv.reshape(-1), P); return cen / cnt[:, None], cnt * 0.04

W_LIMIT, W_FALLBACK = 64e6, 6.4   # exact EMD only while the cost matrix has at most W_LIMIT entries; past that, W_FALLBACK m cells
def w1(Ak, k, cell):
    """W1 of class k on `cell` m cells (area-weighted centroids, exact EMD). A cost matrix over W_LIMIT entries is solved on
    W_FALLBACK m cells instead, recorded under the same key with "cell" and "note" (in the paper's runs only volume-filling
    reference worlds needed it, never a submission); one too large at W_FALLBACK m too is {"skipped": ...}."""
    for c in (cell, W_FALLBACK):
        X, a = cells(Ak, LO, c) if len(Ak) else (np.zeros((0, 3)), np.zeros(0))
        Y, b = GC[c].get(k, (np.zeros((0, 3)), np.zeros(0))) if c in GC else cells(GT[k], LO, c) if len(GT[k]) else (np.zeros((0, 3)), np.zeros(0))
        if len(X) * len(Y) <= W_LIMIT:
            w = geom.wdist(X, a, Y, b, DIAG, ROOTA)
            if c != cell: w.update({"cell": c, "note": f"{cell} m cost matrix > {W_LIMIT / 1e6:.0f} M entries: {c} m cells"})
            return w
    return {"skipped": f"{len(X)}x{len(Y)} cells at {W_FALLBACK} m"}

def bev_cells(P, lo):
    return set(map(tuple, np.unique(np.floor((P[:, :2] - lo[:2]) / BEV).astype(np.int64), axis=0)))

def top_by_cell(P, lo):
    if not len(P): return {}
    key = np.floor((P[:, :2] - lo[:2]) / BEV).astype(np.int64); out = {}
    for k, z in zip(map(tuple, key), P[:, 2]):
        if z > out.get(k, -1e9): out[k] = z
    return out

def instances(ijk):
    """26-connected components of object voxels (union-find on sorted keys) -> list of (centroid xyz in voxels, size)."""
    if not len(ijk): return []
    ijk = np.unique(ijk, axis=0); n = len(ijk); key = ijk[:, 0] * (1 << 40) + ijk[:, 1] * (1 << 20) + ijk[:, 2]; order = np.argsort(key); skey = key[order]
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]
    I, J = [], []
    for a, b, c in offs:
        nk = key + a * (1 << 40) + b * (1 << 20) + c; pos = np.searchsorted(skey, nk); pos[pos >= n] = 0; hit = skey[pos] == nk
        I.append(np.nonzero(hit)[0]); J.append(order[pos[hit]])
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    I, J = np.concatenate(I), np.concatenate(J); adj = coo_matrix((np.ones(len(I), bool), (I, J)), shape=(n, n))
    _, roots = connected_components(adj, directed=False)
    u, inv, cnt = np.unique(roots, return_inverse=True, return_counts=True)
    cen = np.zeros((len(u), 3)); np.add.at(cen, inv, ijk.astype(float)); cen /= cnt[:, None]
    big = cnt >= MIN_INST; inst = [(cen[i], int(cnt[i])) for i in np.nonzero(big)[0]]
    if inst and (~big).any():   # small pieces join the nearest instance within 1 m (5 voxels), else are dropped
        T = cKDTree(np.array([c for c, _ in inst])); d, j = T.query(cen[~big])
        for dd, jj, cc in zip(d, j, cnt[~big]):
            if dd <= 5: inst[jj] = (inst[jj][0], inst[jj][1] + int(cc))
    # Merge vertically split pieces of the same object whose XY centroids are within 0.5 m (2.5 voxels)
    while len(inst) > 1:
        XY = np.array([c[:2] for c, _ in inst]); pairs = cKDTree(XY).query_pairs(2.5)
        if not pairs: break
        i, k = min(pairs); (ci, ni), (ck, nk) = inst[i], inst[k]
        inst[i] = ((ci * ni + ck * nk) / (ni + nk), ni + nk); inst.pop(k)
    return inst

def match(gi, ai, h):
    if not gi and not ai: return None
    if not gi or not ai: return {"tp": 0, "fp": len(ai), "fn": len(gi), "f1": 0.0, "n_gt": len(gi), "n_a": len(ai)}
    G = np.array([c[:2] for c, _ in gi]) * h; A = np.array([c[:2] for c, _ in ai]) * h
    D = np.linalg.norm(G[:, None] - A[None], axis=2); r, c = linear_sum_assignment(np.where(D <= GATE, D, 1e6)); tp = int((D[r, c] <= GATE).sum())
    fp, fn = len(ai) - tp, len(gi) - tp; return {"tp": tp, "fp": fp, "fn": fn, "f1": round(2 * tp / (2 * tp + fp + fn), 4), "n_gt": len(gi), "n_a": len(ai)}

def lab_of(png):
    c = np.asarray(Image.open(png).convert("RGB"), np.float64) / 255; lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = lin.reshape(-1, 3) @ M_XYZ.T / WHITE; fx = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * fx[:, 1] - 16, 500 * (fx[:, 0] - fx[:, 1]), 200 * (fx[:, 1] - fx[:, 2])], 1).reshape(c.shape[0], c.shape[1], 3)

def hist_ab(L, mask):
    ab = np.clip(((L[mask][:, 1:] + 128) / 16).astype(int), 0, 15); h = np.bincount(ab[:, 0] * 16 + ab[:, 1], minlength=256).astype(float)
    return h / h.sum() if h.sum() else h

ALIAS = {"ref__gt_self": "gt", "ref__gt_grey": "gt"}   # gt_self: the GT's own renders; gt_grey: the GT's geometry (seen voxels) with grey renders of its own
def ray_dirs(cam, w, h):
    """unit world-space direction of every pixel's ray (Blender camera: looks down -Z, +Y up, horizontal sensor fit)."""
    M = np.array(cam["matrix_world"]); fx = cam["lens_mm"] / cam["sensor_width_mm"] * w
    u = (np.arange(w) + 0.5 - w / 2) / fx; v = -(np.arange(h) + 0.5 - h / 2) / fx
    d = np.stack([np.broadcast_to(u[None, :], (h, w)), np.broadcast_to(v[:, None], (h, w)), -np.ones((h, w))], -1)
    d = d @ M[:3, :3].T; return d / np.linalg.norm(d, axis=-1, keepdims=True), M[:3, 3]

class VoxClass:
    """class bits of a world's seen voxels at a world point (0.2 m grid), 0 outside / unseen."""
    def __init__(self, s, name):
        g = json.load(open(ROOT / f"data/worldeval/{s}/grid.json")); d = np.load(ROOT / f"data/worldeval/{s}/seen/{name}.npz")
        self.lo, self.h, self.dims = np.array(g["lo"]), g["h"], np.array(g["dims"]); ijk = d["ijk"].astype(np.int64)
        key = (ijk[:, 0] * self.dims[1] + ijk[:, 1]) * self.dims[2] + ijk[:, 2]; o = np.argsort(key); self.key, self.cls = key[o], d["cls"][o]
    def at(self, P):
        if not len(self.key): return np.zeros(np.shape(P)[:-1], np.uint8)
        ijk = np.floor((P - self.lo) / self.h).astype(np.int64); ok = ((ijk >= 0) & (ijk < self.dims)).all(-1)
        k = (ijk[..., 0] * self.dims[1] + ijk[..., 1]) * self.dims[2] + ijk[..., 2]; pos = np.searchsorted(self.key, k); pos[pos >= len(self.key)] = 0
        hit = ok & (self.key[pos] == k); out = np.zeros(k.shape, np.uint8); out[hit] = self.cls[pos[hit]]; return out

def has_data(s, n):
    """Return True if the world's seen voxels file exists locally."""
    return (ROOT / f"data/worldeval/{s}/seen/{'gt' if n in ('ref__gt_grey', 'ref__gt_self') else n}.npz").exists()

RAYDIR = __import__("os").environ.get("RAYDIR", "renders_v5")
def rays(s, w):
    out = {}
    if w == "ref__gt_self": w = "gt"
    if w == "ref__gt_grey" and RAYDIR == "renders_geo": w = "gt"   # same triangles; the material override makes them identical
    for c in CAMS:
        f = ROOT / f"data/worldeval/{s}/dino/{RAYDIR}/{w}/{c}.npz"
        if f.exists(): out[c] = np.load(f)
    return out

def init(s):
    global S, GT, GTT, GIJK, GRID, LO, DIAG, ROOTA, GC, GB, GTOP, GINST, GRAYS, GLAB, NGT_ITEMS, DINO, CAMS_V5, GVOX, GCLS
    S = s; GT, GIJK, _, GRID = load(s, "gt"); GTT = {} if _FAISS else {k: cKDTree(v) for k, v in GT.items() if len(v)}; LO = np.array(GRID["lo"])   # no GT kd-trees when FAISS does the queries
    rd = __import__("s5prep").readable(s); x0, y0, x1, y1 = rd["site"]["bounds"]
    DIAG, ROOTA = float(np.hypot(x1 - x0, y1 - y0)), float(np.sqrt((x1 - x0) * (y1 - y0)))
    GC = {c: {k: cells(v, LO, c) for k, v in GT.items() if len(v)} for c in CELLS}; GB = bev_cells(GT["building"], LO); GTOP = top_by_cell(GT["building"], LO)
    GINST = instances(GIJK); NGT_ITEMS = sum(1 for u in rd["units"] if u["category"] != "building")
    GRAYS = rays(s, "gt"); CAMS_V5 = {c["name"]: c for c in json.load(open(ROOT / f"data/worldeval/{s}/dino/cameras_v5.json"))}; GVOX = VoxClass(s, "gt")
    GCLS = {}
    for c, g in GRAYS.items():   # class of the GT hit point per ray (1 ground 2 building 4 object), 0 = no hit
        dirs, pos = ray_dirs(CAMS_V5[c], g["depth"].shape[1], g["depth"].shape[0]); P = pos + dirs * g["depth"][..., None]
        GCLS[c] = np.where(g["depth"] > 0, GVOX.at(P) | GVOX.at(P - 0.15 * dirs) | GVOX.at(P + 0.15 * dirs), 0)   # +-0.15 m along the ray: surfaces on voxel boundaries
    GLAB = {c: lab_of(ROOT / f"data/worldeval/{s}/dino/renders_v5/gt/{c}.png") for c in GRAYS}
    dj = ROOT / f"data/worldeval/{s}/dino/dino_v5.json"; DINO = json.load(open(dj))["worlds"] if dj.exists() else {}

def one(name):
    A, AIJK, info, _ = load(S, ALIAS.get(name, name) if name == "ref__gt_grey" else name); h = GRID["h"]; r = {"name": name, "scene": S, "metrics_version": "s1s4-vNext-provisional-261113", "seen_voxels": info["seen_voxels"],
                                                       "triangles": info["summary"]["triangles"], "warnings": [], "not_computable": []}
    cls = {}
    for k in BITS:
        f, ch = fscore(A[k], GT[k], GTT.get(k)); e = {"F": f, "chamfer_m": round(ch, 3) if ch is not None else None, "answer_m2": round(len(A[k]) * 0.04, 1), "gt_m2": round(len(GT[k]) * 0.04, 1), "W": {}}
        for c in CELLS:
            if k in GC[c] or len(A[k]): e["W"][str(c)] = w1(A[k], k, c)
        cls[k] = e
    valid = [k for k in BITS if cls[k]["F"] is not None]
    class_f = round(float(np.mean([cls[k]["F"]["f"] for k in valid])), 4) if valid else None
    def wpick(k):   # the finest cell size whose EMD was computed
        for c in CELLS:
            w = cls[k]["W"].get(str(c))
            if w and "skipped" not in w: return w
        return None
    w16 = [w for w in (wpick(k) for k in valid) if w]; w1_score = round(float(np.mean([0.0 if w.get("empty") else float(np.exp(-w["w_m"] / LAMBDA_W1)) for w in w16])), 4) if w16 else None
    ab = bev_cells(A["building"], LO); bev_bld = round(len(ab & GB) / len(ab | GB), 4) if ab | GB else None
    atop = top_by_cell(A["building"], LO); both = [k for k in GTOP if k in atop]
    height = {"cells_both": len(both), "mean_abs_dh_m": round(float(np.mean([abs(GTOP[k] - atop[k]) for k in both])), 2) if both else None,
              "score": round(float(np.mean([max(0.0, 1 - abs(GTOP[k] - atop[k]) / TAU_H) for k in both])), 4) if both else (None if GTOP else None)}
    if GTOP and not atop: height["score"] = 0.0
    ainst = instances(AIJK); om = match(GINST, ainst, h); obj = {"n_gt_items": NGT_ITEMS, "n_gt_inst": len(GINST), "n_a_inst": len(ainst), **(om or {})}
    obj_f1 = om["f1"] if om else None
    if NGT_ITEMS and abs(len(GINST) - NGT_ITEMS) > 0.3 * NGT_ITEMS: r["warnings"].append(f"GT instances {len(GINST)} vs GT object items {NGT_ITEMS}: items under 2 m2 of visible surface (hydrants, mailboxes) are below the instance size")
    # L3 from the held-out rays
    AR = rays(S, name); dep, nrm, hit = None, None, None
    if len(GRAYS) == 8 and len(AR) == 8:
        AVOX = VoxClass(S, ALIAS.get(name, name) if name == "ref__gt_grey" else name)
        acc = {k: {"D": {t: [0, 0] for t in TAU}, "nb": 0, "ne": 0, "nsg": 0.0, "nsa": 0.0, "ng": 0, "na": 0} for k in ("all", "ng")}; per = {}
        for c in CAMS:
            g, a = GRAYS[c], AR[c]; dg, da = g["depth"], a["depth"]; hg, ha = dg > 0, da > 0; b = hg & ha; e = hg | ha; dd = np.abs(dg - da)
            ngv = g["normal"].astype(np.float32); nav = a["normal"].astype(np.float32)
            cosv = np.abs((ngv * nav).sum(-1)) / np.maximum(np.linalg.norm(ngv, axis=-1) * np.linalg.norm(nav, axis=-1), 1e-6); m = b & (dd <= TAU_N)
            dirs, pos = ray_dirs(CAMS_V5[c], da.shape[1], da.shape[0]); Pa = pos + dirs * da[..., None]
            acls = np.where(ha, AVOX.at(Pa) | AVOX.at(Pa - 0.15 * dirs) | AVOX.at(Pa + 0.15 * dirs), 0)
            nonground = ((GCLS[c] & 6) > 0) | ((acls & 6) > 0)   # a ray is "non-ground" when either side hit a building or an object (lookup misses count as ground)
            for k, sel in (("all", np.ones_like(hg)), ("ng", nonground)):
                A_ = acc[k]; bs, es = b & sel, e & sel; A_["nb"] += int(bs.sum()); A_["ne"] += int(es.sum())
                for t in TAU: A_["D"][t][0] += int((bs & (dd <= t)).sum()); A_["D"][t][1] += int(bs.sum())
                A_["nsg"] += float((cosv * (m & sel)).sum()); A_["nsa"] += float((cosv * (m & sel)).sum()); A_["ng"] += int((hg & sel).sum()); A_["na"] += int((ha & sel).sum())
            per[c] = {"hit_gt": round(float(hg.mean()), 3), "hit_a": round(float(ha.mean()), 3), "both": round(float(b.mean()), 3), "d@1": round(float((b & (dd <= 1)).sum() / max(b.sum(), 1)), 3), "nonground": round(float(nonground.mean()), 3)}
        def fin(A_):
            dep_ = {f"d@{t}": round(A_["D"][t][0] / A_["D"][t][1], 4) if A_["D"][t][1] else 0.0 for t in TAU}; dep_["score"] = round(float(np.mean([dep_[f"d@{t}"] for t in TAU])), 4); dep_["rays_both"] = A_["nb"]
            nrm_ = {"score": round(0.5 * ((A_["nsg"] / A_["ng"] if A_["ng"] else 0.0) + (A_["nsa"] / A_["na"] if A_["na"] else 0.0)), 4), "rays_gt": A_["ng"], "rays_a": A_["na"]}
            hit_ = {"score": round(A_["nb"] / A_["ne"], 4) if A_["ne"] else None, "both": A_["nb"], "either": A_["ne"]}; return dep_, nrm_, hit_
        dep, nrm, hit = fin(acc["all"]); hit["per_view"] = per; dep_ng, nrm_ng, hit_ng = fin(acc["ng"]); r["L3_nonground"] = {"depth": dep_ng, "normal": nrm_ng, "hit": hit_ng}
    else: r["not_computable"].append("L3 (renders missing)")
    # L4
    dw = DINO.get("gt" if name == "ref__gt_self" else name) if name != "ref__gt_self" else {c: {"patch": 1.0} for c in CAMS}; dino = round(float(np.mean([v["patch"] for v in dw.values()])), 4) if dw and len(dw) == 8 else None
    chroma = None
    if len(GRAYS) == 8 and len(AR) == 8:
        sc, det = [], {}
        for c in CAMS:
            f = ROOT / f"data/worldeval/{S}/dino/renders_v5/{'gt' if name == 'ref__gt_self' else name}/{c}.png"
            if not f.exists(): continue
            roi = (GRAYS[c]["depth"] > 0) | (AR[c]["depth"] > 0); lg, la = GLAB[c], lab_of(f)
            cg = np.hypot(lg[..., 1], lg[..., 2]) > CHROMA; ca = np.hypot(la[..., 1], la[..., 2]) > CHROMA
            fg, fa = float((cg & roi).sum() / max(roi.sum(), 1)), float((ca & roi).sum() / max(roi.sum(), 1))
            hi = float(np.minimum(hist_ab(lg, cg & roi), hist_ab(la, ca & roi)).sum()) if (cg & roi).any() and (ca & roi).any() else 0.0
            rc = 1.0 if max(fg, fa) < 0.01 else min(fg, fa) / max(fg, fa); s_ = hi * rc if max(fg, fa) >= 0.01 else 1.0
            sc.append(s_); det[c] = {"hi": round(hi, 3), "f_gt": round(fg, 3), "f_a": round(fa, 3), "s": round(s_, 3)}
        chroma = {"score": round(float(np.mean(sc)), 4), "per_view": det} if sc else None
    L1 = None; L1p = bev_bld
    L2v = [v for v in (class_f, w1_score, obj_f1) if v is not None]; L2 = round(float(np.mean(L2v)), 4) if L2v else None
    L3 = round(float(np.mean([dep["score"], nrm["score"], hit["score"]])), 4) if dep and hit and hit["score"] is not None else None
    L4v = [v for v in (dino, chroma["score"] if chroma else None) if v is not None]; L4 = round(float(np.mean(L4v)), 4) if len(L4v) == 2 else None
    tot = round(float(np.mean([L1p, L2, L3, L4])), 4) if None not in (L1p, L2, L3, L4) else None
    r.update({"classes": cls, "height": height, "objects": obj, "depth": dep, "normal": nrm, "hit": hit, "chroma": chroma,
              "scores": {"bev_bld": bev_bld, "bev_road": None, "L1": L1, "L1_provisional": L1p, "height": height["score"], "class_f": class_f, "w1": w1_score,
                         "w1_m_1.6": round(float(np.mean([w["w_m"] for w in w16])), 3) if w16 else None, "obj_f1": obj_f1, "depth": dep["score"] if dep else None,
                         "normal": nrm["score"] if nrm else None, "hit": hit["score"] if hit else None,
                         "depth_ng": r["L3_nonground"]["depth"]["score"] if "L3_nonground" in r else None, "normal_ng": r["L3_nonground"]["normal"]["score"] if "L3_nonground" in r else None,
                         "hit_ng": r["L3_nonground"]["hit"]["score"] if "L3_nonground" in r else None, "dino": dino, "chroma": chroma["score"] if chroma else None,
                         "L2": L2, "L3": L3, "L4": L4, "total": tot}})
    r["not_computable"].append("bev_road (no road label in submissions)"); r["not_computable"].append("L1")
    O = ROOT / f"data/worldeval/{S}/metrics_v2"; O.mkdir(exist_ok=True); json.dump(r, open(O / f"{name}.json", "w"), indent=1)
    return name, r["scores"]

if __name__ == "__main__":
    j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
    prefix = sys.argv[sys.argv.index("-p") + 1] if "-p" in sys.argv else ""
    scenes = [a for i, a in enumerate(sys.argv[1:], 1) if a not in ("-j", "-p") and sys.argv[i - 1] not in ("-j", "-p")]
    for s in scenes:
        names = sorted(p.stem for p in (ROOT / f"data/worldeval/{s}/seen").glob(f"{prefix}*.npz") if p.exists() and p.stem != "gt" and not p.stem.startswith("ans__"))
        if (ROOT / f"data/worldeval/{s}/dino/renders_v5/ref__gt_grey").exists() and "ref__gt_grey" not in names and (not prefix or "ref__gt_grey".startswith(prefix)): names.append("ref__gt_grey")
        rows = []
        with Pool(j, initializer=init, initargs=(s,)) as pool:
            for name, sc in pool.imap_unordered(one, names): rows.append({"name": name, **sc}); print(s, name, {k: sc[k] for k in ("L1_provisional", "L2", "L3", "L4", "total")}, flush=True)
        if rows:
            with open(ROOT / f"data/worldeval/{s}/metrics_v2/_summary.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(sorted(rows, key=lambda r: r["name"]))
