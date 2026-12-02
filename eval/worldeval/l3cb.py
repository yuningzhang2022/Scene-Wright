"""Class-balanced held-out view depth inlier rate and normal consistency (L3).
    python3 eval/worldeval/l3cb.py S1_001 [...] [-j 8] [--sym]"""
import sys, json, pathlib, numpy as np, multiprocessing as mp
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import metrics_v2 as M
ROOT = M.ROOT; TAU = (0.5, 1.0, 2.0); CLS = {"ground": 1, "building": 2, "object": 4}
SYM = "--sym" in sys.argv

def label(bits):   # building > object > ground, 0 = none
    return np.where((bits & 2) > 0, 2, np.where((bits & 4) > 0, 4, np.where((bits & 1) > 0, 1, 0)))

def init(S):
    global G, GL, CAMS, SS
    SS = S; M.init(S); G = M.GRAYS; GL = {c: label(M.GCLS[c]) for c in M.GCLS}; CAMS = M.CAMS_V5

def one(name):
    src = "gt" if name in ("ref__gt_self", "ref__gt_grey") else name
    A = M.rays(SS, "gt" if name == "ref__gt_self" else name)
    if len(A) < 8: return name, None
    V = M.VoxClass(SS, src); acc = {k: {"d": {t: 0 for t in TAU}, "b": 0, "ns": 0.0, "ng": 0, "na": 0, "e": 0} for k in CLS}
    for c in M.CAMS:
        g, a = G[c], A[c]; dg, da = g["depth"], a["depth"]; hg, ha = dg > 0, da > 0; b = hg & ha; dd = np.abs(dg - da)
        dirs, pos = M.ray_dirs(CAMS[c], da.shape[1], da.shape[0]); Pa = pos + dirs * da[..., None]
        al = label(np.where(ha, V.at(Pa) | V.at(Pa - 0.15 * dirs) | V.at(Pa + 0.15 * dirs), 0))
        gcl = np.where(hg, np.where(GL[c] > 0, GL[c], 1), 0); acl = np.where(ha, np.where(al > 0, al, 1), 0)   # unresolved hits count as ground
        cls = np.where(gcl > 0, gcl, acl)
        ngv, nav = g["normal"].astype(np.float32), a["normal"].astype(np.float32)
        cosv = np.abs((ngv * nav).sum(-1)) / np.maximum(np.linalg.norm(ngv, axis=-1) * np.linalg.norm(nav, axis=-1), 1e-6); m = b & (dd <= 1.0)
        for k, bit in CLS.items():
            sel = ((gcl == bit) | (acl == bit)) if SYM else (cls == bit); A_ = acc[k]; bs = b & sel; A_["b"] += int(bs.sum()); A_["e"] += int(((hg | ha) & sel).sum())
            for t in TAU: A_["d"][t] += int((bs & (dd <= t)).sum())
            A_["ns"] += float((cosv * (m & sel)).sum()); A_["ng"] += int((hg & sel).sum()); A_["na"] += int((ha & sel).sum())
    per = {}
    for k, A_ in acc.items():
        if A_["e"] == 0: continue
        dep = float(np.mean([A_["d"][t] / A_["b"] for t in TAU])) if A_["b"] else 0.0
        nrm = 0.5 * ((A_["ns"] / A_["ng"] if A_["ng"] else 0.0) + (A_["ns"] / A_["na"] if A_["na"] else 0.0))
        per[k] = {"depth": round(dep, 4), "normal": round(nrm, 4), "hit": round(A_["b"] / A_["e"], 4), "rays": A_["e"]}
    return name, per

if __name__ == "__main__":
    j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
    scenes = [a for i, a in enumerate(sys.argv[1:], 1) if a not in ("-j", "--sym") and sys.argv[i - 1] != "-j"]
    for S in scenes:
        D = ROOT / f"data/worldeval/{S}/metrics_v2"; names = sorted(f.stem for f in D.glob("*.json") if not f.stem.startswith("ans__") and M.has_data(S, f.stem))
        with mp.get_context("fork").Pool(j, initializer=init, initargs=(S,)) as p:
            for name, per in p.imap_unordered(one, names):
                f = D / f"{name}.json"; r = json.load(open(f))
                tag = ("sym" if SYM else "cb") + ("geo" if M.RAYDIR == "renders_geo" else ""); r[f"l3{tag}"] = per
                for k in ("depth", "normal", "hit"):
                    r["scores"][f"{k}_{tag}"] = round(float(np.mean([v[k] for v in per.values()])), 4) if per else None
                json.dump(r, open(f, "w"), indent=1)
        print(S, "l3cb done", len(names), flush=True)
