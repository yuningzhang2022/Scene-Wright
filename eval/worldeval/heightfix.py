"""Height-aware IoU over the union of 1 m building cells (or terrain relief cells for S5).
    python3 eval/worldeval/heightfix.py S1_001 [...] [-j 8]"""
import sys, json, pathlib, numpy as np, multiprocessing as mp
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import metrics_v2 as M
ROOT = M.ROOT; TAU_H = 3.0
TAU_T = float(__import__("os").environ.get("TAU_T", "0.5"))
RELIEF = 0.15
TAUS_S5 = (0.2, 0.5, 1.0)
def surf(S, sets):
    """Return building voxels for S1-S4, or ground+water surface voxels for S5."""
    return np.concatenate([sets["ground"], sets["building"]]) if S.startswith("S5_") else sets["building"]
def init(S):
    global SS, GTOP, TAU
    SS = S; G, _, _, g = M.load(S, "gt"); GTOP = M.top_by_cell(surf(S, G), np.array(g["lo"])); TAU = TAU_T if S.startswith("S5_") else TAU_H
def one(name):
    src = "gt" if name in ("ref__gt_grey", "ref__gt_self") else name
    A, _, _, g = M.load(SS, src); atop = M.top_by_cell(surf(SS, A), np.array(g["lo"]))
    if SS.startswith("S5_"):
        keys = {k for k, z in GTOP.items() if z > RELIEF} | {k for k, z in atop.items() if z > RELIEF}
        gt_, at_ = {k: GTOP[k] for k in keys if k in GTOP}, {k: atop[k] for k in keys if k in atop}
    else: gt_, at_ = GTOP, atop
    both = [k for k in gt_ if k in at_]; union = len(set(gt_) | set(at_))
    GTOP_, atop_ = gt_, at_
    dh = np.array([abs(float(GTOP_[k]) - float(atop_[k])) for k in both])
    sc = lambda t: round(float(np.maximum(0.0, 1 - dh / t).sum()) / union, 4) if union else None
    h = {"cells_gt": len(GTOP), "cells_a": len(atop), "cells_both": len(both), "cells_union": union,
         "mean_abs_dh_m_on_both": round(float(dh.mean()), 2) if both else None, "tau_m": TAU, "score": sc(TAU)}
    if SS.startswith("S5_"): h["score_by_tau"] = {str(t): sc(t) for t in TAUS_S5}   # S5: also 0.2 / 0.5 / 1 m
    return name, h
if __name__ == "__main__":
    j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
    for S in [a for i, a in enumerate(sys.argv[1:], 1) if a != "-j" and sys.argv[i - 1] != "-j"]:
        D = ROOT / f"data/worldeval/{S}/metrics_v2"; names = sorted(f.stem for f in D.glob("*.json") if not f.stem.startswith("ans__") and M.has_data(S, f.stem))
        with mp.get_context("fork").Pool(j, initializer=init, initargs=(S,)) as p:
            for name, h in p.imap_unordered(one, names):
                f = D / f"{name}.json"; r = json.load(open(f)); r["height"] = h; r["scores"]["height"] = h["score"]
                for t, v in (h.get("score_by_tau") or {}).items(): r["scores"][f"height@{t}"] = v
                json.dump(r, open(f, "w"), indent=1)
        print(S, "height v2 done", len(names), flush=True)
