"""Chroma-weighted CIELAB a*b* 16x16 histogram similarity (Ruzicka / weighted Jaccard) over held-out views.
    python3 eval/worldeval/chroma2.py S1_001 [...] [-j 8]"""
import sys, json, pathlib, numpy as np, multiprocessing as mp
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import metrics_v2 as M
ROOT = M.ROOT

def hist(L, roi):
    a, b = L[..., 1][roi], L[..., 2][roi]; c = np.hypot(a, b)
    ia, ib = np.clip(((a + 128) / 16).astype(int), 0, 15), np.clip(((b + 128) / 16).astype(int), 0, 15)
    return np.bincount(ia * 16 + ib, weights=c, minlength=256) / max(roi.sum(), 1)

def one(args):
    S, name = args
    src = "gt" if name == "ref__gt_self" else name
    per = {}
    for c in M.CAMS:
        fg, fa = ROOT / f"data/worldeval/{S}/dino/renders_v5/gt/{c}", ROOT / f"data/worldeval/{S}/dino/renders_v5/{src}/{c}"
        if not (fa.with_suffix(".png").exists() and fa.with_suffix(".npz").exists()): return S, name, None
        roi = (np.load(fg.with_suffix(".npz"))["depth"] > 0) | (np.load(fa.with_suffix(".npz"))["depth"] > 0)
        hg, ha = hist(M.lab_of(fg.with_suffix(".png")), roi), hist(M.lab_of(fa.with_suffix(".png")), roi)
        mx = np.maximum(hg, ha).sum(); per[c] = {"s": round(float(np.minimum(hg, ha).sum() / mx), 4) if mx > 1e-6 else 1.0,
                                                 "mass_gt": round(float(hg.sum()), 3), "mass_a": round(float(ha.sum()), 3)}
    return S, name, per

if __name__ == "__main__":
    j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
    scenes = [a for i, a in enumerate(sys.argv[1:], 1) if a != "-j" and sys.argv[i - 1] != "-j"]
    jobs = [(S, f.stem) for S in scenes for f in sorted((ROOT / f"data/worldeval/{S}/metrics_v2").glob("*.json")) if not f.stem.startswith("ans__") and M.has_data(S, f.stem)]
    with mp.get_context("fork").Pool(j) as p:
        for S, name, per in p.imap_unordered(one, jobs, chunksize=4):
            f = ROOT / f"data/worldeval/{S}/metrics_v2/{name}.json"; r = json.load(open(f))
            r["chroma2"] = per; r["scores"]["chroma2"] = round(float(np.mean([v["s"] for v in per.values()])), 4) if per and len(per) == 8 else None
            json.dump(r, open(f, "w"), indent=1)
    print("CHROMA2 done", len(jobs))
