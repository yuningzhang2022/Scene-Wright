"""Recompute object-instance F1 from seen voxels.
    python3 eval/worldeval/objf1.py S1_001 [...] [-j 8]"""
import sys, json, pathlib, numpy as np, multiprocessing as mp
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import metrics_v2 as M
ROOT = M.ROOT
def init(S):
    global GI, NGT, H, SS
    SS = S; _, gijk, _, g = M.load(S, "gt"); GI = M.instances(gijk); H = g["h"]
    rd = __import__("s5prep").readable(S); NGT = sum(1 for u in rd["units"] if u["category"] != "building")
def one(name):
    src = "gt" if name == "ref__gt_grey" else name
    _, aijk, _, _ = M.load(SS, src); ai = M.instances(aijk); om = M.match(GI, ai, H)
    obj = {"n_gt_items": NGT, "n_gt_inst": len(GI), "n_a_inst": len(ai), **(om or {})}; f1 = om["f1"] if om else None
    if NGT and abs(len(GI) - NGT) > 0.3 * NGT: obj["warning"] = "GT instances far from the GT item count (small items below 2 m2)"
    return name, obj, f1
if __name__ == "__main__":
    j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
    for S in [a for i, a in enumerate(sys.argv[1:], 1) if a != "-j" and sys.argv[i - 1] != "-j"]:
        D = ROOT / f"data/worldeval/{S}/metrics_v2"; names = sorted(f.stem for f in D.glob("*.json") if not f.stem.startswith("ans__") and M.has_data(S, f.stem))
        with mp.get_context("fork").Pool(j, initializer=init, initargs=(S,)) as p:
            for name, obj, f1 in p.imap_unordered(one, names):
                f = D / f"{name}.json"; r = json.load(open(f)); r["objects"] = obj; r["scores"]["obj_f1"] = f1; json.dump(r, open(f, "w"), indent=1)
        print(S, "objf1 done", len(names), flush=True)
