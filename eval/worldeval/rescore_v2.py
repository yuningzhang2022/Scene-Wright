"""Aggregate per-class WorldEval metrics into L1-L4 and total scores, and rewrite _summary.csv.
    python3 eval/worldeval/rescore_v2.py S1_001 [...]
Version worldeval-v0.11: per-class metrics combined via harmonic mean (classes absent in GT are skipped):
  L1 = mean(H(BEV IoU per class), height)
  L2 = mean(H(F per class), H(W1 score per class), object F1)
  L3 = mean(H(depth inlier per class), H(normal per class))
  L4 = mean(DINO, colour)
  total = mean(L1..L4)"""
import sys, json, csv, math, pathlib, statistics as st
ROOT = pathlib.Path(__file__).resolve().parents[2]; VERSION = "worldeval-v0.11-261115"; C = ("ground", "building", "object")
def am(v, need=None):
    v = list(v)
    if None in v or (need and len(v) != need): return None
    return round(st.mean(v), 4) if v else None
def hm(d):
    """harmonic mean over the classes present (value not None); any class at 0 -> 0."""
    v = [x for x in d.values() if x is not None]
    if not v: return None
    return 0.0 if min(v) <= 0 else round(len(v) / sum(1 / x for x in v), 4)
def w1score(w):   # v0.10: one grid, 3.2 m cells, exact EMD for every world (metrics_v2.w1 solves a cost matrix too large at 3.2 m on 6.4 m cells)
    w = w.get("3.2")
    if not w or "skipped" in w: return None
    return 0.0 if w.get("empty") else math.exp(-w["w_m"] / 5)
for S in sys.argv[1:]:
    D = ROOT / f"data/worldeval/{S}/metrics_v2"; rows = []
    for f in sorted(D.glob("*.json")):
        r = json.load(open(f)); sc = r["scores"]
        h = sc.get("height")
        if h is None and sc.get("bev_bld") is not None: h = 0.0
        sc["height"] = h
        BC = list((r.get("bev3") or {}).get("cells", {})) or list(C)   # S5: bank / channel / object
        bev = {k: r["bev3"]["iou"].get(k) for k in BC} if r.get("bev3") else {}
        for k in BC:   # a class only one side has: IoU 0 (bev3.py already records it); neither side: None
            if k not in (r.get("bev3") or {}).get("iou", {}) and (r.get("bev3") or {}).get("cells", {}).get(k, [0, 0]) != [0, 0]: bev[k] = 0.0
        gtless = {k for k in C if not r["classes"][k].get("gt_m2")}   # v0.11: classes the GT lacks are skipped
        for k in BC:
            if (r.get("bev3") or {}).get("cells", {}).get(k, [1, 1])[0] == 0: bev[k] = None   # bev3 cells = [GT, world]
        cf = {k: (r["classes"][k]["F"]["f"] if r["classes"][k]["F"] and k not in gtless else None) for k in C}
        wv = {k: (w1score(r["classes"][k]["W"]) if r["classes"][k]["F"] and k not in gtless else None) for k in C}
        sy = r.get("l3symgeo") or {}   # v0.7: geometry passes (was l3sym on the textured passes)
        dep = {k: (sy[k]["depth"] if k in sy and k not in gtless else None) for k in C}; nrm = {k: (sy[k]["normal"] if k in sy and k not in gtless else None) for k in C}
        sc.update({"bev3_h": hm(bev), "class_f_h": hm(cf), "w1_h": hm(wv), "depth_h": hm(dep), "normal_h": hm(nrm)})
        sc["L1"] = am([sc["bev3_h"], h], 2); sc["L1_provisional"] = sc["L1"]
        ob = sc.get("obj_f1") if (r.get("objects") or {}).get("n_gt_inst", 1) else None; sc["L2"] = am([sc["class_f_h"], sc["w1_h"]] + ([ob] if ob is not None else []))
        sc["L3"] = am([sc["depth_h"], sc["normal_h"]], 2)
        sc["L4"] = am([sc["dino"], sc.get("chroma2")], 2)   # v0.6: colour = chroma2 on the scoring renders (what a viewer sees, lighting included)
        sc["total"] = am([sc["L1"], sc["L2"], sc["L3"], sc["L4"]], 4)
        r["metrics_version"] = VERSION; r["layers"] = __doc__.split("Version")[1].strip()
        json.dump(r, open(f, "w"), indent=1); rows.append({"name": r["name"], **sc})
    if rows:
        keys = sorted({k for r_ in rows for k in r_}, key=lambda k: (k != "name", k))
        with open(D / "_summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(S, len(rows), "rescored", VERSION)
