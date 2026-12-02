#!/usr/bin/env python3
"""Evaluate one submission against one scene (WorldEval v0.11, the paper's metric).

    python eval/evaluate.py --scene S1_001 --name my_run --blend /path/to/<run>/scenes/submission.blend \
        [--blender /path/to/blender] [--gpu 0] [-j 8]

Needs the scene's ground-truth side under data/ (see data/README.md) and, for this Python, the packages in
eval/requirements.txt (numpy, scipy, torch, transformers, pillow, POT). The world NAME must not start with "ans__".
Writes data/worldeval/<S>/metrics_v2/<NAME>.json (scores: L1-L4 and total) and prints the scores.

Stages (each skipped when its output exists; --force reruns them for this world):
  1 export     Blender: every rendered triangle of the submission with its root's class      export/<NAME>.npz
  2 seen       GPU: 0.2 m surface voxels visible from outside (81 directions)                 seen/<NAME>.npz
  3 render2    Blender GPU: scoring renders + depth / normal passes of the 8 held-out views    dino/renders_v5/<NAME>/
  4 geopass    Blender GPU: plain-material geometry passes of the same views (for L3)         dino/renders_geo/<NAME>/
  5 dino2      GPU: DINOv2-L patch cosine vs the GT renders                                   dino/dino_v5.json
  6 metrics_v2 CPU: per-class F, W1, depth / normal, colour, ...                              metrics_v2/<NAME>.json
  7 bev3, heightfix, objf1, chroma2, l3cb --sym   CPU items added to the same json
  8 rescore_v2 the layers L1-L4 and the total (harmonic mean over classes, v0.11)
"""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; WE = ROOT / "eval" / "worldeval"; PY = sys.executable


def run(cmd, env=None, log=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    with open(log, "a") if log else open(os.devnull, "w") as f:
        p = subprocess.run([str(c) for c in cmd], cwd=ROOT, env={**os.environ, **(env or {})}, stdout=f if log else None, stderr=subprocess.STDOUT if log else None)
    if p.returncode:
        raise SystemExit(f"failed ({p.returncode}): {cmd[:4]}" + (f"  see {log}" if log else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", required=True); ap.add_argument("--name", required=True); ap.add_argument("--blend", required=True)
    ap.add_argument("--blender", default=os.environ.get("BLENDER", "blender")); ap.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("-j", type=int, default=8); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); S, w, blend = a.scene, a.name, Path(a.blend).resolve()
    if w.startswith("ans__") or w == "gt": raise SystemExit("--name must not be 'gt' or start with 'ans__'")
    D = ROOT / "data" / "worldeval" / S
    for f in ("grid.json", "seen/gt.npz", "dino/cameras_v5.json", "dino/renders_v5/gt", "dino/renders_geo/gt"):
        if not (D / f).exists(): raise SystemExit(f"the GT side of {S} is missing ({D / f}); see data/README.md")
    for sub in ("logs", "export", "seen", "metrics_v2"): (D / sub).mkdir(parents=True, exist_ok=True)
    if a.force:
        for p in (D / f"export/{w}.npz", D / f"seen/{w}.npz", D / f"dino/renders_v5/{w}", D / f"dino/renders_geo/{w}", D / f"metrics_v2/{w}.json"):
            shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
        dj = D / "dino/dino_v5.json"
        if dj.exists():
            d = json.load(open(dj)); d.get("worlds", {}).pop(w, None); json.dump(d, open(dj, "w"), indent=1)
    gpu = {"CUDA_VISIBLE_DEVICES": a.gpu}; nature = S.startswith("S5_"); L = D / "logs" / f"eval_{w}.log"
    B = [a.blender, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1"]
    if not (D / f"export/{w}.npz").exists():
        run(B + [blend, "-P", WE / "export.py", "--", D / f"export/{w}.npz"] + (["--nature"] if nature else []), log=L)
    if not (D / f"seen/{w}.npz").exists():
        run([PY, WE / "seen.py", S, w], env=gpu, log=L)
    crop = []
    if nature:
        sys.path.insert(0, str(WE)); import s5prep
        crop = ["--crop", ",".join(str(v) for v in s5prep.readable(S)["site"]["bounds"])]
    for script, sub in (("render2.py", "renders_v5"), ("geopass.py", "renders_geo")):
        o = D / "dino" / sub / w
        if len(list(o.glob("nv*.npz"))) < 8:
            run(B + [blend, "-P", WE / script, "--", D / "dino/cameras_v5.json", o, "--only", "nv"] + crop, env=gpu, log=L)
    run([PY, WE / "dino2.py", S], env=gpu, log=L)
    run([PY, WE / "metrics_v2.py", S, "-j", a.j, "-p", w], log=L)
    run([PY, WE / "bev3.py", S], log=L)
    for script in ("heightfix.py", "objf1.py", "chroma2.py"):
        run([PY, WE / script, S, "-j", a.j], log=L)
    run([PY, WE / "l3cb.py", S, "-j", a.j, "--sym"], env={"RAYDIR": "renders_geo"}, log=L)
    run([PY, WE / "rescore_v2.py", S], log=L)
    r = json.load(open(D / f"metrics_v2/{w}.json")); sc = r["scores"]
    print(json.dumps({"scene": S, "world": w, "version": r.get("metrics_version"), **{k: sc.get(k) for k in ("L1", "L2", "L3", "L4", "total")}}))


if __name__ == "__main__":
    main()
