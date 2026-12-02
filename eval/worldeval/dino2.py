"""DINOv2-L patch cosine similarity on the 8 held-out renders (nv1..nv8) against GT.
    python3 eval/worldeval/dino2.py S1_001 [...]"""
import sys, json, pathlib, numpy as np, torch
from PIL import Image
from transformers import AutoModel
ROOT = pathlib.Path(__file__).resolve().parents[2]; NAME, (W, H) = "facebook/dinov2-large", (672, 504)
model = AutoModel.from_pretrained(NAME, torch_dtype=torch.float32).cuda().eval()
mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CAMS = [f"nv{k}" for k in range(1, 9)]
@torch.no_grad()
def feats(d):
    out = {}
    for c in CAMS:
        f = d / f"{c}.png"
        if not f.exists(): continue
        im = Image.open(f).convert("RGB"); w, h = (W, W) if im.width == im.height else (W, H)
        x = ((torch.from_numpy(np.asarray(im.resize((w, h), Image.BICUBIC))).permute(2, 0, 1).float() / 255 - mean) / std)[None].cuda()
        t = model(pixel_values=x).last_hidden_state[0].float()
        out[c] = (torch.nn.functional.normalize(t[0], dim=0), torch.nn.functional.normalize(t[1:], dim=1))
    return out
for S in sys.argv[1:]:
    import os
    D = ROOT / f"data/worldeval/{S}/dino"; R = D / "renders_v5"; out = D / os.environ.get("DINO_OUT", "dino_v5.json")
    res = json.load(open(out))["worlds"] if out.exists() else {}
    if not (R / "gt").exists(): print("no gt renders", S); continue
    gt = feats(R / "gt")
    dirs = {p.name: p for root in os.environ.get("EXTRA", "").split() for p in (pathlib.Path(root) / f"data/worldeval/{S}/dino/renders_v5").glob("*") if p.is_dir()}
    dirs.update({p.name: p for p in R.iterdir() if p.is_dir()})
    shard = os.environ.get("SHARD")
    names = sorted(n for n in dirs if n != "gt")
    if shard: i_, n_ = map(int, shard.split("/")); names = names[i_::n_]
    main = D / "dino_v5.json"; done = json.load(open(main))["worlds"] if shard and main.exists() else {}
    names = [n for n in names if not (n in done and len(done[n]) == 8 and max(f.stat().st_mtime for f in dirs[n].glob("nv*.png")) <= main.stat().st_mtime)]
    for w in names:
        if w in res and len(res[w]) == 8 and (not out.exists() or max(f.stat().st_mtime for f in dirs[w].glob("nv*.png")) <= out.stat().st_mtime): continue
        fa = feats(dirs[w])
        if len(fa) < 8: continue
        res[w] = {c: {"global": round(float(gt[c][0] @ fa[c][0]), 4), "patch": round(float((gt[c][1] * fa[c][1]).sum(1).mean()), 4)} for c in CAMS if c in gt and c in fa}
        print("DINO", S, w, round(float(np.mean([v["patch"] for v in res[w].values()])), 3), flush=True)
    json.dump({"model": NAME, "cameras": CAMS, "worlds": res}, open(out, "w"), indent=1)
