# SceneWright

A benchmark in which a coding agent reconstructs an outdoor 3D scene in Blender from calibrated observations — either nine selected images (T1, sparse views) or a drone video (T2, dense views) — and submits an editable `.blend` file. Submissions are evaluated against ground truth in the cameras' metric frame (no alignment) across four levels: layout (L1), semantics (L2), geometry (L3), and appearance (L4).

## Repository layout

```text
src/scenewright/   Agent runner, Blender MCP proxy, and harness adapters (opencode, codex, claude, gemini)
eval/              Evaluation driver (eval/evaluate.py) and WorldEval v0.11 metrics (eval/worldeval/)
docker/            Dockerfiles and compose setup for Blender + MCP proxy and agent harnesses
data/              Minimal end-to-end sample case (S1_001_T1 + S1_001 GT); full dataset distributed separately
tools/             Utility checks (tools/check_imports.py)
```

## 1. Data

A minimal working case (`S1_001_T1` and the precomputed ground-truth evaluation side for `S1_001`) is included under `data/` so you can verify the full pipeline end to end. See `data/README.md` for the directory layout when adding the full benchmark dataset (`S1_001_T1` … `S5_010_T1` and `S1_001_V1` … `S5_010_V1`).

## 2. Running an agent

Requirements: Linux, Docker with Compose, an NVIDIA GPU (Blender Cycles), Python >= 3.12 on the host.

```bash
# Build container images
docker/build.sh blender          # scenewright-blender: Blender 4.5.14 + MCP proxy
docker/build.sh agent            # scenewright-agent: Codex, opencode, media tools
docker/build.sh agent-claude     # optional: + Claude Code
docker/build.sh agent-gemini     # optional: + Gemini CLI

# Configure model endpoints and API keys
cp models.example.toml models.toml
export OPENAI_API_KEY=...        # match key_env in models.toml

# Run an agent on the bundled sample task
PYTHONPATH=src python3 -m scenewright run S1_001_T1 --harness codex --model gpt-example --gpu 0
```

Supported harnesses: `opencode`, `codex`, `claude`, `gemini`.

Each run writes to `output/<harness>/<model>/<YYMMDDHHMMSS>_<task>/`:

- `run.json`: timing, token usage, errors, submission status
- `scenes/submission.blend`: final submission used for evaluation
- `scenes/submissions/`: intermediate submissions
- `trajectory/`: MCP tool call logs, renders, and summary
- `agent.jsonl`: raw harness output

Container isolation:

- The agent container runs on a per-run internal Docker network with no direct external access.
- It can only reach Blender via the MCP proxy (`blender:8000`) and its configured model endpoint via an allow-list HTTP CONNECT proxy (`scenewright.egress`).
- Running `python3 -m scenewright network ensure` as root additionally installs iptables rules blocking private address ranges from the egress container.

Default budget is 3600 seconds (`case.json`); pass `--budget SECONDS` to shorten it for quick verification.

## 3. Evaluating a submission

```bash
python3 -m venv .venv && .venv/bin/pip install -r eval/requirements.txt
BLENDER=/path/to/blender-4.5.14-linux-x64/blender \
  .venv/bin/python eval/evaluate.py --scene S1_001 --name my_run \
  --blend output/.../scenes/submission.blend --gpu 0
```

This prints `L1`–`L4` and `total`, and writes detailed results to `data/worldeval/<scene>/metrics_v2/<name>.json`. Use Blender 4.5.14 to match the benchmark Cycles renderer.

Metrics (each in `[0, 1]`; `total` is the mean of `L1`–`L4`):

- **L1 (Layout)**: Per-class bird's-eye-view IoU (1 m cells) and height consistency.
- **L2 (Semantics)**: Per-class visible surface voxel F-score (0.2 m voxels; tolerances 0.5 / 1 / 2 m), per-class Wasserstein distance W1 (3.2 m cells), and object-instance F1.
- **L3 (Geometry)**: Depth inlier rate and normal consistency on 8 held-out views using plain-material geometry passes.
- **L4 (Appearance)**: DINOv2-L patch similarity and chroma-weighted colour histogram similarity on the 8 held-out views under benchmark lighting.

Classes are read from the `sw_category` custom property on root objects (`ground`, `building`, `object` for S1–S4; `ground`, `water`, `object` plus `sw_type` for S5 natural scenes). Per-class scores are aggregated with the harmonic mean.
