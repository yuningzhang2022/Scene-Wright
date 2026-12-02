# Data layout

This package includes one minimal end-to-end sample case (`S1_001_T1` plus the precomputed ground-truth evaluation files for `S1_001`; no ground-truth `.blend` files are needed or included). The full 100-task dataset is distributed separately and unpacks into the same layout:

```text
data/
  tasks/
    _start/empty.blend                 Empty start scene for agent runs (sun and sky only, not GT)
    S1_001_T1/                         Multi-view image task (T1: 9 calibrated images)
      case.json                        Task metadata, tool mode, and time budget
      input/prompt.md                  Agent prompt
      input/views.json                 Camera intrinsics, extrinsics, and lighting per view
      input/views/view_1..9.{png,jpg}
    S1_001_V1/                         Drone video task (T2, in the full dataset)
      input/prompt.md, input/views.json, input/views/
      input/video/walk.mp4, input/video/trajectory.json
  worldeval/<scene>/                   Precomputed GT evaluation files (no GT .blend required)
    grid.json                          Shared 0.2 m voxel grid bounds
    seen/gt.npz                        Precomputed visible GT surface voxels
    bev3_gt.npy                        Precomputed 1 m GT BEV class map
    dino/cameras_v5.json               8 held-out evaluation cameras (nv1..nv8)
    dino/renders_v5/gt/nv*.{png,npz}   GT scoring renders and passes (L4)
    dino/renders_geo/gt/nv*.npz        GT plain-material geometry passes (L3)
  gt_readable/<scene>/readable.json    Site bounds and GT unit categories (S1-S4; S5 stores under worldeval/<scene>/)
```
