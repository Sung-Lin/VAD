# Runner Clean PyTorch Rewrite — Design Spec

**Date:** 2026-04-19  
**Status:** Approved  
**Branch:** `feature/runner`

---

## Background

The current VAD training infrastructure depends on mmcv's `EpochBasedRunner`, hook system, and `mmdet3d`-managed config. These are opaque, hard to debug, and tightly coupled. This rewrite creates a standalone `runner/` directory that replaces the training/eval/visualize entry points with native PyTorch code, while leaving all model and dataset code under `projects/mmdet3d_plugin/` untouched.

---

## Architecture: Hybrid Approach

**Core principle:** borrow mmcv's *registry* (for model/dataset construction), discard mmcv's *runner* (training execution).

```
YAML config (hyperparams + paths)
  ├── model.py   → mmcv.Config.fromfile(yaml.model.config) → build_model()
  ├── dataset.py → same config → build_dataset() → DistributedDataLoader
  └── train.py   → DDP(model) + AdamW + epoch loop
                     → TensorBoard (loss, lr, val metrics, BEV vis)
```

`train.py` imports zero mmcv runner or hook code. The mmcv dependency is isolated to `model.py` and `dataset.py` constructors only.

---

## File Structure

```
runner/
├── configs/
│   ├── vad_base.yaml
│   └── vad_tiny.yaml
├── dataset.py      # Thin wrapper: build_dataset() → DistributedDataLoader
├── model.py        # build_model() from mmdet3d registry
├── train.py        # Entry: DDP init, epoch loop, ckpt, TensorBoard
├── test.py         # Entry: single-GPU eval, metrics to stdout + TensorBoard
├── visualize.py    # Entry: BEV predictions from results.pkl → images/video
└── utils.py        # AverageMeter, BEV render, TensorBoard image builders
```

---

## YAML Config Schema

```yaml
model:
  type: VAD
  config: projects/configs/VAD/VAD_base_stage_2.py   # mmcv .py config (model block only)

data:
  root: data/nuscenes
  canbus: data/can_bus
  ann_train: data/nuscenes/vad_nuscenes_infos_temporal_train.pkl
  ann_val:   data/nuscenes/vad_nuscenes_infos_temporal_val.pkl
  num_workers: 4
  batch_size_per_gpu: 1

train:
  epochs: 12
  base_lr: 2.0e-4
  weight_decay: 0.01
  grad_clip: 35.0
  checkpoint_interval: 1      # save every N epochs
  val_interval: 1             # run val every N epochs
  resume: null                # path to checkpoint, or null

log:
  work_dir: work_dirs/vad_base
  log_interval: 50            # steps between log lines
  tensorboard_port: 6006
```

CLI: `--config path/to/cfg.yaml`. No runtime key overrides; edit the YAML file directly.

---

## Component Responsibilities

### `model.py`
- `build_vad_model(cfg)` — calls `mmcv.Config.fromfile(cfg.model.config)`, then `mmdet3d.models.build_model(mm_cfg.model)`
- Returns raw `nn.Module`; DDP wrapping is done in `train.py`
- Loads pretrained backbone weights if specified in mmcv config

### `dataset.py`
- `build_dataloaders(cfg, rank, world_size)` — builds train and val datasets via mmdet3d registry
- Returns `(train_loader, val_loader)` as plain `torch.utils.data.DataLoader`
- Uses `DistributedSampler` for multi-GPU; falls back to standard sampler for single-GPU

### `train.py`
- Detects single vs multi-GPU via `CUDA_VISIBLE_DEVICES` / `LOCAL_RANK` env vars
- Calls `torch.distributed.init_process_group("nccl")` only when `world_size > 1`
- Wraps model in `DistributedDataParallel` (multi-GPU) or leaves unwrapped (single-GPU)
- Optimizer: `AdamW(lr=base_lr, weight_decay=weight_decay)`
- Grad clip: `torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)`
- Checkpoint: saves `{epoch, model_state, optimizer_state, cfg}` dict every `checkpoint_interval` epochs; only rank-0 writes
- Resume: restores model + optimizer state from checkpoint path in config
- Logs one line per `log_interval` steps; one block per epoch (val metrics)

### `test.py`
- Single-GPU only (multi-GPU eval is inaccurate per CLAUDE.md)
- Loads checkpoint, runs eval loop, collects results into a `.pkl`
- Calls nuScenes eval API for detection metrics
- Writes metrics to stdout and TensorBoard

### `visualize.py`
- Reads `results_nusc.pkl` from a work_dir
- Calls BEV render logic from `utils.py` (which reuses `tools/analysis_tools/visualization.py` internals)
- Saves per-sample BEV PNG images; pass `--video` to additionally stitch into an mp4 via OpenCV

### `utils.py`
- `AverageMeter` — running mean for loss scalars
- `bev_render(result, img_metas)` → `np.ndarray` — renders agent boxes, map vectors, motion trajectories, ego plan on a BEV canvas; reuses geometry/color logic from `tools/analysis_tools/visualization.py`
- `log_step(writer, losses, lr, step)` — writes `train/loss_*` and `train/lr` to TensorBoard
- `log_val(writer, metrics, bev_images, epoch)` — writes `val/L2_*`, `val/Col_*`, `val/bev_vis`

---

## Data Flow (Training)

```
epoch loop
  └── for batch in train_loader
        model.train()
        losses = model(**batch)          # forward_train() handles temporal BEV internally
        loss = sum(losses.values())
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(...)
        optimizer.step()
        [every log_interval steps] → TensorBoard train/*

  └── [every val_interval epochs]
        model.eval()
        for batch in val_loader
          results = model(**batch)       # forward_test() with prev_frame_info reset per scene
        nusc_eval(results) → metrics
        bev_render(results[:N]) → images → TensorBoard val/bev_vis
        save checkpoint (rank-0 only)
```

**Note on temporal BEV:** `VAD.forward_train()` internally calls `obtain_history_bev()` on frames 0..N-2 under `torch.no_grad()`, then trains on frame N. The runner does not need to implement any temporal unrolling — it simply feeds the batched sequence tensor.

---

## Error Handling

- Config validation at startup: missing required keys raise `ValueError` with field name
- Checkpoint save is atomic (write to `.tmp` then rename) to avoid corruption on interrupt
- `SIGINT` / `SIGTERM`: catches signal, saves emergency checkpoint before exit (rank-0 only)
- Single-GPU eval enforced: `test.py` asserts `world_size == 1` and prints a clear message if multi-GPU is detected

---

## Git Branch Strategy

All work done on `feature/runner` branch. `main` retains the original mmcv-based code untouched, allowing rollback via `git checkout main`.

---

## TensorBoard Tags

| Tag | Logged at |
|-----|-----------|
| `train/loss_*` (per loss key) | every `log_interval` steps |
| `train/lr` | every `log_interval` steps |
| `val/L2_{1,2,3}s` | end of each val epoch |
| `val/Col_{1,2,3}s` | end of each val epoch |
| `val/bev_vis` | end of each val epoch (image grid) |

---

## Out of Scope

- VADv2 support (not included in this rewrite)
- Mixed precision (fp16) training
- Automatic hyperparameter search
