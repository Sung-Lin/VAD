# Runner Clean PyTorch Rewrite — Design Spec

**Date:** 2026-04-19  
**Updated:** 2026-04-19  
**Status:** Implemented  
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

**DataContainer handling:** The mmdet3d DataLoader produces `mmcv.parallel.DataContainer` objects (not plain tensors). `mmcv.parallel.scatter_kwargs` is used in the training and eval loops to unwrap these containers and move tensors to GPU — replacing the role previously played by `MMDistributedDataParallel.scatter`.

---

## File Structure

```
runner/
├── configs/
│   ├── vad_base.yaml
│   └── vad_tiny.yaml
├── dataset.py      # build_dataloaders(cfg, rank, world_size) → (train_loader, val_loader)
├── model.py        # build_vad_model(cfg) → nn.Module (CPU, unwrapped)
├── train.py        # Entry: DDP init, epoch loop, ckpt, TensorBoard
├── test.py         # Entry: single-GPU eval, metrics to stdout + TensorBoard + .pkl
├── visualize.py    # Entry: BEV predictions from results.pkl → PNG images / mp4
└── utils.py        # AverageMeter, bev_render(), log_step(), log_val()
```

---

## YAML Config Schema

```yaml
model:
  type: VAD
  config: projects/configs/VAD/VAD_base_stage_2.py   # mmcv .py config (model block reused)

data:
  root: data/nuscenes
  canbus: data/can_bus          # used by create_data.py only; not read at train/eval time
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
  resume: null                # set to checkpoint path to resume

log:
  work_dir: work_dirs/vad_base
  log_interval: 50            # steps between log lines
  tensorboard_port: 6006      # informational only; TensorBoard is started separately
```

CLI: `--config path/to/cfg.yaml`. No runtime key overrides; edit the YAML file directly.

---

## Component Responsibilities

### `model.py`

**Public API:** `build_vad_model(cfg) → nn.Module`

- Calls `mmcv.Config.fromfile(cfg.model.config)` to parse the original mmcv `.py` config.
- Calls `_import_plugin(mm_cfg)` which does `importlib.import_module('projects.mmdet3d_plugin')` — this registers all custom modules (detectors, heads, transforms) in the mmdet3d registry before `build_model` is called.
- Calls `mmdet3d.models.build_model(mm_cfg.model, train_cfg=..., test_cfg=...)`.
- Calls `model.init_weights()` (loads pretrained backbone if specified in the mmcv config).
- Returns the model on CPU. DDP wrapping is done in `train.py`.

### `dataset.py`

**Public API:** `build_dataloaders(cfg, rank, world_size) → (train_loader, val_loader)`

- Parses the same mmcv `.py` config and **overrides** `data.train.data_root`, `data.train.ann_file`, `data.val.data_root`, `data.val.ann_file` with values from the YAML — so the on-disk mmcv config is never modified.
- Builds datasets with `mmdet3d.datasets.build_dataset`.
- Builds loaders with `projects.mmdet3d_plugin.datasets.builder.build_dataloader` (the custom builder that handles `DistributedGroupSampler` needed for temporal sequence grouping).
- `train_loader` uses distributed sampler when `world_size > 1`; `val_loader` always uses a single-process sampler (distributed eval is inaccurate).

### `train.py`

**Entry point:** `python runner/train.py --config <yaml>`

- Reads `RANK`, `LOCAL_RANK`, `WORLD_SIZE` from environment (set by `torchrun`; defaults to 0/0/1 for single-GPU).
- Calls `dist.init_process_group("nccl")` only when `world_size > 1`.
- Wraps model in `DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)`.
- **Data scatter:** each batch is processed with `mmcv.parallel.scatter_kwargs((), data, target_gpus=[local_rank])` to unwrap `DataContainer` objects and move tensors to the correct GPU.
- Optimizer: `AdamW(lr=base_lr, weight_decay=weight_decay)`.
- Grad clip: `clip_grad_norm_(model.parameters(), grad_clip)`.
- Calls `model.set_epoch(epoch)` each epoch if available (used by VAD head for LR warmup).
- Calls `sampler.set_epoch(epoch)` each epoch for correct distributed shuffle.
- Checkpoint: saves `{epoch, model_state, optimizer_state, cfg}` dict; atomic write (`.tmp` → rename); rank-0 only.
- Resume: restores model + optimizer state from `cfg.train.resume` path.
- Signal handler: on `SIGINT` / `SIGTERM`, saves `work_dir/emergency_ckpt.pth` (rank-0) then exits.
- Logs one line per `log_interval` steps; one summary block per epoch end.

### `test.py`

**Entry point:** `python runner/test.py --config <yaml> --ckpt <pth> [--out <pkl>]`

- Asserts `WORLD_SIZE == 1`; raises `RuntimeError` with a clear message if multi-GPU is detected.
- Loads checkpoint `model_state` with `strict=True`.
- Resets `model.prev_frame_info` before the eval loop (temporal BEV state must start fresh).
- Uses `scatter_kwargs` for DataContainer unwrapping, same as `train.py`.
- Collects all results into a list, then calls `val_dataset.evaluate(results, metric='bbox')` for nuScenes metrics.
- Separately aggregates `plan_L2_*` and `plan_obj_col_*` from `result['metric_results']` (only for samples where `fut_valid_flag=True`).
- Saves results list to `--out` path (default `work_dir/results_nusc.pkl`).
- Writes planning metrics and BEV images to TensorBoard.

### `visualize.py`

**Entry point:** `python runner/visualize.py --results <pkl> --save-dir <dir> [--video] [--fps N] [--max-samples N]`

- Auto-detects pkl format:
  - **Raw list** (from `runner/test.py`): iterates results and calls `bev_render()` directly.
  - **Formatted dict** (from `tools/test.py`, with `results`/`map_results`/`plan_results` keys): falls back to the original `tools/analysis_tools/visualization.py` rendering path (requires NuScenes).
- Saves per-sample BEV PNGs as `bev_000000.png`, `bev_000001.png`, …
- With `--video`: stitches all frames into `vis.mp4` via OpenCV.

### `utils.py`

- **`AverageMeter`** — running mean; `.update(val, n)`, `.avg` property.
- **`bev_render(result, conf_th=0.4, map_conf_th=0.6) → np.ndarray`** — renders a single result dict (from `forward_test`) to an HxWx3 RGB numpy array without any NuScenes dependency:
  - Map vectors from `pts_bbox['map_pts_3d']` / `map_scores_3d` / `map_labels_3d`
  - Agent boxes from `pts_bbox['boxes_3d'].corners` (BEV footprint) + `scores_3d` / `labels_3d`
  - Agent trajectories from `pts_bbox['trajs_3d']` (shape `[N, fut_mode, fut_ts, 2]`, per-step offsets)
  - Ego plan from `pts_bbox['ego_fut_preds']` (shape `[num_modes, fut_ts, 2]`) selected by `ego_fut_cmd`
  - Uses `_fig_to_array()` (renders matplotlib figure to PNG buffer via PIL, returns numpy)
- **`log_step(writer, losses, lr, step)`** — writes `train/loss_*` and `train/lr`.
- **`log_val(writer, metrics, bev_images, epoch)`** — writes `val/L2_*`, `val/Col_*` (via `_metric_to_tag()`), and `val/bev_vis` image grid.
- **`_metric_to_tag(key)`** — maps `plan_L2_Xs` → `val/L2_Xs`, `plan_obj_col_Xs` → `val/Col_Xs`.

---

## CLI Reference

### `runner/train.py`

```
python runner/train.py --config CONFIG

  --config    Path to runner YAML config (required)
```

### `runner/test.py`

```
python runner/test.py --config CONFIG --ckpt CKPT [--out OUT]

  --config    Path to runner YAML config (required)
  --ckpt      Path to checkpoint .pth file (required)
  --out       Path to save results .pkl
              (default: <work_dir>/results_nusc.pkl)
```

### `runner/visualize.py`

```
python runner/visualize.py --results RESULTS --save-dir SAVE_DIR [options]

  --results       Path to results .pkl (required)
  --save-dir      Directory to write BEV PNGs (required)
  --video         Also stitch frames into vis.mp4
  --fps N         Video frame rate (default: 10)
  --max-samples N Limit number of rendered samples (default: all)
```

---

## Data Flow (Training)

```
torchrun sets RANK / LOCAL_RANK / WORLD_SIZE
  └── dist.init_process_group("nccl")   [only if world_size > 1]
  └── model = build_vad_model(cfg).cuda()
  └── model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
  └── train_loader, val_loader = build_dataloaders(cfg, rank, world_size)

epoch loop
  └── sampler.set_epoch(epoch)
  └── model.set_epoch(epoch)
  └── for batch in train_loader
        _, batch = scatter_kwargs((), batch, target_gpus=[local_rank])
        batch = batch[0]                    # unwrap DataContainers, tensors on GPU
        model.train()
        losses = model(return_loss=True, **batch)
        loss = sum(v for v in losses.values() if v.requires_grad)
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        [every log_interval steps, rank-0] → TensorBoard train/*

  └── [every val_interval epochs]
        _reset_temporal_state(model)        # clear prev_frame_info
        model.eval()
        for batch in val_loader
          _, batch = scatter_kwargs((), batch, target_gpus=[local_rank])
          results = model(return_loss=False, rescale=True, **batch[0])
        _aggregate_metrics(results)         # avg plan metrics over valid samples
        bev_render(results[:4])             # first 4 samples → TensorBoard val/bev_vis
        [rank-0] log_val(writer, ...)
        [rank-0] save_checkpoint(...)
```

**Note on temporal BEV:** `VAD.forward_train()` internally calls `obtain_history_bev()` on frames 0..N-2 under `torch.no_grad()`, then trains on frame N. The runner feeds the batched sequence tensor as-is — no manual temporal unrolling needed.

**Note on val temporal state:** The model tracks `prev_frame_info` (scene_token, prev_bev, prev_pos, prev_angle) across consecutive frames. `_reset_temporal_state()` clears this before each val pass. The model's `forward_test` method automatically detects scene boundaries from `img_metas[0][0]['scene_token']` and resets `prev_bev` accordingly.

---

## Error Handling

| Scenario | Behaviour |
|----------|-----------|
| Missing YAML key | `EasyDict` raises `KeyError` at first access; fail fast |
| Checkpoint write interrupted | Atomic save: write to `<path>.tmp` then `os.replace` → no corruption |
| `SIGINT` / `SIGTERM` | rank-0 saves `work_dir/emergency_ckpt.pth` then exits cleanly |
| Multi-GPU eval attempted | `RuntimeError` with explanation before any GPU work starts |
| `bev_render` failure | Caught per-sample; warning printed, image skipped (eval continues) |

---

## Git Branch Strategy

All work done on `feature/runner` branch. `main` retains the original mmcv-based code untouched, allowing rollback via `git checkout main`.

---

## TensorBoard Tags

| Tag | Logged at |
|-----|-----------|
| `train/loss_*` (per loss key) | every `log_interval` steps |
| `train/lr` | every `log_interval` steps |
| `val/L2_{1,2,3}s` | end of each val epoch (mapped from `plan_L2_*`) |
| `val/Col_{1,2,3}s` | end of each val epoch (mapped from `plan_obj_col_*`) |
| `val/bev_vis` | end of each val epoch (image grid, first 4 samples) |
| `test/*` | after `runner/test.py` completes (nuScenes detection metrics) |

---

## Out of Scope

- VADv2 support (not included in this rewrite)
- Mixed precision (fp16) training
- Automatic hyperparameter search
- Config key overrides via CLI (edit YAML directly)
