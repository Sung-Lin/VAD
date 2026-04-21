# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 語言

請以繁體中文與使用者討論。

## Environment

```bash
source .envrc          # sets CUDA 11.3 + gcc-9 paths
conda activate vad     # Python 3.7, torch 1.9.1+cu111
```

The machine has 8× RTX 3090 GPUs. Training supports 1–8 GPU DDP. Always ask the user which GPUs to use before launching runs longer than ~10 minutes.

## Key Commands

**Data preparation** (generates `vad_nuscenes_infos_temporal_{train,val}.pkl`):
```bash
python tools/create_data.py nuscenes --root-path ./data/nuscenes --out-dir ./data/nuscenes \
  --extra-tag vad_nuscenes --version v1.0 --canbus ./data
```

**Train** (multi-GPU DDP):
```bash
./tools/dist_train.sh projects/configs/VAD/VAD_base_stage_2.py 8 --work-dir work_dirs/vad_base
# or equivalently:
python -m torch.distributed.launch --nproc_per_node=8 --master_port=2333 \
  tools/train.py projects/configs/VAD/VAD_base_stage_2.py --launcher pytorch --deterministic
```

**Eval** (single GPU only — multi-GPU eval gives inaccurate results):
```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py projects/configs/VAD/VAD_base_stage_2.py \
  /path/to/ckpt.pth --launcher none --eval bbox --tmpdir tmp
```

**Visualize**:
```bash
python tools/analysis_tools/visualization.py \
  --result-path /path/to/work_dir/prefix_results_nusc.pkl \
  --save-path /path/to/save/vis
```

## Architecture

VAD is an mmdetection3d-based end-to-end autonomous driving framework. It models the driving scene as a fully vectorized representation (no dense rasterized BEV).

**Plugin system**: All VAD-specific code lives under `projects/mmdet3d_plugin/`. Configs set `plugin=True` and `plugin_dir='projects/mmdet3d_plugin/'` to activate it.

**Core model files**:
- `projects/mmdet3d_plugin/VAD/VAD.py` — top-level detector (`VAD`, registered under `@DETECTORS`); handles multi-camera image extraction, temporal BEV accumulation (`prev_frame_info`), and planning metric tracking.
- `projects/mmdet3d_plugin/VAD/VAD_head.py` — `VADHead` (extends `DETRHead`); contains agent detection, map prediction, motion forecasting, and ego-planning heads plus their losses (Chamfer, trajectory warmup, planning constraint).
- `projects/mmdet3d_plugin/VAD/VAD_transformer.py` — deformable-attention BEV transformer (spatial cross-attention + temporal self-attention).
- `projects/mmdet3d_plugin/VAD/modules/` — spatial/temporal attention, encoder, decoder.
- `projects/mmdet3d_plugin/VAD/planner/` — planning metrics (STP3-based).
- `projects/mmdet3d_plugin/VAD/utils/` — Chamfer/plan losses, map utils, trajectory LR warmup.
- `projects/mmdet3d_plugin/datasets/nuscenes_vad_dataset.py` — custom nuScenes dataset loader.

**VADv2**: Lives in `VADv2/` — contains updated config (`VADv2_config_voca4096.py`) and head (`VADv2_head.py`). Designed to drop into the VADv1 training framework with a new vocabulary-based probabilistic planning head.

**Training strategy**: Two-stage configs are recommended.
- Stage 1 (`VAD_*_stage_1.py`): trains perception + prediction.
- Stage 2 (`VAD_*_stage_2.py`): full model including planning, using stage-1 checkpoint as init.
- End-to-end configs (`VAD_*_e2e.py`) train everything jointly.

**Model variants**: VAD-Tiny (lightweight, 16.8 FPS) and VAD-Base (higher accuracy, 4.5 FPS), both using ResNet-50 backbone.

## Important Notes

- **img_norm_cfg for pre-trained weights**: When reproducing results from released checkpoints, set `img_norm_cfg = dict(mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)` in the config. The default config was updated but pre-trained weights used the original normalization.
- **Eval must use 1 GPU**: distributed evaluation produces inaccurate results.
- **Dataset path**: nuScenes data expected at `./data/nuscenes/`, CAN bus at `./data/can_bus/`.
- **Pretrained backbone**: `ckpts/resnet50-19c8e357.pth` (download via `wget https://download.pytorch.org/models/resnet50-19c8e357.pth`).

---

## `runner/` — Clean PyTorch Rewrite

A standalone rewrite of train / eval / visualize under `runner/`, replacing mmcv's `EpochBasedRunner` and hook system with native PyTorch DDP. The original model code under `projects/mmdet3d_plugin/` is **imported unchanged**; only the training infrastructure is replaced.

### Design Decisions

| Concern | Decision |
|---|---|
| Distributed | `torch.distributed` + `DistributedDataParallel`; single-GPU falls back automatically (no `--launcher` flag needed) |
| Config | YAML files (`runner/configs/`) — edit the file directly, no CLI key overrides |
| Logging | One line per `log_interval` steps (loss + LR); one block per epoch (val metrics) |
| TensorBoard | `torch.utils.tensorboard.SummaryWriter`; bind to `0.0.0.0` so SSH tunnel works |
| Val visualizations | BEV scene (agent boxes + map predictions + motion forecasts + ego plan) logged as TensorBoard images |
| GPU flexibility | Detects `CUDA_VISIBLE_DEVICES` / `LOCAL_RANK` from environment; works identically on 1–8 GPUs |
| VADv2 | Not included in this rewrite |

### File Structure

```
runner/
├── configs/
│   ├── vad_base.yaml           # VAD-Base hyperparams & paths (for self-trained ckpts)
│   ├── vad_base_ckpt.yaml      # VAD-Base config for released VAD_base.pth checkpoint
│   └── vad_tiny.yaml           # VAD-Tiny hyperparams & paths
├── dataset.py              # build_dataloaders(): mmdet3d registry → DistributedDataLoader
├── model.py                # build_vad_model(): mmcv Config → mmdet3d build_model()
├── train.py                # Entry: DDP init, epoch loop, checkpointing, TensorBoard
├── test.py                 # Entry: single-GPU eval, metrics → stdout + TensorBoard
├── visualize.py            # Entry: BEV predictions from results .pkl → PNG images / mp4
└── utils.py                # AverageMeter, bev_render(), log_step(), log_val()
```

`vad_base_ckpt.yaml` 指向 `projects/configs/VAD/VAD_base_stage_2_ckpt.py`，該 config 使用 `mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False`，與官方釋出的 `ckpts/VAD_base.pth` 訓練時的 normalization 相符。

### YAML Config Schema

```yaml
model:
  type: VAD
  config: projects/configs/VAD/VAD_base_stage_2.py  # mmcv .py config (model block reused)

data:
  root: data/nuscenes
  canbus: data/can_bus                                # used by create_data.py only
  ann_train: data/nuscenes/vad_nuscenes_infos_temporal_train.pkl
  ann_val:   data/nuscenes/vad_nuscenes_infos_temporal_val.pkl
  num_workers: 4
  batch_size_per_gpu: 1

train:
  epochs: 12
  base_lr: 2.0e-4
  weight_decay: 0.01
  grad_clip: 35.0
  checkpoint_interval: 1   # save every N epochs
  val_interval: 1          # run val every N epochs
  resume: null             # set to checkpoint path to resume, e.g. work_dirs/vad_base/epoch_6.pth

log:
  work_dir: work_dirs/vad_base
  log_interval: 50         # training steps between log lines
  tensorboard_port: 6006
```

To switch to VAD-Tiny, use `runner/configs/vad_tiny.yaml` (points to `VAD_tiny_stage_2.py`, `work_dirs/vad_tiny`).

### `runner/train.py` — Training

```
usage: train.py --config CONFIG

required:
  --config    Path to runner YAML config
```

**Train (1 GPU):**
```bash
CUDA_VISIBLE_DEVICES=0 python runner/train.py --config runner/configs/vad_base.yaml
```

**Train (4 GPUs):**
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 runner/train.py \
  --config runner/configs/vad_base.yaml
```

**Train (8 GPUs):**
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 runner/train.py \
  --config runner/configs/vad_base.yaml
```

**Resume from checkpoint** — edit the YAML:
```yaml
train:
  resume: work_dirs/vad_base/epoch_6.pth
```

**Checkpoint files** saved to `work_dir/epoch_N.pth`. Each checkpoint contains:
- `epoch` — epoch number just completed
- `model_state` — model weights
- `optimizer_state` — AdamW state
- `cfg` — the YAML config dict

On `SIGINT` / `SIGTERM` (Ctrl-C or kill), an emergency checkpoint is written to `work_dir/emergency_ckpt.pth` before exit.

### `runner/test.py` — Evaluation

```
usage: test.py --config CONFIG --ckpt CKPT [--out OUT]

required:
  --config    Path to runner YAML config
  --ckpt      Path to checkpoint .pth file

optional:
  --out       Path to save results .pkl (default: work_dir/results_nusc.pkl)
```

**Eval (single GPU — multi-GPU eval is inaccurate):**
```bash
CUDA_VISIBLE_DEVICES=0 python runner/test.py \
  --config runner/configs/vad_base.yaml \
  --ckpt   work_dirs/vad_base/epoch_12.pth
```

**Save results to a custom path:**
```bash
CUDA_VISIBLE_DEVICES=0 python runner/test.py \
  --config runner/configs/vad_base.yaml \
  --ckpt   work_dirs/vad_base/epoch_12.pth \
  --out    work_dirs/vad_base/results_epoch12.pkl
```

Outputs printed to stdout:
- Per-sample progress every 200 steps
- nuScenes detection metrics (mAP, NDS, …)
- Planning metrics: `plan_L2_{1,2,3}s`, `plan_obj_col_{1,2,3}s`

### `runner/visualize.py` — BEV Visualization

```
usage: visualize.py --results RESULTS --save-dir SAVE_DIR [--video] [--fps FPS] [--max-samples N]
                    [--cameras] [--nuscenes-root ROOT]

required:
  --results        Path to results .pkl (raw list from runner/test.py, or formatted dict from tools/test.py)
  --save-dir       Directory to write BEV PNG images

optional:
  --video          Also stitch all frames into vis.mp4
  --fps            Video frame rate (default: 10)
  --max-samples    Limit number of rendered samples (default: all)
  --cameras        Composite BEV with 6 surrounding camera images (requires sample_token in pkl)
  --nuscenes-root  nuScenes dataroot for camera image lookup (default: data/nuscenes)
```

**Render all samples to PNGs (BEV only):**
```bash
python runner/visualize.py \
  --results  work_dirs/vad_base/results_nusc.pkl \
  --save-dir work_dirs/vad_base/vis
```

**Render BEV + 6 surrounding cameras (1920×1440 composite):**
```bash
python runner/visualize.py \
  --results       work_dirs/vad_base/results_nusc.pkl \
  --save-dir      work_dirs/vad_base/vis_cam \
  --cameras \
  --nuscenes-root data/nuscenes \
  --video
```

**Quick preview (first 50 samples only):**
```bash
python runner/visualize.py \
  --results     work_dirs/vad_base/results_nusc.pkl \
  --save-dir    work_dirs/vad_base/vis_preview \
  --max-samples 50 \
  --video
```

Output files:
- `save-dir/bev_000000.png`, `bev_000001.png`, … — per-sample images
- `save-dir/vis.mp4` — (if `--video`) stitched video

**Camera composite layout** (`--cameras`):
```
[ CAM_FRONT_LEFT | CAM_FRONT | CAM_FRONT_RIGHT ]
[              BEV (centered)                  ]
[ CAM_BACK_LEFT  | CAM_BACK  | CAM_BACK_RIGHT  ]
```
Output size: 1920×1440. Requires pkl generated by `runner/test.py` (contains `sample_token`).

### TensorBoard

TensorBoard logs are written to `work_dir` during both `train.py` and `test.py`.

**Start TensorBoard on the server:**
```bash
tensorboard --logdir work_dirs/vad_base --host 0.0.0.0 --port 6006
```

**View from a local browser via SSH tunnel:**
```bash
# On your local machine:
ssh -L 6006:localhost:6006 <user>@<server>
# Then open: http://localhost:6006
```

**TensorBoard tags:**

| Tag | Logged at |
|-----|-----------|
| `train/loss_*` (one per loss key) | Every `log_interval` steps |
| `train/lr` | Every `log_interval` steps |
| `val/L2_{1,2,3}s` | End of each val epoch |
| `val/Col_{1,2,3}s` | End of each val epoch |
| `val/bev_vis` | End of each val epoch — grid of BEV images (agent boxes, map lines, trajectories, ego plan) |
| `test/loss_*` | After `runner/test.py` completes |

---

## `runner/` 測試計畫

此計畫用於驗證 runner rewrite 所有功能。共 6 個 phase，依序執行。

### 已知修正

**checkpoint 載入**：`runner/test.py` 同時支援 mmcv runner 格式（`state_dict`）與新 runner 格式（`model_state`）：
```python
state = ckpt.get('model_state', ckpt.get('state_dict', ckpt))
```

**PIL.Image.ANTIALIAS**：Pillow ≥10 移除了 `ANTIALIAS`，改名為 `LANCZOS`。`runner/train.py`、`runner/test.py`、`runner/visualize.py` 均已在頂部加入相容 shim：
```python
import PIL.Image
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS
```

**`trajs_3d` shape**：VAD head 輸出的 agent 軌跡 shape 為 `[N, fut_mode, fut_ts*2]`（e.g. `[100, 6, 12]`），`bev_render()` 已修正可正確 reshape 為 `[N, fut_mode, fut_ts, 2]`。

**`sample_token` 必須在 `evaluate()` 之後附加**：`format_results()` 會迭代 `results[0]` 的所有 key，若在 eval 前將 `sample_token` 寫入 result dict，它會被當成額外的 bbox 格式名稱處理，導致 `TypeError: string indices must be integers`。`runner/test.py` 已將 `sample_token` 的附加移至 `val_dataset.evaluate()` 之後。

### Phase 1 — 匯入檢查（~30 秒）

```bash
python -c "
import sys; sys.path.append('')
from runner.model import build_vad_model
from runner.dataset import build_dataloaders
from runner.utils import bev_render, AverageMeter, log_step, log_val
print('All imports OK')
"
```

驗證：印出 `All imports OK`，無任何 ImportError。

### Phase 2 — 模型 + 資料集建構（~2–3 分鐘）

```bash
CUDA_VISIBLE_DEVICES=0 python -c "
import sys; sys.path.append('')
from easydict import EasyDict; import yaml
from runner.model import build_vad_model
from runner.dataset import build_dataloaders
with open('runner/configs/vad_base.yaml') as f:
    cfg = EasyDict(yaml.safe_load(f))
model = build_vad_model(cfg)
print(f'Model OK: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params')
train_loader, val_loader = build_dataloaders(cfg, rank=0, world_size=1)
print(f'Train: {len(train_loader)} batches  Val: {len(val_loader)} batches')
"
```

驗證：印出模型參數量與 train/val batch 數，無錯誤。

### Phase 3 — 訓練驗證

#### 執行前準備

1. `nvidia-smi` 確認空閒 GPU，決定要用哪幾張卡
2. 修改 `runner/configs/vad_base.yaml`（測試期間暫用較短設定）：

```yaml
train:
  epochs: 2
  log_interval: 10
log:
  work_dir: work_dirs/vad_train_test   # 與正式訓練隔離
```

#### 3a — Single GPU（~25 分鐘 / epoch）

```bash
CUDA_VISIBLE_DEVICES=<選定的卡> python runner/train.py \
  --config runner/configs/vad_base.yaml
```

**通過標準：**
- 每 10 步印出一行 `[ep1 step10] loss=X.XX lr=X.XXe-04`，loss 值合理（不為 NaN/inf）
- Epoch 1 結束後出現 val metrics（`plan_L2_1s` 等）
- `work_dirs/vad_train_test/epoch_1.pth`、`epoch_2.pth` 存在
- TensorBoard events 檔案寫入 `work_dirs/vad_train_test/`

#### 3b — Multi-GPU DDP（torchrun）

使用與 3a 相同 yaml（work_dir 已隔離），選 2–4 張空閒卡：

```bash
CUDA_VISIBLE_DEVICES=<卡號,卡號,...> torchrun \
  --nproc_per_node=<卡數> \
  runner/train.py --config runner/configs/vad_base.yaml
```

**通過標準：**
- 啟動時出現 `Initialized DDP: rank 0 / world_size N`
- 只有 rank 0 輸出 log（不重複 N 次）
- `nvidia-smi` 確認所有選定的卡均有 GPU 使用率
- Epoch 結束後 checkpoint 只存一份（rank 0），不重複
- loss 值與 single GPU 量級相當（DDP 縮放正常）

#### 3c — Resume from checkpoint

承接 3a 的結果，驗證從 `epoch_1.pth` 接續訓練：

修改 yaml：
```yaml
train:
  epochs: 3          # 延伸到第 3 epoch
  resume: work_dirs/vad_train_test/epoch_1.pth
```

```bash
CUDA_VISIBLE_DEVICES=<選定的卡> python runner/train.py \
  --config runner/configs/vad_base.yaml
```

**通過標準：**
- 啟動時印出 `Resumed from ... (epoch 1)`
- 訓練從 epoch 2 開始（不重跑 epoch 1）
- `epoch_3.pth` 存在

#### 3d — Emergency checkpoint（SIGINT）

啟動訓練後，等約 30 秒再按 Ctrl-C：

```bash
CUDA_VISIBLE_DEVICES=<選定的卡> python runner/train.py \
  --config runner/configs/vad_base.yaml
# 訓練開始後按 Ctrl-C
```

**通過標準：**
- 出現 `Emergency checkpoint saved to .../emergency_ckpt.pth`
- `work_dirs/vad_train_test/emergency_ckpt.pth` 存在且可載入

#### 測試完畢後還原 yaml

```yaml
train:
  epochs: 12
  log_interval: 50
  resume: null
log:
  work_dir: work_dirs/vad_base
```

### Phase 4 — Evaluation（使用現有 checkpoint）

**執行前**：`nvidia-smi` 確認空閒單卡。

使用官方釋出的 `VAD_base.pth`（normalization 與預設 config 不同，須用 `_ckpt` 版本）：
```bash
CUDA_VISIBLE_DEVICES=<選定的卡> python runner/test.py \
  --config runner/configs/vad_base_ckpt.yaml \
  --ckpt   ckpts/VAD_base.pth \
  --out    work_dirs/vad_base/results_nusc.pkl
```

驗證：
- 每 200 筆印出進度
- nuScenes metrics（mAP、NDS）輸出至 stdout
- Planning metrics（`plan_L2_*`、`plan_obj_col_*`）輸出至 stdout
- `results_nusc.pkl` 已產生

### Phase 5 — 視覺化

**5a — BEV only：**
```bash
python runner/visualize.py \
  --results     work_dirs/vad_base/results_nusc.pkl \
  --save-dir    work_dirs/vad_base/vis_preview \
  --max-samples 50 \
  --video
```

**5b — BEV + 6 cameras：**
```bash
python runner/visualize.py \
  --results       work_dirs/vad_base/results_nusc.pkl \
  --save-dir      work_dirs/vad_base/vis_cam \
  --cameras \
  --nuscenes-root data/nuscenes \
  --max-samples   50 \
  --video
```

驗證：`bev_000000.png`～`bev_000049.png` 與 `vis.mp4` 已產生。BEV 圖可見地圖線、agent 框、軌跡、ego plan；camera 模式下為 1920×1440 複合圖（6 相機 + BEV）。

### Phase 6 — TensorBoard（可與其他 phase 並行）

```bash
tensorboard --logdir work_dirs/vad_base --host 0.0.0.0 --port 6006
```

驗證：`train/loss_*`、`val/L2_*`、`val/Col_*`、`val/bev_vis`、`test/*` 皆有資料。
