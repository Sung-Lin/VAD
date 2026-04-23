# VAD 環境安裝指南

本指南說明如何在同一台伺服器上建立獨立的 VAD 開發環境。  
每位使用者會有完全隔離的 Python virtualenv 與 mmdetection3d 副本。

---

## 前置需求

| 項目 | 規格 |
|---|---|
| 作業系統 | Linux（Ubuntu 20.04 建議） |
| CUDA | 11.3（路徑：`/usr/local/cuda-11.3`） |
| gcc | gcc-9（CUDA 11.3 只支援 gcc ≤ 10） |
| 磁碟空間 | ~10 GB（Python 編譯 + 套件 + mmdet3d build） |
| GPU | NVIDIA RTX 系列（Ampere 架構，8× RTX 3090 可用） |

確認前置需求：

```bash
ls /usr/local/cuda-11.3        # 應存在
gcc-9 --version                # 應印出版本號
nvidia-smi                     # 確認 GPU 狀態
```

若缺少 gcc-9：

```bash
sudo apt install gcc-9 g++-9
```

---

## Step 1：取得 VAD 程式碼

```bash
# 從 GitHub clone（含 runner/ 的 feature branch）
git clone -b feature/runner git@github.com:hustvl/VAD.git ~/VAD
cd ~/VAD
```

> **注意：** 若原始 repo 無 `feature/runner` branch，請向倉庫管理員索取存取權限或直接複製目錄。

---

## Step 2：執行安裝腳本

安裝腳本會自動完成以下所有步驟：

```bash
cd ~/VAD
bash setup/setup.sh
```

**預設行為：**
- mmdetection3d 會 clone 到 `~/mmdetection3d`（與 VAD 平行目錄）

**自訂安裝路徑（選用）：**

```bash
bash setup/setup.sh ~/my_workspace/mmdetection3d
```

### 安裝腳本執行內容

| 步驟 | 內容 | 預估時間 |
|---|---|---|
| 1 | 檢查 CUDA 11.3、gcc-9 | < 1 秒 |
| 2 | 安裝 pyenv（若尚未安裝） | ~1 分鐘 |
| 3 | 編譯 Python 3.8.18 | 5–10 分鐘 |
| 4 | 建立 virtualenv `vad` | < 10 秒 |
| 5 | 安裝 PyTorch 1.11.0+cu113 | ~3 分鐘 |
| 6 | 安裝 mmcv-full 1.4.8 | ~2 分鐘 |
| 7 | Clone + patch mmdetection3d、編譯 CUDA ops | 10–20 分鐘 |
| 8 | 安裝其餘相依套件 | ~2 分鐘 |

**總計：約 25–40 分鐘**（主要耗時在 Python 編譯與 CUDA ops 編譯）

### mmdetection3d 的 VAD Patches 說明

腳本會自動套用 `setup/mmdet3d_vad.patch`，內容為 PyTorch 1.11 相容性修正：

- `mmdet3d/__init__.py`：放寬 mmcv 版本上限至 1.4.9
- `mmdet3d/ops/*/src/*.cpp`：移除已廢棄的 `THC/THC.h` API，改用 `ATen/cuda/CUDAContext.h`
- `mmdet3d/ops/spconv/conv.py`：修正模組重複註冊衝突（加 `force=True`）

---

## Step 3：設定環境啟動

安裝完成後，後續每次使用前需啟用環境：

### 方式 A：手動 source（無 direnv）

```bash
cd ~/VAD
source .envrc              # 設定 CUDA 11.3 + gcc-9 路徑
pyenv activate vad         # 啟用 Python virtualenv
```

建議加入 `~/.bashrc`（只做一次）：

```bash
echo 'eval "$(pyenv init -)"' >> ~/.bashrc
echo 'eval "$(pyenv virtualenv-init -)"' >> ~/.bashrc
source ~/.bashrc
```

之後只需：

```bash
cd ~/VAD
source .envrc
pyenv activate vad
```

### 方式 B：使用 direnv（自動啟動）

```bash
# 安裝 direnv（若尚未安裝）
sudo apt install direnv

# 在 ~/.bashrc 加入
echo 'eval "$(direnv hook bash)"' >> ~/.bashrc
source ~/.bashrc

# 進入 VAD 目錄時自動啟動（.python-version 已存在）
cd ~/VAD
direnv allow
```

之後 `cd ~/VAD` 即自動啟用正確環境。

---

## Step 4：驗證安裝

```bash
python -c "
import torch, mmdet3d, mmdet, nuscenes
print(f'torch     {torch.__version__}')
print(f'mmdet3d   {mmdet3d.__version__}')
print(f'mmdet     {mmdet.__version__}')
print(f'CUDA 可用  {torch.cuda.is_available()}')
"
```

預期輸出：

```
torch     1.11.0+cu113
mmdet3d   0.17.1
mmdet     2.14.0
CUDA 可用  True
```

---

## 目錄結構（安裝後）

```
~/
├── .pysetup/
│   └── versions/
│       ├── 3.8.18/           ← Python 直譯器
│       └── vad/              ← 你的獨立 virtualenv
│
├── VAD/                      ← 你的 VAD clone
│   ├── setup/
│   │   ├── setup.sh
│   │   ├── requirements.txt
│   │   └── mmdet3d_vad.patch
│   ├── runner/               ← clean PyTorch rewrite
│   ├── projects/             ← 原始 VAD 模型程式碼
│   └── ...
│
└── mmdetection3d/            ← 你的 mmdetection3d clone（含 patch）
```

---

## 資料集設定

資料集不含在安裝腳本內，需自行掛載或建立 symlink：

```bash
# nuScenes 資料集（約 370 GB）
ln -s /path/to/shared/nuscenes ~/VAD/data/nuscenes

# CAN bus 資料
ln -s /path/to/shared/can_bus ~/VAD/data/can_bus

# 驗證
ls ~/VAD/data/nuscenes/v1.0-trainval/
```

---

## 訓練與測試

環境啟用後，請參閱各功能的詳細文件：

| 文件 | 內容 |
|---|---|
| `docs/train_eval.md` | 訓練與評估指令 |
| `docs/visualization.md` | BEV 視覺化 |
| `CLAUDE.md` | runner/ 使用說明與 YAML 設定格式 |

快速開始（使用 runner/）：

```bash
# 確認空閒 GPU
nvidia-smi

# 單卡訓練
CUDA_VISIBLE_DEVICES=0 python runner/train.py \
  --config runner/configs/vad_base.yaml

# 評估（僅限單卡）
CUDA_VISIBLE_DEVICES=0 python runner/test.py \
  --config runner/configs/vad_base_ckpt.yaml \
  --ckpt   ckpts/VAD_base.pth
```

---

## 常見問題

### `mmcv 版本不符` 錯誤

```
AssertionError: mmcv==1.4.8 is used but incompatible. Please install mmcv>=1.3.8, <=1.4.0
```

**原因：** patch 未套用成功。  
**解法：**

```bash
cd ~/mmdetection3d
git apply ~/VAD/setup/mmdet3d_vad.patch
pip install -e .
```

---

### CUDA ops 編譯失敗（`THCState` 相關錯誤）

```
error: 'THCState' was not declared in this scope
```

**原因：** patch 未套用成功，或套用後沒有重新編譯。  
**解法：** 同上，確認 patch 已套用後 `pip install -e .`。

---

### `pyenv: command not found`

```bash
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"
```

若 pyenv 根本不存在，請重新執行 `bash setup/setup.sh`。

---

### `ANTIALIAS` 錯誤（Pillow ≥ 10）

```
AttributeError: module 'PIL.Image' has no attribute 'ANTIALIAS'
```

runner/ 的腳本已內建相容 shim，若在其他腳本中遇到，加入：

```python
import PIL.Image
if not hasattr(PIL.Image, 'ANTIALIAS'):
    PIL.Image.ANTIALIAS = PIL.Image.LANCZOS
```

---

### virtualenv 重建

```bash
pyenv virtualenv-delete vad
bash setup/setup.sh          # 重新執行
```

---

## 套件版本說明

以下套件有版本限制，**請勿任意升級**：

| 套件 | 固定版本 | 原因 |
|---|---|---|
| `numpy` | 1.19.5 | numba 0.48 相容性 |
| `Shapely` | 1.8.5 | 2.x 有破壞性 API 變更 |
| `pandas` | 1.3.5 | Python 3.8 最後相容版本 |
| `numba` | 0.48.0 | 與 numpy 1.19.5 配對 |
| `torch` | 1.11.0+cu113 | mmcv-full 1.4.8 的 wheel 對應版本 |
