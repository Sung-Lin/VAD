#!/usr/bin/env bash
# VAD 環境安裝腳本
# 用法：bash setup/setup.sh [mmdetection3d安裝路徑]
# 範例：bash setup/setup.sh ~/mmdetection3d
set -euo pipefail

# ── 路徑設定 ───────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
MMDET3D_DIR="${1:-$(dirname "$REPO_ROOT")/mmdetection3d}"
PYTHON_VERSION="3.8.18"
VENV_NAME="vad"
PATCH_FILE="$SCRIPT_DIR/mmdet3d_vad.patch"

# ── 顏色輸出 ───────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BOLD='\033[1m'; NC='\033[0m'
info()    { echo -e "${GREEN}[INFO]${NC} $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }
section() { echo -e "\n${BOLD}── $* ─────────────────────────────────────────${NC}"; }

echo -e "${BOLD}VAD 環境安裝腳本${NC}"
echo "  VAD repo:       $REPO_ROOT"
echo "  mmdetection3d:  $MMDET3D_DIR"
echo "  Python:         $PYTHON_VERSION"
echo "  virtualenv:     $VENV_NAME"
echo ""

# ══════════════════════════════════════════════════════════════════════════════
section "Step 1/8：系統前置條件"
# ══════════════════════════════════════════════════════════════════════════════

[[ -d /usr/local/cuda-11.3 ]] \
  || error "找不到 /usr/local/cuda-11.3。請確認 CUDA 11.3 已安裝於此機器。"
gcc-9 --version &>/dev/null \
  || error "找不到 gcc-9。請執行：sudo apt install gcc-9 g++-9"

export CUDA_HOME=/usr/local/cuda-11.3
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CC=gcc-9
export CXX=g++-9

info "CUDA 11.3 ✓  |  gcc-9 $(gcc-9 -dumpversion) ✓"

# ══════════════════════════════════════════════════════════════════════════════
section "Step 2/8：安裝 pyenv"
# ══════════════════════════════════════════════════════════════════════════════

PYENV_ROOT="${PYENV_ROOT:-$HOME/.pyenv}"

if [[ ! -d "$PYENV_ROOT" ]]; then
  info "下載並安裝 pyenv..."
  curl -fsSL https://pyenv.run | bash

  # 寫入 shell 設定
  for RC in "$HOME/.bashrc" "$HOME/.zshrc"; do
    [[ -f "$RC" ]] || continue
    grep -q 'pyenv init' "$RC" && continue
    cat >> "$RC" << 'SHELLRC'

# pyenv (added by VAD setup.sh)
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"
SHELLRC
    info "已將 pyenv 初始化寫入 $RC"
  done
else
  info "pyenv 已存在於 $PYENV_ROOT"
fi

export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)" 2>/dev/null || true
info "pyenv $(pyenv --version) ✓"

# ══════════════════════════════════════════════════════════════════════════════
section "Step 3/8：安裝 Python $PYTHON_VERSION"
# ══════════════════════════════════════════════════════════════════════════════

if pyenv versions --bare | grep -qx "$PYTHON_VERSION"; then
  info "Python $PYTHON_VERSION 已安裝，跳過"
else
  info "編譯 Python $PYTHON_VERSION（約需 5–10 分鐘）..."
  pyenv install "$PYTHON_VERSION"
fi
info "Python $PYTHON_VERSION ✓"

# ══════════════════════════════════════════════════════════════════════════════
section "Step 4/8：建立 virtualenv '$VENV_NAME'"
# ══════════════════════════════════════════════════════════════════════════════

VENV_PY="$PYENV_ROOT/versions/$VENV_NAME/bin/python"
VENV_PIP="$PYENV_ROOT/versions/$VENV_NAME/bin/pip"

if pyenv virtualenvs --bare | grep -qx "$VENV_NAME"; then
  warn "virtualenv '$VENV_NAME' 已存在。若要重建，請先執行：pyenv virtualenv-delete $VENV_NAME"
else
  pyenv virtualenv "$PYTHON_VERSION" "$VENV_NAME"
  info "virtualenv '$VENV_NAME' 建立完成"
fi

"$VENV_PIP" install --quiet --upgrade pip wheel
info "$("$VENV_PY" --version) ✓"

# ══════════════════════════════════════════════════════════════════════════════
section "Step 5/8：安裝 PyTorch 1.11.0+cu113"
# ══════════════════════════════════════════════════════════════════════════════

"$VENV_PIP" install \
  torch==1.11.0+cu113 \
  torchvision==0.12.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113

info "PyTorch $("$VENV_PY" -c 'import torch; print(torch.__version__)') ✓"

# ══════════════════════════════════════════════════════════════════════════════
section "Step 6/8：安裝 mmcv-full 1.4.8"
# ══════════════════════════════════════════════════════════════════════════════

"$VENV_PIP" install mmcv-full==1.4.8 \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html

info "mmcv-full $("$VENV_PY" -c 'import mmcv; print(mmcv.__version__)') ✓"

# ══════════════════════════════════════════════════════════════════════════════
section "Step 7/8：安裝 mmdetection3d v0.17.1（含 VAD patches）"
# ══════════════════════════════════════════════════════════════════════════════

if [[ ! -d "$MMDET3D_DIR" ]]; then
  info "Clone mmdetection3d v0.17.1 → $MMDET3D_DIR"
  git clone --depth 1 --branch v0.17.1 \
    https://github.com/open-mmlab/mmdetection3d.git "$MMDET3D_DIR"
else
  info "mmdetection3d 目錄已存在：$MMDET3D_DIR"
fi

cd "$MMDET3D_DIR"

# 套用 patch（若尚未套用）
if git apply --check "$PATCH_FILE" 2>/dev/null; then
  info "套用 VAD 相容性 patch..."
  git apply "$PATCH_FILE"
  info "Patch 套用成功 ✓"
else
  warn "Patch 已套用或有衝突，跳過（若出現 import 錯誤請手動檢查）"
fi

"$VENV_PIP" install -e .
cd "$REPO_ROOT"

info "mmdetection3d $("$VENV_PY" -c 'import mmdet3d; print(mmdet3d.__version__)') ✓"

# ══════════════════════════════════════════════════════════════════════════════
section "Step 8/8：安裝其餘相依套件"
# ══════════════════════════════════════════════════════════════════════════════

"$VENV_PIP" install -r "$SCRIPT_DIR/requirements.txt"

# ══════════════════════════════════════════════════════════════════════════════
section "驗證安裝"
# ══════════════════════════════════════════════════════════════════════════════

"$VENV_PY" - << 'EOF'
import torch, mmdet3d, mmdet, nuscenes
print(f"  torch       {torch.__version__}")
print(f"  mmdet3d     {mmdet3d.__version__}")
print(f"  mmdet       {mmdet.__version__}")
print(f"  nuscenes    OK")
print(f"  CUDA 可用   {torch.cuda.is_available()}")
EOF

echo ""
echo -e "${GREEN}${BOLD}✓ 環境安裝完成！${NC}"
echo ""
echo "後續每次使用，在 VAD 目錄下執行："
echo "  source .envrc"
echo "  （direnv 用戶：cd VAD 後自動啟用）"
echo ""
echo "詳細說明請參閱：docs/setup_guide.md"

