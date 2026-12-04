#!/bin/bash
# Fetches CTRL (Li et al., ICCV 2023) at a pinned commit, applies our patch, builds its venv and its CIFAR-10.
#
# Everything lands in $HDDL_SCRATCH/ext/ctrl (ephemeral, this script rebuilds it):
#   src/   CTRL's code, reset to COMMIT then patched with ctrl.patch (adds the LeJEPA method)
#   venv/  python 3.10 with CTRL's pinned torch and kornia (kornia > 0.6.5 changed ColorJitter)
#   data/  CIFAR-10 as torchvision downloads it (CTRL's loader reads this layout)
# CTRL is GPL-3.0: it is fetched here, never copied into the repo.
#
#   bash experiments/training_corruption/exp_3_ctrl/setup.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../../../scripts/env.sh"
CTRL="$HDDL_SCRATCH/ext/ctrl"
COMMIT=e3d26f035a65a7aeddebfe27982e2dca9d7cf2c0  # master, 2024-01-24, the last commit

mkdir -p "$CTRL"
[ -d "$CTRL/src/.git" ] || git clone -q https://github.com/meet-cjli/CTRL.git "$CTRL/src"
git -C "$CTRL/src" checkout -q -f "$COMMIT"
git -C "$CTRL/src" clean -q -fdx  # drops the files a previous patch added
git -C "$CTRL/src" apply "$HERE/ctrl.patch"

if [ ! -x "$CTRL/venv/bin/python" ]; then
    export UV_PYTHON_INSTALL_DIR="$HDDL_SCRATCH/python"
    uv venv -q --python 3.10 "$CTRL/venv"
    # only what the training path imports (requirements.txt also lists tensorflow, keras, wandb...)
    uv pip install -q --python "$CTRL/venv/bin/python" --extra-index-url https://download.pytorch.org/whl/cu118 \
        torch==2.0.1+cu118 torchvision==0.15.2+cu118 kornia==0.6.5 "numpy<2" warmup_scheduler==0.3 \
        pytorch_wavelets==1.3.0 PyWavelets opencv-python-headless scipy pandas natsort tqdm tensorboard pillow
fi

"$CTRL/venv/bin/python" - "$CTRL/data" <<'EOF'
import sys, torchvision
for train in (True, False):
    torchvision.datasets.CIFAR10(sys.argv[1], train=train, download=True)
EOF
echo "CTRL ready in $CTRL"
