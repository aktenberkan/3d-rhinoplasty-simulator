#!/bin/bash
# Sets up Pixel3DMM for RHINO_PIPELINE=flame outside the repo (nothing here is committed: code, weights, venv).
# Reproduces the developer machine: upstream commit fcd1fa9, Python 3.9 venv, torch 2.7.1+cu128, CUDA 12.8 nvcc.
# Steps that need a browser or a licence click are printed, not automated.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
T=${PIXEL3DMM_ROOT:-$HOME/workspace/pixel3dmm-trial}
mkdir -p "$T" && cd "$T"
cp "$HERE/env.sh" env.sh

echo "== code (upstream + local patch)"
[ -d pixel3dmm ] || git clone --recursive https://github.com/SimonGiebenhain/pixel3dmm.git
git -C pixel3dmm checkout -q fcd1fa973c7715b02a8948dfc679dff53cf85924
git -C pixel3dmm apply --check "$HERE/pixel3dmm-local.patch" 2>/dev/null && git -C pixel3dmm apply "$HERE/pixel3dmm-local.patch" || echo "patch already applied (or conflicts: check git -C pixel3dmm diff)"

echo "== CUDA 12.8 nvcc into $T/tools/cuda (no system install)"
if [ ! -x tools/cuda/bin/nvcc ]; then
  mkdir -p tools && cd tools
  [ -x micromamba ] || curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj --strip-components=1 bin/micromamba
  ./micromamba create -y -q -r "$T/tools/mamba" -p "$T/tools/cuda" -c nvidia/label/cuda-12.8.1 -c conda-forge \
    cuda-nvcc cuda-cudart-dev cuda-cccl libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-nvrtc-dev
  cd "$T"
fi
source env.sh

echo "== venv + torch"
[ -d .venv ] || uv venv -q -p 3.9 .venv
uv pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

echo "== python deps and CUDA extensions"
P=pixel3dmm/src/pixel3dmm/preprocessing
uv pip install -q pip setuptools wheel cython numpy==1.23; uv pip install -q --no-build-isolation chumpy
uv pip install -q -r pixel3dmm/requirements.txt gdown
cp $P/replacement_code/farl.py $P/facer/facer/face_parsing/farl.py
cp $P/replacement_code/facer_transform.py $P/facer/facer/transform.py
cp $P/replacement_code/mica_demo.py $P/MICA/demo.py
cp $P/replacement_code/mica.py $P/MICA/micalib/models/mica.py
uv pip install -q -e $P/facer -e pixel3dmm
(cd $P/PIPNet/FaceBoxesV2/utils && python build.py build_ext --inplace >/dev/null)
MAX_JOBS=6 FORCE_CUDA=1 uv pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@stable" "git+https://github.com/NVlabs/nvdiffrast.git"

echo "== weights (Google Drive ids from the upstream install script)"
dl() { [ -s "$2" ] && return; mkdir -p "$(dirname "$2")"; uvx -q gdown "$1" -O "$2"; }
dl 1nVkaSbxy3NeqblwMTGvLg4nF49cI_99C $P/PIPNet/snapshots/WFLW/pip_32_16_60_r18_l2_l1_10_1_nb10/epoch59.pth
dl 1bYsI_spptzyuFmfLYqYkcJA6GZWZViNt $P/MICA/data/pretrained/mica.tar
dl 16PWKI_RjjbE4_kqpElG-YFqe8FpXjads weights/insightface/antelopev2.zip
dl 1navJMy0DTr1_DHjLWu1i48owCPvXWfYc weights/insightface/buffalo_l.zip
for z in antelopev2 buffalo_l; do [ -d weights/insightface/models/$z ] || unzip -oq weights/insightface/$z.zip -d weights/insightface/models/$z; done
mkdir -p ~/.insightface; [ -e ~/.insightface/models ] || ln -s "$T/weights/insightface/models" ~/.insightface/models

python -c "import torch,pytorch3d,nvdiffrast.torch,facer,pixel3dmm;print('OK',torch.__version__,pytorch3d.__version__)"
missing=0
for f in pixel3dmm/pretrained_weights/uv.ckpt pixel3dmm/pretrained_weights/normals.ckpt flame/FLAME2023Open/flame2023_Open.pkl; do
  [ -s "$f" ] || { echo "MISSING (manual): $T/$f"; missing=1; }
done
[ $missing = 0 ] || echo "See tools/pixel3dmm/README.md for the manual downloads."
