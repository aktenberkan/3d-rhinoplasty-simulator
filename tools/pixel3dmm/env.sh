# source this: Pixel3DMM lives outside the repo, in $PIXEL3DMM_ROOT (default ~/workspace/pixel3dmm-trial)
T=${PIXEL3DMM_ROOT:-$HOME/workspace/pixel3dmm-trial}
export PIXEL3DMM_CODE_BASE=$T/pixel3dmm
export PIXEL3DMM_PREPROCESSED_DATA=$T/work/preprocessed
export PIXEL3DMM_TRACKING_OUTPUT=$T/work/tracking
export CUDA_HOME=$T/tools/cuda
export PATH=$T/.venv/bin:$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"   # RTX 50xx; 8.6 for RTX 30xx, 8.9 for 40xx
export VIRTUAL_ENV=$T/.venv
export CPATH=$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export PIXEL3DMM_FLAME_PKL=$T/flame/FLAME2023Open/flame2023_Open.pkl
