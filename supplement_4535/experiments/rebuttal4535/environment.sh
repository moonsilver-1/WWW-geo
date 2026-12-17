# Source this from /path/to/run4535 before starting the GPU workers.
set -eu
cd /path/to/run4535
test "$(pwd -P)" = /path/to/run4535
test "$(stat -c %d .)" != "$(stat -c %d /)"
umask 077
export HOME="$PWD/home" XDG_CACHE_HOME="$PWD/cache" XDG_CONFIG_HOME="$PWD/home/config" XDG_DATA_HOME="$PWD/home/data"
export TMPDIR="$PWD/tmp" TEMP="$PWD/tmp" TMP="$PWD/tmp" PIP_CACHE_DIR="$PWD/cache/pip"
export HF_HOME="$PWD/cache/hf" HF_HUB_CACHE="$PWD/cache/hf/hub" TORCH_HOME="$PWD/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton" CUDA_CACHE_PATH="$PWD/cache/cuda" MPLCONFIGDIR="$PWD/cache/mpl"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PIP_CONFIG_FILE=/dev/null
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$PWD/env/bin:$PATH"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$HF_HOME" "$MPLCONFIGDIR" results logs locks
