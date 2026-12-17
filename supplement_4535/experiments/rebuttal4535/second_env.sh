set -eu
umask 077
cd /path/to/second4535
test "$(pwd -P)" = "/path/to/second4535"
test "$(stat -c %d .)" != "$(stat -c %d /)"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" PIP_CACHE_DIR="$PWD/cache/pip" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ HF_HOME="$PWD/cache/hf" TORCH_HOME="$PWD/cache/torch" CUDA_CACHE_PATH="$PWD/cache/cuda" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PATH="$PWD/env/bin:$PATH";
