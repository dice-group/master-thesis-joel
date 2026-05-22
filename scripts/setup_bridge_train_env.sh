#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="${CONDA_BIN:-/local/joeldag/miniconda3/bin/conda}"
ENV_NAME="${BRIDGE_TRAIN_ENV:-bridge-train}"
BRIDGE_ROOT="${BRIDGE_ROOT:-${REPO_ROOT}/external/Megatron-Bridge}"
TMP_ROOT="${TMP_ROOT:-/local/joeldag/tmp}"

mkdir -p "${TMP_ROOT}"
export TMPDIR="${TMP_ROOT}"
export TMP="${TMP_ROOT}"
export TEMP="${TMP_ROOT}"
export PIP_NO_CACHE_DIR=1
export UV_CACHE_DIR="${TMP_ROOT}/uv-cache"

if "${CONDA_BIN}" env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  "${CONDA_BIN}" env update -n "${ENV_NAME}" -f "${REPO_ROOT}/envs/bridge-train.yml" --prune
else
  "${CONDA_BIN}" env create -f "${REPO_ROOT}/envs/bridge-train.yml"
fi

"${CONDA_BIN}" run -n "${ENV_NAME}" python -m pip install --upgrade pip wheel uv 'setuptools<80'

ENV_PREFIX="$("${CONDA_BIN}" env list | awk -v name="${ENV_NAME}" '$1 == name {print $NF}')"
if [[ -z "${ENV_PREFIX}" || ! -x "${ENV_PREFIX}/bin/python" ]]; then
  echo "Could not resolve conda env prefix for ${ENV_NAME}" >&2
  exit 1
fi
ENV_PY="${ENV_PREFIX}/bin/python"
ENV_UV="${ENV_PREFIX}/bin/uv"

rm -rf "${BRIDGE_ROOT}/.venv"

export CUDA_HOME="${ENV_PREFIX}"
export CC="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-gcc"
export CXX="${ENV_PREFIX}/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="${CXX}"
export CMAKE_CUDA_HOST_COMPILER="${CXX}"
export NVTE_FRAMEWORK="pytorch"
export MAX_JOBS="${MAX_JOBS:-8}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export CPATH="${ENV_PREFIX}/targets/x86_64-linux/include:${ENV_PREFIX}/lib/python3.12/site-packages/nvidia/cuda_runtime/include:${ENV_PREFIX}/lib/python3.12/site-packages/nvidia/cudnn/include:${ENV_PREFIX}/lib/python3.12/site-packages/nvidia/nvtx/include:${CPATH:-}"
export LIBRARY_PATH="${ENV_PREFIX}/targets/x86_64-linux/lib:${ENV_PREFIX}/lib/python3.12/site-packages/nvidia/cudnn/lib:${ENV_PREFIX}/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:${ENV_PREFIX}/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${ENV_PREFIX}/targets/x86_64-linux/lib:${ENV_PREFIX}/lib/python3.12/site-packages/nvidia/cudnn/lib:${ENV_PREFIX}/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:${ENV_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

(
  cd "${REPO_ROOT}"
  "${ENV_UV}" pip uninstall --python "${ENV_PY}" \
    nvidia-modelopt torchvision || true
  "${ENV_UV}" pip install --python "${ENV_PY}" --no-cache --torch-backend cu126 \
    --extra-index-url https://pypi.nvidia.com \
    'torch==2.6.0' \
    'transformer-engine==2.6.0.post1' \
    'transformer-engine-cu12==2.6.0.post1' \
    'transformer-engine-torch==2.6.0.post1' \
    'nvidia-resiliency-ext' \
    'megatron-energon' \
    'comet-ml>=3.50.0' \
    'wandb>=0.25.0' \
    'mlflow>=3.9.0'
  "${ENV_PY}" -m pip install --no-cache-dir --no-deps 'nvidia-modelopt==0.44.0'
)

"${ENV_UV}" pip install --python "${ENV_PY}" --no-cache --no-build-isolation --no-deps \
  --editable "${BRIDGE_ROOT}/3rdparty/Megatron-LM" \
  --editable "${BRIDGE_ROOT}"

if [[ -x "${ENV_PREFIX}/bin/nvcc" ]]; then
  if "${ENV_PY}" - <<'PY'
import apex
import amp_C
import fused_layer_norm_cuda
PY
  then
    echo "Apex CUDA extensions already installed."
  else
  (
    cd "${REPO_ROOT}"
    "${ENV_PY}" -m pip install --no-cache-dir --no-build-isolation -v \
      --config-settings '--build-option=--cpp_ext' \
      --config-settings '--build-option=--cuda_ext' \
      'git+https://github.com/NVIDIA/apex.git'
  )
  fi
else
  echo "WARNING: nvcc not found in ${ENV_NAME}; skipped Apex CUDA-extension build." >&2
fi

"${CONDA_BIN}" run -n "${ENV_NAME}" python - <<'PY'
import importlib
for name in (
    "torch",
    "megatron.core",
    "megatron.bridge",
    "transformer_engine",
    "transformer_engine.pytorch",
    "transformer_engine_torch",
    "modelopt.torch.distill",
):
    importlib.import_module(name)
    print(f"{name}: ok")
try:
    importlib.import_module("apex")
except Exception as exc:
    print(f"apex: missing or failed ({exc!r})")
else:
    print("apex: ok")
PY
