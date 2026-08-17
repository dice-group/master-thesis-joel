#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_NAME="${BRIDGE_TRAIN_ENV_NAME:-bridge-train}"
CONDA_BASE="${CONDA_BASE:-/opt/software/pc2/EB-SW/software/Miniforge3/25.3.0-3}"

if [[ "${BRIDGE_TRAIN_LOAD_MODULES:-1}" == "1" ]]; then
  if ! type module >/dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
    # shellcheck disable=SC1091
    source /etc/profile.d/modules.sh
  fi
  if type module >/dev/null 2>&1; then
    module purge
    module load toolchain/foss/2024a
    module load system/CUDA/12.6.0
    module load lib/NCCL/2.22.3-GCCcore-13.3.0-CUDA-12.6.0
  fi
fi

if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
  export CUDA_HOME
fi
export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-${CXX}}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-${BRIDGE_TRAIN_TORCH_CUDA_ARCH_LIST:-9.0}}"

if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
else
  echo "conda.sh not found at ${CONDA_BASE}/etc/profile.d/conda.sh" >&2
  exit 1
fi

if [[ "${BRIDGE_TRAIN_RECREATE:-0}" == "1" ]] && conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  ENV_PREFIX="$(conda env list | awk -v name="${ENV_NAME}" '$1 == name {print $NF; exit}')"
  if [[ -z "${ENV_PREFIX}" || ! -d "${ENV_PREFIX}" ]]; then
    echo "could not resolve exact environment prefix for ${ENV_NAME}" >&2
    exit 1
  fi
  conda env remove --prefix "${ENV_PREFIX}" -y
fi

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda env update -n "${ENV_NAME}" -f "${REPO_ROOT}/envs/bridge-train.yml" --prune
else
  # Respect the caller-selected isolated environment name. In particular,
  # cluster-specific campaigns must not accidentally create or overwrite the
  # shared default ``bridge-train`` environment.
  conda env create -n "${ENV_NAME}" -f "${REPO_ROOT}/envs/bridge-train.yml"
fi

set +u
conda activate "${ENV_NAME}"
set -u

python -m pip install --upgrade pip "setuptools<80" wheel
python -m uv pip install --python "$(command -v python)" --no-cache \
  --torch-backend "${BRIDGE_TRAIN_TORCH_BACKEND:-cu126}" \
  "torch==${BRIDGE_TRAIN_TORCH_VERSION:-2.6.0}"

PY_SITE="$(python - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"
HOOK_DIR="${CONDA_PREFIX}/etc/conda/activate.d"
DEHOOK_DIR="${CONDA_PREFIX}/etc/conda/deactivate.d"
mkdir -p "${HOOK_DIR}" "${DEHOOK_DIR}"
cat >"${HOOK_DIR}/bridge-train-cuda-libs.sh" <<'SH'
if [[ -z "${CONDA_PREFIX:-}" ]]; then
  return 0 2>/dev/null || exit 0
fi

_bridge_train_site="$(python - <<'PY'
import site
print(site.getsitepackages()[0])
PY
)"
_bridge_train_include_dirs=()
_bridge_train_lib_dirs=()
for _bridge_train_include_dir in "${_bridge_train_site}"/nvidia/*/include; do
  [[ -d "${_bridge_train_include_dir}" ]] && _bridge_train_include_dirs+=("${_bridge_train_include_dir}")
done
for _bridge_train_lib_dir in "${_bridge_train_site}"/nvidia/*/lib; do
  [[ -d "${_bridge_train_lib_dir}" ]] && _bridge_train_lib_dirs+=("${_bridge_train_lib_dir}")
done

export _BRIDGE_TRAIN_OLD_CPATH="${CPATH:-}"
export _BRIDGE_TRAIN_OLD_LIBRARY_PATH="${LIBRARY_PATH:-}"
export _BRIDGE_TRAIN_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
if [[ "${#_bridge_train_include_dirs[@]}" -gt 0 ]]; then
  IFS=:
  export CPATH="${_bridge_train_include_dirs[*]}${CPATH:+:${CPATH}}"
  unset IFS
fi
if [[ "${#_bridge_train_lib_dirs[@]}" -gt 0 ]]; then
  IFS=:
  export LIBRARY_PATH="${_bridge_train_lib_dirs[*]}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
  export LD_LIBRARY_PATH="${_bridge_train_lib_dirs[*]}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  unset IFS
fi
unset _bridge_train_site _bridge_train_include_dirs _bridge_train_lib_dirs
unset _bridge_train_include_dir _bridge_train_lib_dir
SH
cat >"${DEHOOK_DIR}/bridge-train-cuda-libs.sh" <<'SH'
if [[ -n "${_BRIDGE_TRAIN_OLD_CPATH+x}" ]]; then
  export CPATH="${_BRIDGE_TRAIN_OLD_CPATH}"
  unset _BRIDGE_TRAIN_OLD_CPATH
fi
if [[ -n "${_BRIDGE_TRAIN_OLD_LIBRARY_PATH+x}" ]]; then
  export LIBRARY_PATH="${_BRIDGE_TRAIN_OLD_LIBRARY_PATH}"
  unset _BRIDGE_TRAIN_OLD_LIBRARY_PATH
fi
if [[ -n "${_BRIDGE_TRAIN_OLD_LD_LIBRARY_PATH+x}" ]]; then
  export LD_LIBRARY_PATH="${_BRIDGE_TRAIN_OLD_LD_LIBRARY_PATH}"
  unset _BRIDGE_TRAIN_OLD_LD_LIBRARY_PATH
fi
SH
NVIDIA_INCLUDE_DIRS=()
NVIDIA_LIB_DIRS=()
for include_dir in "${PY_SITE}"/nvidia/*/include; do
  [[ -d "${include_dir}" ]] && NVIDIA_INCLUDE_DIRS+=("${include_dir}")
done
for lib_dir in "${PY_SITE}"/nvidia/*/lib; do
  [[ -d "${lib_dir}" ]] && NVIDIA_LIB_DIRS+=("${lib_dir}")
done
if [[ "${#NVIDIA_INCLUDE_DIRS[@]}" -gt 0 ]]; then
  IFS=:
  export CPATH="${NVIDIA_INCLUDE_DIRS[*]}${CPATH:+:${CPATH}}"
  unset IFS
fi
if [[ "${#NVIDIA_LIB_DIRS[@]}" -gt 0 ]]; then
  IFS=:
  export LIBRARY_PATH="${NVIDIA_LIB_DIRS[*]}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
  export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS[*]}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  unset IFS
fi
python -m pip install --no-build-isolation --no-cache-dir \
  "torch==${BRIDGE_TRAIN_TORCH_VERSION:-2.6.0}" \
  "transformer-engine[pytorch]>=2.14,<2.15"

# Architecture-B Stage-1 does not use Mamba layers. Keep the optional Mamba
# extensions opt-in because their current upstream wheels/build products are
# not compatible with Noctua2's glibc 2.28 baseline.
if [[ "${BRIDGE_TRAIN_INSTALL_MAMBA_EXTENSIONS:-1}" == "1" ]]; then
  python -m pip install --no-build-isolation --no-cache-dir \
    "causal-conv1d>=1.5,<1.6" \
    "mamba-ssm>=2.3,<2.4"
fi

NVRX_SOURCE="${BRIDGE_TRAIN_NVRX_SOURCE:-git+https://github.com/NVIDIA/nvidia-resiliency-ext.git@v0.4.1}"
python -m pip install --no-cache-dir "${NVRX_SOURCE}"
# Installed with --no-deps because the current Noctua2 Torch/TE ABI is pinned;
# these are the non-optional ModelOpt runtime imports Bridge exercises for B.
python -m pip install --no-cache-dir "ninja==1.11.1.3" "pulp==2.9.0" "scipy==1.14.1"
python -m pip install --no-cache-dir --no-deps "nvidia-modelopt==0.44.0"

# Keep the local Bridge checkout and its pinned Megatron Core source in the
# isolated runtime. Install them without resolving unrelated upstream extras,
# against the already-proven native extensions above.
python -m pip install --no-deps --no-build-isolation -e "${REPO_ROOT}/external/Megatron-Bridge/3rdparty/Megatron-LM"
python -m pip install --no-deps --no-build-isolation -e "${REPO_ROOT}/external/Megatron-Bridge"

if [[ "${BRIDGE_TRAIN_INSTALL_APEX:-${INSTALL_APEX:-0}}" == "1" ]]; then
  # Torch 2.6's custom-op schema registrar accepts typing.List/Tuple but not
  # the PEP-585 built-in spellings used by current Apex. Build the pinned
  # source with the narrow annotation-only compatibility patch; native kernels
  # and their model semantics are unchanged.
  APEX_REPOSITORY="${BRIDGE_TRAIN_APEX_REPOSITORY:-${BRIDGE_TRAIN_APEX_SOURCE:-https://github.com/NVIDIA/apex.git}}"
  APEX_REPOSITORY="${APEX_REPOSITORY#git+}"
  APEX_COMMIT="${BRIDGE_TRAIN_APEX_COMMIT:-9e3568a6f90fbc1996a06f8f9e99310bdaf2253a}"
  APEX_PATCH="${BRIDGE_TRAIN_APEX_PATCH:-${REPO_ROOT}/scripts/env/patches/apex_torch_2_6_annotation_compat.patch}"
  APEX_BUILD_ROOT="${BRIDGE_TRAIN_APEX_BUILD_ROOT:-/tmp}"
  if [[ ! -f "${APEX_PATCH}" ]]; then
    echo "Apex compatibility patch not found: ${APEX_PATCH}" >&2
    exit 1
  fi
  if [[ ! -d "${APEX_BUILD_ROOT}" ]]; then
    echo "Apex build root does not exist: ${APEX_BUILD_ROOT}" >&2
    exit 1
  fi
  APEX_BUILD_DIR="$(mktemp -d "${APEX_BUILD_ROOT%/}/bridge-train-apex.XXXXXX")"
  git clone --quiet --no-checkout "${APEX_REPOSITORY}" "${APEX_BUILD_DIR}/source"
  git -C "${APEX_BUILD_DIR}/source" checkout --quiet --detach "${APEX_COMMIT}"
  git -C "${APEX_BUILD_DIR}/source" apply --check "${APEX_PATCH}"
  git -C "${APEX_BUILD_DIR}/source" apply "${APEX_PATCH}"
  APEX_CPP_EXT=1 APEX_CUDA_EXT=1 python -m pip install --no-build-isolation --no-cache-dir --no-deps \
    "${APEX_BUILD_DIR}/source"
  rm -rf "${APEX_BUILD_DIR}"
fi

PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}" python - <<'PY'
import importlib
import importlib.metadata
import os

from multilingual_megatron.experiments.thesis.nvrx_compat import (
    prepare_nvrx_synchronous_checkpoint_compatibility,
)

prepare_nvrx_synchronous_checkpoint_compatibility()

# CUDA-driver-dependent extensions must be proved in the Slurm A100 health
# allocation. Login nodes have no active driver, so do only CPU-safe package
# and ABI checks here.
import torch

missing = []
if not torch.__version__.startswith("2.6.0"):
    missing.append(f"torch version is {torch.__version__}, expected 2.6.0")
if str(torch.version.cuda) != "12.6":
    missing.append(f"torch CUDA runtime is {torch.version.cuda}, expected 12.6")

for name in ("pybind11", "hydra", "tensorboard", "sentencepiece"):
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append(f"{name}: {exc}")

required_distributions = [
    "transformer-engine",
    "nvidia-modelopt",
    "nvidia-resiliency-ext",
    "megatron-core",
    "megatron-bridge",
]
if os.environ.get("BRIDGE_TRAIN_INSTALL_MAMBA_EXTENSIONS", "1") == "1":
    required_distributions.extend(["causal-conv1d", "mamba-ssm"])
if os.environ.get("BRIDGE_TRAIN_INSTALL_APEX", os.environ.get("INSTALL_APEX", "0")) == "1":
    required_distributions.append("apex")
    try:
        importlib.import_module("apex")
    except Exception as exc:
        missing.append(f"apex import: {exc}")
for distribution in required_distributions:
    try:
        importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        missing.append(f"missing distribution: {distribution}")

if missing:
    raise SystemExit("Bridge train CPU-side verification failed:\n" + "\n".join(missing))

print("bridge-train CPU-side environment verified; A100 health allocation still required")
PY
