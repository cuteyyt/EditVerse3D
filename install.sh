#!/usr/bin/env bash
set +u
set -eo pipefail
umask 022

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'HELP'
Usage: bash install.sh [environment-name]

Create the tested Python 3.10 / CUDA 11.8 environment (default: editverse3d).
An existing environment is never replaced. Requires Linux, Conda, Git and a
CUDA 11.8 toolkit. Set CUDA_HOME when the toolkit is not selected through PATH.
MAX_JOBS controls compilation parallelism (default: 4).
HELP
    exit 0
fi
if [[ "$#" -gt 1 ]]; then
    printf 'Usage: bash install.sh [environment-name]\n' >&2
    exit 2
fi
environment_name="${1:-editverse3d}"
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_root"

if [[ "$(uname -s)" != "Linux" ]]; then
    printf 'This installation workflow requires Linux.\n' >&2
    exit 1
fi
command -v git >/dev/null
conda_base="$(conda info --base)"
source "$conda_base/etc/profile.d/conda.sh"
conda info --json | "$conda_base/bin/python" -c '
import json
from pathlib import Path
import sys
info = json.load(sys.stdin)
name = sys.argv[1]
if name in {"base", "root"} or any((Path(root) / name).exists() for root in info["envs_dirs"]):
    raise SystemExit(f"environment {name!r} already exists; choose a new name")
' "$environment_name"

cuda_toolkit="${CUDA_HOME:-}"
if [[ -z "$cuda_toolkit" ]]; then
    cuda_toolkit="$(dirname -- "$(dirname -- "$(readlink -f -- "$(command -v nvcc)")")")"
fi
nvcc_version="$("$cuda_toolkit/bin/nvcc" --version)"
if [[ "$nvcc_version" != *"release 11.8,"* ]]; then
    printf 'Select a CUDA 11.8 toolkit through CUDA_HOME or PATH.\n' >&2
    exit 1
fi

third_party="$repo_root/third_party"
mkdir -p "$third_party"
export CUDA_HOME="$cuda_toolkit" PATH="$cuda_toolkit/bin:$PATH"
export PIP_CONSTRAINT="$repo_root/constraints-cu118.txt"
export MAX_JOBS="${MAX_JOBS:-4}" PYTHONUNBUFFERED=1
export ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers SPCONV_ALGO=native
printf '%s\n' "$nvcc_version"

conda create -n "$environment_name" python=3.10 -y
conda activate "$environment_name"
conda install -c conda-forge gcc_linux-64=9.5.0 gxx_linux-64=9.5.0 -y
conda deactivate
conda activate "$environment_name"
set -eo pipefail

python -m pip install setuptools wheel ninja Cython
python -m pip install torch torchvision xformers --index-url https://download.pytorch.org/whl/cu118
cuda_arch="$(python -c '
import torch
if not torch.cuda.is_available():
    raise SystemExit("run this installer with a visible CUDA device to build and check the extensions")
major, minor = torch.cuda.get_device_capability()
print(f"{major}.{minor}")
')"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$cuda_arch}"
python -m pip install -r requirements.txt -r demo/requirements.txt spconv-cu118

warp_version="$(sed -n 's/\r$//; s/^warp-lang==//p' "$PIP_CONSTRAINT")"
warp_release="${warp_version%%+*}"
python -m pip install "https://github.com/NVIDIA/warp/releases/download/v${warp_release}/warp_lang-${warp_version}-py3-none-manylinux2014_x86_64.whl"

kaolin_version="$(sed -n 's/\r$//; s/^kaolin==//p' "$PIP_CONSTRAINT")"
if [[ ! -d "$third_party/kaolin" ]]; then
    git clone --depth 1 --branch "v$kaolin_version" --recursive --shallow-submodules \
        https://github.com/NVIDIAGameWorks/kaolin.git "$third_party/kaolin"
fi
python -m pip install -r "$third_party/kaolin/tools/build_requirements.txt" \
    -r "$third_party/kaolin/tools/viz_requirements.txt" -r "$third_party/kaolin/tools/requirements.txt"
python -m pip install --no-build-isolation "$third_party/kaolin"

nvdiffrast_version="$(sed -n 's/\r$//; s/^nvdiffrast==//p' "$PIP_CONSTRAINT")"
if [[ ! -d "$third_party/nvdiffrast" ]]; then
    git clone --depth 1 --branch "v$nvdiffrast_version" \
        https://github.com/NVlabs/nvdiffrast.git "$third_party/nvdiffrast"
fi
python -m pip install --no-build-isolation "$third_party/nvdiffrast"
python -m pip install --no-build-isolation diff-gaussian-rasterization

if [[ ! -d "$third_party/diffoctreerast" ]]; then
    git clone --depth 1 --recurse-submodules \
        https://github.com/JeffreyXiang/diffoctreerast.git "$third_party/diffoctreerast"
fi
python -m pip install --no-build-isolation "$third_party/diffoctreerast"

conda env config vars set -n "$environment_name" ATTN_BACKEND=xformers \
    SPARSE_ATTN_BACKEND=xformers SPCONV_ALGO=native CUDA_HOME="$cuda_toolkit"
python -m pip check

printf '\nInstallation complete. Activate with: conda activate %s\n' "$environment_name"
