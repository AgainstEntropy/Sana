#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# SANA environment installer — uv variant aligned with sglang main's torch pin.
#
# This is a uv-based parallel to environment_setup.sh. Use it when you want
# the env to match sglang's torch==2.11.0+cu130 (e.g. so a Sana checkout and
# an sglang checkout can share build/runtime assumptions), or when you don't
# want a conda install on the host.
#
# Differences from environment_setup.sh:
#   - uv + a project-local .venv instead of conda
#   - torch 2.11.0+cu130 / torchvision 0.26.0 / torchaudio 2.11.0
#     (the conda script pins 2.9.1+cu128)
#   - triton 3.6.0 (ships with torch 2.11)
#   - xformers is NOT installed. SANA-WM gates xformers behind
#     ENABLE_XFORMERS=1 (default 0) and its inference script also sets
#     DISABLE_XFORMERS=1; the upstream 0.0.33.post2 pin is for torch 2.9 and
#     has no matching wheel for 2.11. If you need xformers for other Sana
#     workflows, install a compatible version after this script.
#   - Pi3 (camera-intrinsics estimator) and flash-attn are NOT installed.
#     See the trailing notes below for when you need them and how to add.
#
# Usage:
#   bash ./environment_setup_uv.sh              # creates ./.venv
#   bash ./environment_setup_uv.sh path/to/env  # creates path/to/env
#
# Idempotent: re-running upgrades versions in place.
# -----------------------------------------------------------------------------
set -euo pipefail

VENV_PATH=${1:-.venv}

# Always operate relative to the script's directory so the editable install
# picks up this checkout, not whatever happens to be the caller's CWD.
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "[sana-uv] 'uv' is not on PATH. Install it with:" >&2
  echo "    curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

# 1) Python 3.11 venv (uv auto-downloads cpython 3.11 if missing).
#    Triton 3.x's @triton.jit regex-parses source and needs 3.11+.
if [ ! -e "$VENV_PATH/pyvenv.cfg" ]; then
  uv venv --python 3.11 "$VENV_PATH"
fi
# shellcheck disable=SC1091
source "$VENV_PATH/bin/activate"

# 2) Realign pyproject.toml so `uv pip install -e .` resolves to the torch
#    2.11 stack instead of downgrading us back to 2.9.1. Idempotent: it
#    no-ops when the file is already aligned.
python - <<'PY'
import pathlib, re

pp = pathlib.Path("pyproject.toml")
text = pp.read_text()

# (pattern, replacement). xformers is dropped entirely (line + trailing
# newline collapsed). The cu128 index URL is swapped for cu130. The
# diffusers pin is bumped to 0.38+ because SANA-WM's refiner uses
# LTX2Attention.to_gate_logits, which only landed in diffusers 0.38; the
# transformers pin is relaxed because diffusers 0.38 forces
# huggingface-hub>=1.x, which transformers 4.57.x refuses to allow.
subs = [
    (r'"torch==2\.9\.1"',         '"torch==2.11.0"'),
    (r'"torchaudio==2\.9\.1"',    '"torchaudio==2.11.0"'),
    (r'"torchvision==0\.24\.1"',  '"torchvision==0.26.0"'),
    (r'"triton==3\.5\.1"',        '"triton==3.6.0"'),
    (r'^\s*"xformers==0\.0\.33\.post2",\s*\n', ''),
    (r'"diffusers>=0\.37\.0"',    '"diffusers>=0.38.0"'),
    (r'"transformers==4\.57\.3"', '"transformers>=5.9.0"'),
    (r'whl/cu128',                'whl/cu130'),
]
new = text
for pat, repl in subs:
    new = re.sub(pat, repl, new, flags=re.MULTILINE)
if new != text:
    pp.write_text(new)
    print("[sana-uv] patched pyproject.toml -> torch 2.11.0+cu130, dropped xformers pin")
else:
    print("[sana-uv] pyproject.toml already aligned")
PY

# 3) Toolchain prereqs. mmcv 1.7.2's setup.py imports pkg_resources, which
#    setuptools 80+ no longer ships as an importable module — keep <80.
uv pip install -U pip wheel "setuptools<80"

# 4) Torch stack from the cu130 wheel index. Torch bundles its own CUDA
#    runtime, so no system nvcc is required for normal inference.
uv pip install \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0

# 5) mmcv 1.7.2 must build without isolation so it links against the env's
#    torch + the pinned <80 setuptools. --no-cache forces a rebuild against
#    the current torch ABI if a cached wheel exists from a prior torch ver.
uv pip install --no-build-isolation --no-cache mmcv==1.7.2

# 6) Sana editable + remaining deps from the patched pyproject.toml.
#    --prerelease allow is required because diffusers 0.38 depends on
#    safetensors>=0.8.0rc0 (a pre-release).
uv pip install --prerelease allow -e .

# 7) A transitive dep may have bumped setuptools past 80 again. Re-pin to
#    keep mmcv re-buildable if you ever clear the wheel cache.
uv pip install "setuptools<80"

cat <<EOF

[sana-uv] Done. Activate with:
    source ${VENV_PATH}/bin/activate

[sana-uv] Optional add-ons (NOT installed by default):

  Pi3X — camera-intrinsics estimator. Only needed when running
  inference_sana_wm.py without --intrinsics (we estimate (fx, fy, cx, cy)
  from the input image). The bundled demos under asset/sana_wm/ ship
  *_intrinsics.npy files, so you can run the demos without Pi3.

      uv pip install --no-deps 'git+https://github.com/yyfz/Pi3.git'

  flash-attn — only consumed by diffusion/model/wan/attention.py (the Wan
  pipelines). SANA-WM's Stage-1 DiT uses Triton-based hybrid linear
  attention and Stage-2 goes through diffusers' LTX-2 modules, so the
  flash-attn import in wan/attention.py is guarded by try/except and never
  reached. If you do need it for Wan inference: as of writing, no prebuilt
  wheels exist for torch 2.11+cu130 + cpython 3.11, so you'd need a system
  CUDA 13.x toolkit (nvcc on PATH) and:

      MAX_JOBS=\${MAX_JOBS:-8} NVCC_THREADS=\${NVCC_THREADS:-2} \\
          uv pip install --no-build-isolation 'flash-attn>=2.7.0'

  xformers — gated behind ENABLE_XFORMERS=1 in SANA's nets. Skip unless a
  specific Sana pipeline asks for it. There is no torch-2.11 wheel for
  0.0.33.post2; use a newer xformers version compatible with torch 2.11.
EOF
