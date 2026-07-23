#!/bin/bash
#$ -N run_motif
#$ -cwd
#$ -o ../logs/run.out
#$ -e ../logs/run.err
#$ -l h_rt=24:00:00
#$ -l h_vmem=128G
#$ -pe smp 12

# ---------------------------------------------------------------------------
# Motif-scanning step (02_motif_scans.py) of the HIV-MPRA pipeline.
#
# Runnable from any working directory — the script cd's to its own location
# below, so the relative paths further down always resolve.
#
# Optional environment variables — override to suit your system:
#   CONDA_ENV   name (or full path) of the conda environment  [default: mpra-env]
#   CONDA_BASE  conda installation prefix                     [default: auto-detected]
#   FIMO_BIN    absolute path to the FIMO executable          [default: auto-detected]
#   MEME_MODULE environment module providing MEME Suite       [default: meme/5.5.5]
#
# Set CONDA_ENV="" to skip conda activation entirely (e.g. if you manage the
# environment with venv/pip, or have already activated it yourself).
# ---------------------------------------------------------------------------

set -euo pipefail

# Work from this script's own directory so the relative paths below hold no
# matter where the job was submitted from.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CONDA_ENV="${CONDA_ENV-mpra-env}"
MEME_MODULE="${MEME_MODULE-meme/5.5.5}"

# ------------------------------
# Init environment modules if available
# ------------------------------
if [ -f /etc/profile.d/modules.sh ]; then
  . /etc/profile.d/modules.sh
elif [ -f /usr/share/Modules/init/bash ]; then
  . /usr/share/Modules/init/bash
fi
has_module() { command -v module >/dev/null 2>&1; }

# ------------------------------
# Activate the conda environment (no machine-specific paths)
# ------------------------------
if [ -n "$CONDA_ENV" ]; then
  # Locate the conda installation: explicit CONDA_BASE, else derive from the
  # conda/mamba on PATH, else fall back to the currently active base prefix.
  if [ -z "${CONDA_BASE:-}" ]; then
    if command -v conda >/dev/null 2>&1; then
      CONDA_BASE="$(conda info --base 2>/dev/null || true)"
    elif [ -n "${CONDA_EXE:-}" ]; then
      CONDA_BASE="$(dirname "$(dirname "$CONDA_EXE")")"
    fi
  fi

  if [ -z "${CONDA_BASE:-}" ] || [ ! -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    echo "[error] Could not locate a conda installation." >&2
    echo "        Set CONDA_BASE to your conda prefix (the output of 'conda info --base')," >&2
    echo "        or set CONDA_ENV=\"\" to skip activation and manage the environment yourself." >&2
    exit 1
  fi

  export CONDA_SOLVER=classic
  set +u
  # shellcheck disable=SC1091
  . "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  set -u
  echo "[info] Activated conda environment: $CONDA_ENV ($CONDA_BASE)"
fi
export target_platform=${target_platform:-}

# ------------------------------
# Ensure FIMO is available and get its absolute path
# ------------------------------
if [ -z "${FIMO_BIN:-}" ] && has_module; then
  # Load a MEME Suite module if present (non-fatal)
  module load "$MEME_MODULE" || true
fi

FIMO_BIN="${FIMO_BIN:-$(command -v fimo || true)}"
if [ -z "$FIMO_BIN" ]; then
  # Try the conda env directly
  if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/fimo" ]; then
    FIMO_BIN="$CONDA_PREFIX/bin/fimo"
  fi
fi

if [ -z "$FIMO_BIN" ]; then
  {
    echo "[error] Could not locate the FIMO executable."
    echo "        Options:"
    echo "        - Load a MEME module (e.g.: module load meme/5.5.5)"
    echo "        - Or: conda install -n $CONDA_ENV -c bioconda meme=5.5.5"
    echo "        - Or: set FIMO_BIN to an absolute path."
  } >&2
  exit 1
fi

echo "[info] Using FIMO at: $FIMO_BIN"
"$FIMO_BIN" --version || true

# ------------------------------
# Paths (relative to Motifs/code/)
# ------------------------------
MEME_FILE="../results/tf_panel/jaspar_panel_filtered.meme"
TFS_FILE="../data/TFs.tsv"
TILES_DIR="../results/isolates/tiles"
OUTDIR="../results/isolates/motif_counts"
PRECEDENCE="../data/family_precedence.tsv"
COMPOSITES="../data/family_composites.tsv"

# ------------------------------
# Run pipeline (FIMO mode)
# ------------------------------
# --min_fimo_score is applied IN ADDITION to --p_thresh/--q_thresh: a hit is kept
# only if its FIMO log-likelihood-ratio score is >= this value. 10 is the value
# used for the analyses reported in the manuscript.
python 02_motif_scans.py \
  --use_fimo \
  --fimo_bin "$FIMO_BIN" \
  --meme "$MEME_FILE" \
  --tfs  "$TFS_FILE" \
  --tiles_dir "$TILES_DIR" \
  --outdir "$OUTDIR" \
  --precedence "$PRECEDENCE" \
  --composites "$COMPOSITES" \
  --p_thresh 1e-4 \
  --q_thresh 0.10 \
  --min_fimo_score 10 \
  --nms_factor 0.8 \
  --tf_dedupe_bp 8 --tf_iou 0.4 --tf_shift_bp 2 \
  --family_dedupe_bp 10 --family_iou 0.4 --family_shift_bp 2
