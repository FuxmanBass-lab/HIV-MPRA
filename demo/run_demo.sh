#!/usr/bin/env bash
# =============================================================================
# HIV-MPRA demo
#
# Runs three short analyses on the small datasets in demo/data/, then checks
# the results against demo/expected_output/.
#
#   conda activate mpra-env
#   bash demo/run_demo.sh
#
# Everything is written to demo/output/, which is not tracked by git. Nothing
# outside demo/ is read or written, so the demo cannot disturb the full
# analyses in Analysis/.
#
# See demo/README.md for what each step does, the expected output and the
# expected run time.
# =============================================================================
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/.." && pwd)"
ANALYSIS="$REPO_ROOT/Analysis"
DATA="$DEMO_DIR/data"
OUT="$DEMO_DIR/output"
PYTHON="${PYTHON:-python}"

rm -rf "$OUT"
mkdir -p "$OUT"

echo "=============================================================="
echo "HIV-MPRA demo"
echo "  repository : $REPO_ROOT"
echo "  python     : $("$PYTHON" --version 2>&1)"
echo "  output     : $OUT"
echo "=============================================================="
echo

START=$SECONDS

# -----------------------------------------------------------------------------
# 1. Saturation mutagenesis  (Analysis/SatMut)
#
# The SatMut scripts resolve their paths from their own location, so the demo
# stages a copy of SatMut/code next to the demo input. Nothing in
# Analysis/SatMut/ is modified.
# -----------------------------------------------------------------------------
echo "--- [1/3] Saturation mutagenesis: HIV-1 REJO tile 6, Jurkat ----------"
SM="$OUT/SatMut"
mkdir -p "$SM/data/raw" "$SM/data/metadata"
cp -r "$ANALYSIS/SatMut/code" "$SM/code"
rm -rf "$SM/code/__pycache__"
cp "$DATA/satmut/OL53_run_Jurkat_activity_meta.tsv" "$SM/data/raw/"
cp "$DATA/satmut/id_seq_map.tsv"                    "$SM/data/metadata/"

"$PYTHON" "$SM/code/0_filter_data.py"
"$PYTHON" "$SM/code/1_infer_mutation.py"
"$PYTHON" "$SM/code/2_delta_activity.py"
"$PYTHON" "$SM/code/3_satmut_stats.py"
"$PYTHON" "$SM/code/5_logos_other.py" \
  --in-dir "$SM/results/satmut_stats" \
  --pattern '*Jurkat_satmut_effects_stats.tsv' \
  --metric post_log2Skew --agg mean \
  --fdr-col log2Skew_fdr --fdr-max 0.1 \
  --out-dir "$SM/results/logos_effect" \
  --bp-per-inch 8 --min-width 12 --height 4 --font-size 10 \
  --cell-type Jurkat
echo

# -----------------------------------------------------------------------------
# 2. Motif grammar: tile 6 core-promoter TATA box  (Analysis/Motifs)
# -----------------------------------------------------------------------------
echo "--- [2/3] TATA-box calls: 300 HIV-1 isolates, tile 6 -----------------"
"$PYTHON" "$ANALYSIS/Motifs/code/12_tile6_tata_calls.py" \
  --sequences "$DATA/motifs/sequences.tsv" \
  --ref-seqs  "$DATA/motifs/ref_seqs.tsv" \
  --meme      "$DATA/motifs/TBP_MA0108.3.meme" \
  --outdir    "$OUT/motifs"
echo

# -----------------------------------------------------------------------------
# 3. Codon entropy and the circular-shift window test  (Analysis/Entropy)
# -----------------------------------------------------------------------------
echo "--- [3/3] Codon entropy + circular-shift test: gag, 300 isolates -----"
"$PYTHON" "$ANALYSIS/Entropy/code/extract_hxb2_windows.py" \
  --aln "$DATA/entropy/gag_demo.fasta" \
  --ref-start 790 --codonize \
  --window gag_all:790-2080 \
  --outdir "$OUT/entropy/windows"

"$PYTHON" "$ANALYSIS/Entropy/code/sld_vs_motifs.py" \
  --aln "$OUT/entropy/windows/gag_all_HXB2_790_2082.aln.fasta" \
  --hxb2-start 790 --env-start 790 \
  --out         "$OUT/entropy/gag_demo.sld.tsv" \
  --plot-prefix "$OUT/entropy/gag_demo.sld" \
  --window-test motifRegion:1486-1506 \
  --window-test-nperm 10000
echo

ELAPSED=$(( SECONDS - START ))

# -----------------------------------------------------------------------------
# Check the results against demo/expected_output/
# -----------------------------------------------------------------------------
echo "--- Checking output against demo/expected_output/ --------------------"
set +e
"$PYTHON" "$DEMO_DIR/check_output.py" --demo-dir "$DEMO_DIR"
STATUS=$?
set -e

echo
echo "=============================================================="
printf 'Analyses finished in %dm %02ds.\n' $(( ELAPSED / 60 )) $(( ELAPSED % 60 ))
echo "Output is in $OUT"
if [ "$STATUS" -eq 0 ]; then
  echo "Result: PASS"
else
  echo "Result: FAIL — see the mismatches listed above."
fi
echo "=============================================================="
exit "$STATUS"
