#!/usr/bin/env bash
# Run the TSS module from start to finish. All paths come from environment variables.
#
#   export LIBRARY_FASTA=...   collapsed OL53 oligo library (FASTA)
#   export ATTRIBUTES=...      OL53.attributes
#   export DICTIONARY=...      barcode dictionary (MPRAmatch output, barcode<TAB>oligo)
#   export COUNT_FILE=...      MPRAcount output (OL53.count)
#   export FASTQ_5P="rep1=<R2.fastq.gz> rep2=<...> rep3=<...>"   5' (TSO) libraries, Read 2
#   export FASTQ_3P="rep1=<R1.fastq.gz> rep2=<...> rep3=<...>"   3' libraries, Read 1
#   bash Analysis/TSS/code/run.sh
#
# Optional:
#   WORKDIR     folder for the per-oligo mapping tables (default: <module>/work/mapping)
#   MAX_READS   test run: only the first N reads of every FASTQ
#
# Every script runs in a single process. Step 01 is the slow one (the 5' libraries have about 25 million
# reads in total); on a cluster submit this script as one job, for example
#   sbatch -c 1 --mem=16G -t 08:00:00 --wrap "bash Analysis/TSS/code/run.sh"
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE="$(dirname "$HERE")"
: "${LIBRARY_FASTA:?}" "${ATTRIBUTES:?}" "${DICTIONARY:?}" "${COUNT_FILE:?}" "${FASTQ_5P:?}" "${FASTQ_3P:?}"
WORKDIR="${WORKDIR:-$MODULE/work/mapping}"

# "rep1=a.fastq.gz rep2=b.fastq.gz" -> "--fastq rep1=a.fastq.gz --fastq rep2=b.fastq.gz"
FQ5=(); for item in $FASTQ_5P; do FQ5+=(--fastq "$item"); done
FQ3=(); for item in $FASTQ_3P; do FQ3+=(--fastq "$item"); done
TEST=(); [ -n "${MAX_READS:-}" ] && TEST+=(--max-reads "$MAX_READS")

python "$HERE/00_tile_coordinates.py" --library-fasta "$LIBRARY_FASTA"
python "$HERE/01_map_5p_ends.py" --library-fasta "$LIBRARY_FASTA" "${FQ5[@]}" --outdir "$WORKDIR" ${TEST[@]+"${TEST[@]}"}
python "$HERE/02_count_3p_barcodes.py" --dictionary "$DICTIONARY" "${FQ3[@]}" --count-file "$COUNT_FILE" --outdir "$WORKDIR" ${TEST[@]+"${TEST[@]}"}
python "$HERE/03_tile_tables.py" --library-fasta "$LIBRARY_FASTA" --attributes "$ATTRIBUTES" --mapping-dir "$WORKDIR"
python "$HERE/04_figures.py"
python "$HERE/05_isolate_panel_window.py" --library-fasta "$LIBRARY_FASTA" --attributes "$ATTRIBUTES" --mapping-dir "$WORKDIR"
