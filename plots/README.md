# MPRA Patient-Isolate Analysis Pipeline

Isolate- and patient-level summary figures for the HIV-MPRA manuscript.
See the [top-level README](../README.md) for repository structure, data
availability and the full execution order.

## Scripts

Run these in order. All three read the same input table and resolve paths
relative to their own location, so they can be launched from any working
directory.

1. `01_clade_dot_heatmaps.py`
   Generates isolate-level clade summaries and per-tile activation dot heatmaps.
   → `results/clade_dot_heatmaps/`

2. `02_obtain_PWH_isolates.py`
   Generates patient-level DNA/RNA-stratified matrices, scatter plots, and
   per-patient variability summaries.
   → `results/patient_scatters/`

3. `03_PWH_seq_align.py`
   Generates per-patient MAFFT-aligned sequence heatmaps combined with
   log2-fold-change panels across stimulation conditions.
   → `results/PWH_seq_align/`
   Requires `mafft` on `PATH` (included in the conda environment).

## Input

All three scripts read `data/patient_isolates_metadata_psdcountactivity.csv`,
which is not tracked in this repository — see
[Data availability](../README.md#data-availability) for where to obtain it and
[Expected input schemas](../README.md#expected-input-schemas) for the required
columns.

## Environment

The conda environment is defined once at the top level of the repository:

```bash
conda env create -f ../environment.yml
conda activate mpra-env
```
