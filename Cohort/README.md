# Cohort — activity across clades and across people with HIV

Descriptive summaries of MPRA activity organised by where the virus came from:
by clade across the full isolate panel, and by individual within the cohort of
people with HIV (PWH).

This is the module that characterises the *measured* variation. The others
explain it — `Motifs/` by binding-site content, `SatMut/` by point mutation,
`Entropy/` by sequence conservation.

All three scripts resolve paths from their own location, so they can be run from
any working directory, and they are independent of each other.

## Scripts

| | Script | Produces |
| --- | --- | --- |
| 1 | `01_clade_dot_heatmaps.py` | Isolate-level clade summaries and per-tile activation dot heatmaps. Subtypes are collapsed to major clades (`A1`→`A`, etc.); tiles 6, 9, 11 and 13 are retained. → `results/clade_dot_heatmaps/` |
| 2 | `02_obtain_PWH_isolates.py` | Patient-level matrices stratified by DNA and RNA, scatter plots, and per-patient variability summaries — including which participants carry isolates from more than one clade. → `results/patient_scatters/` |
| 3 | `03_PWH_seq_align.py` | Per-patient MAFFT alignments of isolate sequences, drawn as sequence heatmaps beside log2 fold-change panels across stimulation conditions. → `results/PWH_seq_align/` |

```bash
python Cohort/code/01_clade_dot_heatmaps.py
python Cohort/code/02_obtain_PWH_isolates.py
python Cohort/code/03_PWH_seq_align.py   # requires MAFFT on PATH
```

`mafft` is included in the conda environment.

## Input

All three read a single table,
`data/patient_isolates_metadata_psdcountactivity.csv` — one row per
isolate × tile measurement.

| Column | Description |
| --- | --- |
| `tile` | tile identifier; rows are filtered to those containing `HIV` |
| `dna_mean` | mean DNA (plasmid) count; rows below 50 are dropped |
| `Strain_Subtype` | isolate subtype, collapsed to a major clade for display |
| `final_pat_code` | participant code; blank / `0` / `NA` values are dropped |
| `isolate_sequence` | isolate tile sequence, aligned by script 3 |
| `BE_Unstim_log2FoldChange` | activity, unstimulated |
| `psdcnt_Stim_log2FoldChange` | activity, stimulated |
| `psdcnt_TNF_log2FoldChange` | activity, TNF |
| `psdcnt_IFNG_log2FoldChange` | activity, IFN-γ |

This table is included in the repository (`Cohort/data/`), so the module runs
from a fresh clone with no additional downloads.

## Outputs

`results/` is committed for browsing; all three scripts regenerate it from the
input table above.

| Directory | Contents |
| --- | --- |
| `results/clade_dot_heatmaps/` | per-tile activation dot heatmaps and `isolate_clade_table.csv` |
| `results/patient_scatters/` | per-patient activity matrices, DNA/RNA-split tables and scatter plots |
| `results/PWH_seq_align/` | per-patient alignment + log2 fold-change panels |

## Environment

The conda environment is defined once at the top level of the repository:

```bash
conda env create -f ../environment.yml
conda activate mpra-env
```
