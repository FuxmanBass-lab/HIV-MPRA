# HIV-MPRA

Analysis code for the manuscript:

> **Cis-regulatory architecture shapes HIV transcription within individuals and across global viral diversity**

This repository contains the four analysis modules used to produce the figures
and statistics reported in the paper. Everything here operates on processed MPRA
activity tables and HIV-1 sequence alignments; read counting and differential
activity estimation happen upstream (see [Data availability](#data-availability)).

- [Repository structure](#repository-structure)
- [Environment setup](#environment-setup)
- [Data availability](#data-availability)
- [Execution order](#execution-order)
- [Working directories](#working-directories)
- [Analysis parameters](#analysis-parameters)
- [License](#license)

---

## Repository structure

| Module | Contents | Manuscript section |
| --- | --- | --- |
| [`SatMut/`](SatMut/) | Saturation-mutagenesis analysis of the tile 6 and tile 13 regulatory regions: per-position mutational effects, empirical-Bayes shrinkage of effect sizes, Storey q-values, and sequence-logo / lollipop visualisations. | Saturation mutagenesis of HIV regulatory elements |
| [`Motifs/`](Motifs/) | TF motif scanning across isolate tiles with FIMO, family assignment and de-duplication, motif "grammar" (combinations of canonical binding sites) per isolate, and association of grammars with MPRA activity across stimulation conditions and across people with HIV. | TF motif content and motif grammar vs. activity |
| [`Entropy/`](Entropy/) | Sequence-conservation analyses on LANL HIV-1 alignments: per-site nucleotide and amino-acid entropy relative to HXB2, and synonymous-leaning diversity (SLD) tested against motif positions. | Conservation of regulatory sequence |
| [`plots/`](plots/) | Isolate- and patient-level summary figures: clade-stratified activation dot heatmaps, DNA/RNA-stratified patient matrices and scatter plots, and MAFFT-aligned per-patient sequence heatmaps paired with log2 fold-change panels. | Clade- and patient-level variation |

<!-- The "Manuscript section" column above describes what each module analyses;
     it is not a figure-by-figure mapping. Update it to match the final section
     titles before submission. -->


Each module follows the same layout:

```
<Module>/
├── code/      analysis scripts
├── data/      inputs
└── results/   outputs
```

> **Browsing the results.** The outputs of the Motifs pipeline are committed and
> browsable under [`Motifs/results/`](Motifs/results/), which has its own
> [README](Motifs/results/README.md) mapping every directory to the script that
> produced it. `Entropy/results/` and `SatMut/results/` likewise hold their
> committed figures. Large regenerable intermediates are not committed — see
> [Data availability](#data-availability).

Each module has its own README covering its inputs, execution order and how to
read its outputs — start there for anything module-specific:

| | |
| --- | --- |
| [`SatMut/README.md`](SatMut/README.md) | what the empirical-Bayes statistics compute, output naming, reading the logos |
| [`Motifs/results/README.md`](Motifs/results/README.md) | results tree, script → output map, figure naming conventions |
| [`Entropy/README.md`](Entropy/README.md) | regions analysed, the SLD entropy decomposition |
| [`plots/README.md`](plots/README.md) | the three patient-level plotting scripts |

Also: [`SatMut/data/README.md`](SatMut/data/README.md) (input schema and the
oligo `ID` grammar), [`SatMut/code/pipeline.txt`](SatMut/code/pipeline.txt)
(command sequence), and the [`02_motif_scans.py`](Motifs/code/02_motif_scans.py)
module docstring (motif-scanner design and parameters).

---

## Environment setup

All modules share a single conda environment, defined at the top level.

```bash
conda env create -f environment.yml
conda activate mpra-env
```

This provides Python 3.10 plus pandas, numpy, scipy, matplotlib, seaborn,
biopython, logomaker, requests and MAFFT — all pinned to the versions used for
the published analyses.

**Exact reproduction.** [`environment.lock.yml`](environment.lock.yml) pins every
transitive dependency to an exact version *and* build string for linux-64:

```bash
conda env create -f environment.lock.yml
```

Use `environment.yml` on other platforms (it pins versions but resolves builds
locally); use the lockfile on linux-64 when you need a byte-identical
environment.

### MEME Suite / FIMO

The motif-scanning step ([`Motifs/code/02_motif_scans.py`](Motifs/code/02_motif_scans.py)
with `--use_fimo`) calls the `fimo` binary from the **MEME Suite 5.5.5**. MEME
requires an older `icu` than the rest of the stack and is therefore *not*
co-installable in `mpra-env`. Pick whichever of these fits your system —
[`Motifs/code/run.sh`](Motifs/code/run.sh) supports all three:

1. **Environment module** (typical on HPC), which `run.sh` loads automatically:
   ```bash
   module load meme/5.5.5
   ```
2. **A dedicated conda environment:**
   ```bash
   conda env create -f environment-meme.yml     # or environment-meme.lock.yml
   export FIMO_BIN="$(conda run -n mpra-meme which fimo)"
   ```
3. **An existing installation** — just point at it:
   ```bash
   export FIMO_BIN=/path/to/fimo
   ```

`run.sh` also honours `CONDA_ENV` (default `mpra-env`), `CONDA_BASE` and
`MEME_MODULE`, and contains no machine-specific paths.

---

## Data availability

MPRA read counts and processed activity tables are deposited in NCBI GEO under
accession **[GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900)**.

> **Note for reviewers and editors.** GSE326900 is private until its scheduled
> release on **1 April 2027**. Use the secure reviewer token supplied with the
> manuscript to access it before then.

### Included in this repository

Most inputs needed to reproduce the analyses ship with the code, so the pipeline
runs without waiting for the GEO release:

| Input | Location |
| --- | --- |
| MPRA activity tables, per cell type / condition | `Motifs/data/activity/`, `SatMut/data/raw/` |
| Oligo ID → sequence map | `SatMut/data/metadata/id_seq_map.tsv` |
| Isolate tile sequences and reference alignments | `Motifs/data/sequences.tsv`, `Motifs/data/ref_seqs_all.tsv` |
| Isolate clade assignments | `Motifs/data/clades.tsv` |
| Patient ↔ isolate map and per-tile selections | `Motifs/data/patients/` |
| TF panel and family configuration | `Motifs/data/TFs.tsv`, `family_precedence.tsv`, `family_composites.tsv` |
| JASPAR 2024 CORE motifs (MEME format) | `Motifs/data/jaspar2024_human_core.meme` |
| LANL HIV-1 2022 `env`/`gag` alignments and motif annotations | `Entropy/data/` |

**Reading the control rows.** Alongside the `HIV-1:` / `HIV-2:` oligos the
tables retain the library's positive and negative controls, identified by
`project == negCtrl` / `posCtrl`. Their IDs do not follow the viral naming
scheme, so they look out of place at first glance — for example
`10:110548543:C:T:R:wC` (human genomic sequence, named `chr:pos:ref:alt`) and
`seq10261_shuffled_0` (dinucleotide-shuffled). The SatMut pipeline drops them at
step 1 (`0_filter_data.py` keeps only `project == viral_satmut`), and the Motifs
analyses select tiles by HIV-prefixed ID, so they do not enter any reported
statistic.

### Obtained separately

| Input | Obtain from | Place at |
| --- | --- | --- |
| Raw sequencing reads and count tables | [GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900) | — |
| Patient isolate metadata + activity | `<Supplementary Table — TBD>` | `plots/data/patient_isolates_metadata_psdcountactivity.csv` |
| Full isolate genomes (only for re-deriving the background model) | NCBI, via `Motifs/code/00_download_genomes.py` | `Motifs/data/genomes/` |

### What is and is not committed

Everything under `results/` is reproducible by re-running the pipeline. Some of
it is committed so the outputs can be browsed without running anything:

| Module | Committed | Not committed |
| --- | --- | --- |
| `Motifs/` | all of `results/` — figures, motif counts, per-hit tables, grammar tables | `logs/`, `data/genomes/` |
| `Entropy/` | all of `results/` — alignment windows, conservation and SLD tables, figures | — |
| `SatMut/` | `results/logos_effect/`, `results/logos_lolipop_jurkat/`, `results/logos_lolipop_T/` | `data/filtered/`, `data/complete/`, `results/delta_activity/`, `results/satmut_stats/`, `results/logos_ic/` |
| `plots/` | — | all of `results/` |

### Expected input schemas

**`SatMut/data/`** — see [`SatMut/data/README.md`](SatMut/data/README.md) for the
full column specification and the `ID` mutation grammar (`:m0` for reference,
`:m<REF><POS><ALT>` for substitutions).

**`Motifs/data/sequences.tsv`** — tab-separated, one row per isolate × tile:

| Column | Description |
| --- | --- |
| `family` | Virus family label |
| `strain` | Isolate / strain name |
| `genome` | Genome accession — becomes the isolate ID throughout the pipeline |
| `tile_id` | Full tile identifier, e.g. `HIV-1:<strain>:6:+_<accession>` |
| `tile_sequence` | Tile nucleotide sequence |
| `tile_type` | Tile category |

**`Motifs/data/clades.tsv`** — columns `tile_id`, `Clade`. Subtypes are collapsed
to major clades (`A1`→`A`, etc.) inside the scripts.

**`Motifs/data/TFs.tsv`** — columns `family`, `TFs` (comma-separated TF symbols).
`family_precedence.tsv` (`family`, `priority`) and `family_composites.tsv`
(`meta_family`, `members`) control how overlapping hits are resolved to a single
family.

**`Motifs/data/activity/*.tsv`** — two shapes are consumed:
- Activity tables: `ID`, `ctrl_mean`, `exp_mean`, `log2FoldChange`, `lfcSE`,
  `stat`, `pvalue`, `padj`. The `*_withreplicates.tsv` variants add per-replicate
  columns named `activity_<condition>_r<N>`.
- Comparison tables: `ID`, `dna_mean`, `grp1_mean`, `grp2_mean`,
  `log2FoldChange`, `pvalue`, `padj`.

**`Motifs/data/ref_seqs_all.tsv`** — columns `tile_id`, `Target_sequence`
(reference), `Query_sequence` (isolate); used by `05_tile{6,13}_motif_pos_aligned.py`
to lift motif coordinates onto the reference axis.

**`plots/data/patient_isolates_metadata_psdcountactivity.csv`** — one row per
isolate × tile measurement. Required columns: `tile`, `dna_mean`,
`Strain_Subtype`, `final_pat_code` (patient code), `isolate_sequence`, and the
log2 fold-change columns `BE_Unstim_log2FoldChange`, `psdcnt_Stim_log2FoldChange`,
`psdcnt_TNF_log2FoldChange`, `psdcnt_IFNG_log2FoldChange`.

**`Entropy/data/`** — LANL-style aligned FASTA files (all records the same
length, including an HXB2 / K03455 reference record).

---

## Execution order

The four modules are **independent of one another** and can be run in any order —
no module reads another's output. (`Entropy/` overlays motif positions on its
conservation plots, but reads them from the pre-computed
`Entropy/data/env{1,2}_motifs.json`, not from `Motifs/results/`.) Within a
module, run the scripts in the order below.

### 1. SatMut

Full commands, including every plotting flag used for the manuscript figures,
are in [`SatMut/code/pipeline.txt`](SatMut/code/pipeline.txt). Run from
`SatMut/`:

| Step | Script | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `0_filter_data.py` | `data/raw/*.tsv[.gz]` | `data/filtered/` |
| 2 | `1_infer_mutation.py` | `data/filtered/`, `data/metadata/id_seq_map.tsv` | `data/complete/` |
| 3 | `2_delta_activity.py` | `data/complete/` | `results/delta_activity/` |
| 4 | `3_satmut_stats.py` | `results/delta_activity/`, `data/complete/` | `results/satmut_stats/` |
| 5 | `4_logos_lolipop.py` | `results/satmut_stats/` | `results/logos_lolipop_jurkat/`, `results/logos_lolipop_T/` (set by `--out-dir`) |
| 6 | `5_logos_other.py` | `results/satmut_stats/` | `results/logos_effect/`, `results/logos_ic/` |

Steps 1–4 produce intermediates that are not committed; the logo figures from
steps 5–6 are.

```bash
cd SatMut
python code/0_filter_data.py
python code/1_infer_mutation.py
python code/2_delta_activity.py
python code/3_satmut_stats.py
# then the 4_/5_ logo commands from code/pipeline.txt
```

### 2. Motifs

Run from `Motifs/code/` unless noted. Every script's argument defaults already
point at the right location in the results tree, so the steps below run without
arguments unless you want to override something.

Results are organised into two parallel tracks — `results/isolates/` (all HIV
isolates) and `results/patients/` (the subset mapping to people with HIV), with
`results/tf_panel/` shared. See [`Motifs/results/README.md`](Motifs/results/README.md).

| Step | Script | Purpose | Writes to |
| --- | --- | --- | --- |
| 1 | `00_download_genomes.py` | *(optional)* Fetch genomes from NCBI and compute the genome-wide A/C/G/T background. Needs network + `--email`. The background is already hard-coded as `FIXED_BG` in `02_motif_scans.py`, so this is only needed to re-derive it. | `data/genomes/` |
| 2 | `00_PWMs.py` | Filter JASPAR to the TF panel in `TFs.tsv`. | `results/tf_panel/` |
| 3 | `01_generate_fastas.py` | Split `data/sequences.tsv` into one FASTA per tile. **Run from `Motifs/`** (or from `code/` with `--sequences ../data/sequences.tsv --outdir ../results/isolates`). | `results/isolates/tiles/` |
| 4 | `run.sh` → `02_motif_scans.py` | FIMO scan + family assignment + de-duplication. | `results/isolates/motif_counts/` |
| 5 | `03_histogram_scores.py` | FIMO score distribution per TF / gene / family (QC). | `results/isolates/figures/score_histograms/` |
| 6 | `04_piechart.py` | Per-clade motif-count pie matrices per tile. | `results/isolates/figures/clade_pies/` |
| 7 | `05_tile{6,13}_motif_pos_aligned.py` | Lift hits onto reference coordinates (writes `*.hits.aligned.tsv` beside the input) and plot positional distributions. **Required before step 8.** | `results/isolates/figures/motif_positions/` |
| 8 | `06_tile{6,13}_motif_grammar.py` | Assign hits to fixed positional bins; build per-isolate grammar bitstrings. | `results/isolates/motif_grammar/` |
| 9 | `07_tile{6,13}_plot_grammar_activity.py` | Activity distribution per motif grammar, across conditions. | `results/isolates/figures/grammar_activity/` |
| 10 | `08_scatter_IRF_IFNg.py` | IRF_x3 motif strength vs. IFN-γ activity. | `results/isolates/figures/irf_activity/` |
| 11 | `09_patients_variability_tile{6,13}.py` → `09_plot_patients_variability_tile{6,13}.py` | Per-patient grammar variability. The `09_patients_*` scripts write to **stdout** — redirect to a file, as shown in their docstrings. | `results/patients/figures/grammar_variability/` |
| 12 | `10_patients_activity_variation{,_jurkat,_jurkatinf}.py` | Replicate/patient activity variance vs. activity, one script per condition. | `results/patients/activity_variation/{primaryT,jurkat,jurkat_ifng}/` |
| 13 | `10_plot_patients_activity_variation*.py` | Grammar-vs-activity panels restricted to patient isolates. | `results/patients/figures/grammar_activity/` |
| — | `nfkb_sp.py` | Standalone QC: do SP/KLF and NFKB/REL hits overlap within tile 6? | `results/isolates/motif_counts/tile6_overlaps_*.tsv` |

```bash
cd Motifs
python code/01_generate_fastas.py          # step 3 runs from Motifs/
cd code
bash run.sh                                # step 4
python 05_tile6_motif_pos_aligned.py       # step 7 — must precede step 8
python 06_tile6_motif_grammar.py           # step 8
python 07_tile6_plot_grammar_activity.py   # step 9
...
```

**Patient track.** Steps 4, 7 and 8 are re-run against the patient tile set by
pointing the same scripts at the `patients/` tree, e.g.:

```bash
python 05_tile6_motif_pos_aligned.py \
  --hits   ../results/patients/motif_counts/tile_6.hits.tsv \
  --outdir ../results/patients/figures/motif_positions/tile6
```

### 3. Entropy

Run from `Entropy/`. Each script's docstring carries the exact invocation used.

| Step | Script | Purpose |
| --- | --- | --- |
| 1 | `extract_hxb2_windows.py` | Cut HXB2-coordinate windows out of the LANL alignment → `results/windows_env_codon/`, `results/windows_gag_codon/` (the `_codon` suffix reflects `--codonize`, which expands each window to whole codons). Window coordinates and codon frames are recorded in [`Entropy/data/meta.tsv`](Entropy/data/meta.tsv). |
| 2 | `site_conservation_vs_hxb2.py` | Per-site nucleotide/amino-acid conservation and entropy vs. HXB2 → `results/conservation/`. |
| 3 | `sld_vs_motifs.py` | Synonymous-leaning diversity per codon, permutation-tested against motif positions → `results/syn*/`. |

### 4. plots

Run from anywhere — these scripts resolve paths relative to their own location.

```bash
python plots/code/01_clade_dot_heatmaps.py
python plots/code/02_obtain_PWH_isolates.py
python plots/code/03_PWH_seq_align.py   # requires MAFFT on PATH
```

All three read the same input
(`plots/data/patient_isolates_metadata_psdcountactivity.csv`) and are
independent of each other. See [`plots/README.md`](plots/README.md).

> **This input is not distributed with the repository.** Unlike the other three
> modules, `plots/` cannot be run from a fresh clone until you supply
> `plots/data/patient_isolates_metadata_psdcountactivity.csv` — see
> [Obtained separately](#obtained-separately) for its source and
> [Expected input schemas](#expected-input-schemas) for the required columns.

---

## Working directories

Path handling is not uniform across the repository. This table is authoritative:

| Scripts | Required working directory | Why |
| --- | --- | --- |
| `SatMut/code/0_`–`3_` | anywhere | Resolve paths from `__file__`. |
| `SatMut/code/4_`, `5_` | `SatMut/` | Fully CLI-driven; the commands in `pipeline.txt` use paths relative to `SatMut/`. |
| `Motifs/code/01_generate_fastas.py` | `Motifs/` | Argument defaults are `data/sequences.tsv` and `results/isolates`. |
| all other `Motifs/code/*` and `run.sh` | `Motifs/code/` | Argument defaults and hard-coded paths begin with `../`. |
| `Entropy/code/*` | `Entropy/` | Fully CLI-driven; docstring examples use paths relative to `Entropy/`. |
| `plots/code/*` | anywhere | Resolve paths from `__file__`. |

---

## Analysis parameters

Motif-scanning thresholds are set in
[`Motifs/code/run.sh`](Motifs/code/run.sh) and documented in the
[`02_motif_scans.py`](Motifs/code/02_motif_scans.py) module docstring. The values
used for the published analyses:

| Parameter | Value | Meaning |
| --- | --- | --- |
| `--p_thresh` | `1e-4` | FIMO per-position p-value threshold. |
| `--q_thresh` | `0.10` | Benjamini–Hochberg q-value threshold. |
| `--min_fimo_score` | `10` | Minimum FIMO log-likelihood-ratio score, applied **in addition** to the p- and q-value thresholds. |
| `--nms_factor` | `0.8` | Per-motif non-maximum-suppression radius, as a fraction of motif length. |
| `--tf_dedupe_bp` / `--tf_iou` / `--tf_shift_bp` | `8` / `0.4` / `2` | Collapse multiple PWMs for the same TF symbol. |
| `--family_dedupe_bp` / `--family_iou` / `--family_shift_bp` | `10` / `0.4` / `2` | Resolve overlapping loci to one family, by precedence. |

Background base frequencies are fixed to the HIV genome-wide values
(A 0.362054, C 0.176903, G 0.239302, T 0.221741) and override the MEME header
background.

Downstream, grammar analyses retain only signatures observed in ≥ 10 isolates
(`--min-n 10`), and SatMut logos are filtered at FDR ≤ 0.1 (`--fdr-max 0.1`)
where indicated in `SatMut/code/pipeline.txt`.

---

## License

Released under the [MIT License](LICENSE).
