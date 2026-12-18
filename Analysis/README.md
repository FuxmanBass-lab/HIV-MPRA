# Analysis

Analysis code for the manuscript:

> **Cis-regulatory architecture shapes HIV transcription within individuals and across global viral diversity**

Five analysis modules produce the figures and statistics from processed MPRA
activity tables and HIV-1 sequence alignments. [`Preprocessing/`](Preprocessing/)
records how those tables were derived from the MPRA pipeline's output.

This directory is one of three parts of the [HIV-MPRA repository](../README.md).
The other two sit beside it: [`MPRA-pipeline/`](../MPRA-pipeline/), which turns
sequencing reads into the activity tables, and
[`MPRA-predictor/`](../MPRA-predictor/), the CREST activity-prediction model.

**Commands in this README and in the module READMEs are written relative to
`Analysis/`**, so `cd Analysis` first. The scripts themselves run from any
directory (see [Working directories](#working-directories)).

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
| [`Motifs/`](Motifs/) | TF motif scanning across isolate tiles with FIMO, family assignment and de-duplication, motif "grammar" (combinations of canonical binding sites) per isolate, association of grammars with MPRA activity across stimulation conditions and across people with HIV, and a core-promoter TATA-box contrast within fixed grammars. | TF motif content and motif grammar vs. activity |
| [`Entropy/`](Entropy/) | Sequence-conservation analyses on LANL HIV-1 alignments: per-site nucleotide and amino-acid entropy relative to HXB2, and synonymous-leaning diversity (SLD) tested against motif positions. | Conservation of regulatory sequence |
| [`Cohort/`](Cohort/) | Activity summarised by clade across the isolate panel and by individual within the cohort of people with HIV: clade-stratified activation dot heatmaps, DNA/RNA-stratified patient matrices and scatter plots, and MAFFT-aligned per-patient sequence heatmaps paired with log2 fold-change panels. | Clade- and patient-level variation |
| [`TSS/`](TSS/) | Transcription start sites of the reporter transcripts, mapped by template-switching (TSO) sequencing of the OL53 run: where a tested HIV element's transcription actually initiates — inside the 200 nt element or at the vector's minimal promoter. Reads the TSO libraries; the per-tile tables in `results/` are committed. | Mapping of transcription initiation |
| [`Preprocessing/`](Preprocessing/) | How the committed activity tables were derived from the MPRA pipeline's output: the OL53 run configuration, and the filter that restricts the multi-virus library's tables to HIV oligos plus library controls. Not needed to run the other modules. | MPRA data analysis |

<!-- The "Manuscript section" column above describes what each module analyses;
     it is not a figure-by-figure mapping. Update it to match the final section
     titles before submission. -->

Each of the five analysis modules follows the same layout:

```
<Module>/
├── code/      analysis scripts
├── data/      inputs
└── results/   outputs
```

> **Browsing the results.** The outputs of the Motifs pipeline are committed and
> browsable under [`Motifs/results/`](Motifs/results/);
> [`Motifs/README.md`](Motifs/README.md) maps every directory to the script that
> produced it. `Entropy/results/` and `SatMut/results/` likewise hold their
> committed figures. Large regenerable intermediates are not committed — see
> [Data availability](#data-availability).

Each module has its own README covering its inputs, execution order and how to
read its outputs — start there for anything module-specific:

| | |
| --- | --- |
| [`SatMut/README.md`](SatMut/README.md) | what the empirical-Bayes statistics compute, output naming, reading the logos |
| [`Motifs/README.md`](Motifs/README.md) | TF panel, how a scan hit becomes a call, the tile 6/13 grammar bins, the tile 6 TATA box and what confounds it, results tree |
| [`Entropy/README.md`](Entropy/README.md) | regions analysed, the SLD entropy decomposition |
| [`Cohort/README.md`](Cohort/README.md) | the clade and per-participant summaries, and the input table they need |
| [`TSS/README.md`](TSS/README.md) | the 5′-end mapping rules, the two counting rules, the denominators and background, the isolate-panel window |
| [`Preprocessing/README.md`](Preprocessing/README.md) | pipeline output → the committed tables: the pinned pipeline version, re-running it for OL53, and the HIV-only filter |

Also: [`SatMut/data/README.md`](SatMut/data/README.md) (input schema and the
oligo `ID` grammar), [`SatMut/code/pipeline.txt`](SatMut/code/pipeline.txt)
(command sequence), and the [`02_motif_scans.py`](Motifs/code/02_motif_scans.py)
module docstring (motif-scanner design and parameters).

---

## Environment setup

All modules share a single conda environment, defined in this directory.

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

Two NCBI GEO accessions cover the sequencing behind these analyses:

| Accession | Holds | Needed by |
| --- | --- | --- |
| **[GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900)** | MPRA read counts, processed activity tables, and the OL53 library definition | `MPRA-pipeline/` |
| **[GSE361099](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE361099)** | The 5′ (TSO) and 3′ sequencing libraries for the start-site analysis | `TSS/` steps 0-2 and 5 |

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
| Patient isolate metadata + activity | `Cohort/data/patient_isolates_metadata_psdcountactivity.csv` |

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
| TSO 5′ and 3′ sequencing libraries (`TSS/` only) | [GSE361099](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE361099) | — |
| Full isolate genomes (only for re-deriving the background model) | NCBI, via `Motifs/code/00_download_genomes.py` | `Motifs/data/genomes/` |

### What is and is not committed

Everything under `results/` is reproducible by re-running the pipeline. Some of
it is committed so the outputs can be browsed without running anything:

| Module | Committed | Not committed |
| --- | --- | --- |
| `Motifs/` | all of `results/` — figures, motif counts, per-hit tables, grammar tables, TATA calls and activity tables | `logs/`, `data/genomes/` |
| `Entropy/` | all of `results/` — alignment windows, conservation and SLD tables, figures | — |
| `SatMut/` | `results/logos_effect/`, `results/logos_lolipop_jurkat/`, `results/logos_lolipop_T/` | `data/filtered/`, `data/complete/`, `results/delta_activity/`, `results/satmut_stats/`, `results/logos_ic/` |
| `Cohort/` | `data/` and all of `results/` | — |
| `TSS/` | `data/` and all of `results/` — per-tile 5′-end tables, rates, vector budget, GGG control, isolate panel, TSS-map figures | `work/` (per-oligo mapping of the whole library); the `fig_plasmid_5p_map_*` figures, which step 4 regenerates |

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

**`Cohort/data/patient_isolates_metadata_psdcountactivity.csv`** — one row per
isolate × tile measurement. Required columns: `tile`, `dna_mean`,
`Strain_Subtype`, `final_pat_code` (patient code), `isolate_sequence`, and the
log2 fold-change columns `BE_Unstim_log2FoldChange`, `psdcnt_Stim_log2FoldChange`,
`psdcnt_TNF_log2FoldChange`, `psdcnt_IFNG_log2FoldChange`.

**`Entropy/data/`** — LANL-style aligned FASTA files (all records the same
length, including an HXB2 / K03455 reference record).

---

## Execution order

The five modules are **independent of one another** and can be run in any order —
no module reads another's output. (`Entropy/` overlays motif positions on its
conservation plots, but reads them from the pre-computed
`Entropy/data/env{1,2}_motifs.json`, not from `Motifs/results/`.) Within a
module, run the scripts in the order below.

Regenerating the activity tables from the GEO reads is optional, since the
tables are committed; see [`Preprocessing/README.md`](Preprocessing/README.md).
CREST is trained and run from its own submodule; follow
[`../MPRA-predictor/README.md`](../MPRA-predictor/README.md).

### 1. SatMut

Full commands, including every plotting flag used for the manuscript figures,
are in [`SatMut/code/pipeline.txt`](SatMut/code/pipeline.txt). Paths below are
written relative to `SatMut/`, but the scripts run from any directory:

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
python SatMut/code/0_filter_data.py
python SatMut/code/1_infer_mutation.py
python SatMut/code/2_delta_activity.py
python SatMut/code/3_satmut_stats.py
# then the 4_/5_ logo commands from code/pipeline.txt
```

### 2. Motifs

Every script's defaults already point at the right place in the results tree, so
these steps run with no arguments, from any directory.

Results are organised into two parallel tracks — `results/isolates/` (all HIV
isolates) and `results/patients/` (the subset mapping to people with HIV), with
`results/tf_panel/` shared. See [`Motifs/README.md`](Motifs/README.md).

| Step | Script | Purpose | Writes to |
| --- | --- | --- | --- |
| 1 | `00_download_genomes.py` | *(optional)* Fetch genomes from NCBI and compute the genome-wide A/C/G/T background. Needs network + `--email`. The background is already hard-coded as `FIXED_BG` in `02_motif_scans.py`, so this is only needed to re-derive it. | `data/genomes/` |
| 2 | `00_PWMs.py` | Filter JASPAR to the TF panel in `TFs.tsv`. | `results/tf_panel/` |
| 3 | `01_generate_fastas.py` | Split `data/sequences.tsv` into one FASTA per tile. | `results/isolates/tiles/` |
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
| 14 | `12_tile6_tata_calls.py` | Call the tile 6 core-promoter TATA box per isolate. The element is read off an alignment to a tile6+tile9 extended reference rather than scanned with a PWM — the TF panel has no TBP motif, and the element is positionally fixed with AT-rich decoys elsewhere in the tile. Depends only on `data/`. | `results/isolates/motif_grammar/tile6_tata_calls.tsv` |
| 15 | `13_tile6_tata_grammar_activity.py` | TATA vs. TATA-less activity **within** each motif grammar, holding the NFKB/SP architecture fixed. Reports clade composition per group, a clade-adjusted model, and every test repeated with the CRF01 lineage removed. **Requires steps 8 and 14.** | `results/isolates/tata_activity/` |
| 16 | `14_tile6_tata_focus.py` | The same contrast inside one clade **and** one grammar, removing the lineage confounder outright. Collapses duplicate oligos to unique sequences so isolates sharing a tile do not inflate n. **Requires step 15.** | `results/isolates/tata_activity/focus/` |
| — | `11_nfkb_sp.py` | Standalone QC: do SP/KLF and NFKB/REL hits overlap within tile 6? | `results/isolates/motif_counts/tile6_overlaps_*.tsv` |

```bash
python Motifs/code/01_generate_fastas.py          # step 3
bash   Motifs/code/run.sh                         # step 4
python Motifs/code/05_tile6_motif_pos_aligned.py  # step 7 — must precede step 8
python Motifs/code/06_tile6_motif_grammar.py      # step 8
python Motifs/code/07_tile6_plot_grammar_activity.py   # step 9
...
python Motifs/code/12_tile6_tata_calls.py              # step 14
python Motifs/code/13_tile6_tata_grammar_activity.py   # step 15
python Motifs/code/14_tile6_tata_focus.py              # step 16 — defaults: clade B, 0011|0111
```

**Patient track.** Steps 4, 7 and 8 are re-run against the patient tile set by
pointing the same scripts at the `patients/` tree, e.g.:

```bash
python 05_tile6_motif_pos_aligned.py \
  --hits   ../results/patients/motif_counts/tile_6.hits.tsv \
  --outdir ../results/patients/figures/motif_positions/tile6
```

### 3. Entropy

These take every path as an explicit argument; the commands below are written
relative to `Entropy/`. Each script's docstring carries the exact invocation used.

| Step | Script | Purpose |
| --- | --- | --- |
| 1 | `extract_hxb2_windows.py` | Cut HXB2-coordinate windows out of the LANL alignment → `results/windows_env_codon/`, `results/windows_gag_codon/` (the `_codon` suffix reflects `--codonize`, which expands each window to whole codons). Window coordinates and codon frames are recorded in [`Entropy/data/meta.tsv`](Entropy/data/meta.tsv). |
| 2 | `site_conservation_vs_hxb2.py` | Per-site nucleotide/amino-acid conservation and entropy vs. HXB2 → `results/conservation/`. |
| 3 | `sld_vs_motifs.py` | Synonymous-leaning diversity per codon, permutation-tested against motif positions → `results/syn*/`. |

### 4. Cohort

```bash
python Cohort/code/01_clade_dot_heatmaps.py
python Cohort/code/02_obtain_PWH_isolates.py
python Cohort/code/03_PWH_seq_align.py   # requires MAFFT on PATH
```

All three read the same input
(`Cohort/data/patient_isolates_metadata_psdcountactivity.csv`, included in the
repository) and are independent of each other. See
[`Cohort/README.md`](Cohort/README.md).

### 5. TSS

Steps 0-2 and 5 need the raw TSO reads (GEO GSE361099) and the OL53 library
files produced by `MPRA-pipeline/`; step 4 redraws every figure from the
committed tables alone, so it runs with no inputs to fetch:

```bash
python TSS/code/04_figures.py            # reads only the committed results/
```

The full chain, with paths supplied as environment variables, is
[`TSS/code/run.sh`](TSS/code/run.sh); step 1 takes about 3 minutes over the
~25 M reads of the three 5′ libraries and step 2 about 11 minutes over the
~180 M reads of the three 3′ libraries. `--max-reads N` runs a smoke test on
the first N reads. See [`TSS/README.md`](TSS/README.md).

---

## Working directories

**Every script runs from any working directory.** Default input and output paths
are anchored to the module root — the parent of `code/` — which each script
derives from its own location:

```python
_MODULE_ROOT = Path(__file__).resolve().parents[1]
```

So these are equivalent, wherever you happen to be:

```bash
python Motifs/code/07_tile6_plot_grammar_activity.py
cd Motifs/code && python 07_tile6_plot_grammar_activity.py
bash Motifs/code/run.sh          # cd's to its own directory first
```

Paths you pass **explicitly** are still resolved against the current directory,
so `--outdir ./scratch` does what you expect:

```bash
cd /tmp
python ~/HIV-MPRA/Analysis/Motifs/code/04_piechart.py --tiles 6 --outdir ./pies
#   reads   ~/HIV-MPRA/Analysis/Motifs/data + results   (anchored defaults)
#   writes  /tmp/pies                          (explicit, relative to cwd)
```

The `Entropy/` scripts take all their paths as required arguments and have no
defaults to anchor; the commands in [`Entropy/README.md`](Entropy/README.md) are
written relative to `Entropy/`.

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

The tile 6 TATA analysis (steps 14–16) is alignment-based rather than
PWM-scanned; its parameters are:

| Parameter | Value | Meaning |
| --- | --- | --- |
| `TATA_WINDOW` | `[180, 196)` | Reference span read out per isolate (`GCTGCATATAAGCAGC`). Reading a window rather than a fixed offset keeps a 1 bp indel in the flanks from shifting the element out of frame. |
| `TATA_CORE` / `TATA_ELEMENT` | `[186, 191)` / `TATAA` | Core positions, and the consensus whose presence defines a `TATA` call. |
| `--tbp-motif` | `MA0108.3` | JASPAR TBP matrix, trimmed to the 5 core positions and scored under the same fixed HIV background as the FIMO scans. Reported as `tbp_score`, not used to make the call. |
| `--min-identity` / `--min-window-identity` / `--min-core-cov` | `0.60` / `0.50` / `4` | Alignment-quality floors below which an isolate is called `ambiguous` rather than scored. |
| `--min-n` | `10` | Minimum isolates per (grammar × TATA state) group entering a comparison. |
| `--dedupe-sequences` | on | Collapse isolates sharing a byte-identical tile to one observation. Both countings are written to the stats tables; `--no-dedupe-sequences` switches back. |
| `N_PERM` / `N_BOOT` / `SEED` | `10000` / `10000` / `0` | Permutation and bootstrap replicates for the Hodges–Lehmann shift and its CI. The permutation null uses the HL shift, so the estimate, interval and p-value describe the same quantity. |

Grammar-level p-values are BH-adjusted within each (subset, condition). The
TATA-less group is largely a lineage marker — 244 of 305 isolates are CRF01_AE
or a CRF01-containing recombinant — so the clade-adjusted, lineage-removed and
single-clade outputs are the ones to read; see
[`Motifs/README.md`](Motifs/README.md#tile-6-tata-box).

---

## License

Released under the [MIT License](../LICENSE).
