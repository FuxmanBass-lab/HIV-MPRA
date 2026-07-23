# Motifs — TF motif content and motif grammar

Scans every isolate's tile sequence for transcription-factor binding sites,
resolves overlapping matches down to one call per site, and asks whether the
resulting *combination* of sites — the tile's motif **grammar** — predicts MPRA
activity.

The work happens in two parallel tracks:

- **`isolates/`** — all HIV isolates, across tiles 6, 9, 11, 13, 28 and 157.
- **`patients/`** — the subset of isolates that map to people with HIV, for
  tiles 6 and 13, used for the within-individual variability analyses.

Both share the same code; they differ only in which tile FASTAs go in and where
results are written.

Every script runs from any working directory — defaults are anchored to the
module root (see [Working directories](../README.md#working-directories)).

## TF panel

Motifs are grouped into families, so that many PWMs for related factors collapse
to one biological call. [`data/TFs.tsv`](data/TFs.tsv) defines the grouping:

| Family | Factors |
| --- | --- |
| `AP1` | FOS, FOSB, FOSL1/2, JUN, JUNB, JUND |
| `ATF1` | ATF1–7, ATF6B |
| `CTCF` | CTCF |
| `E2F` | E2F1–8 |
| `ETS` | ELF1–4, ELK1/3/4, ETS1/2, GABPA |
| `GATA` | GATA1–6 |
| `GFI` | GFI1, GFI1B |
| `IRF_x1` / `IRF_x2` / `IRF_x3` | IRF6 / IRF1,2,4,5,7,8,9 / IRF3 |
| `NFKB/REL` | REL, RELA, RELB, NFKB1, NFKB2 |
| `NFY` | NFYA/B/C |
| `SP/KLF` | SP1–9, KLF1–17 |
| `STAT` | STAT1–6, STAT5A/B |
| `USF`, `YY1`, `ZBTB33`, `ZNF143` | as named |

The IRF split is deliberate: IRF3 (`IRF_x3`) and the IRF1/2/7-type factors
(`IRF_x2`) bind overlapping but distinguishable sites, and separating them is
what makes the tile 13 grammar interpretable.

Two further tables control how overlaps are resolved:

- [`data/family_composites.tsv`](data/family_composites.tsv) — heterodimer
  motifs collapse to a meta-family: `AP1 + ATF1 → AP1/ATF`,
  `ELF/ELK/GABPA/ETS → ETS_mix`.
- [`data/family_precedence.tsv`](data/family_precedence.tsv) — when two families
  claim the same locus, the higher priority wins:
  `IRF_x3 (100) > IRF_x2 (90) > IRF_x1 (80) > NFKB/REL (79) > SP/KLF (78) > AP1 (70) > …`

## Inputs

| File | Description |
| --- | --- |
| `data/sequences.tsv` | isolate tile sequences (`family`, `strain`, `genome`, `tile_id`, `tile_sequence`, `tile_type`) |
| `data/ref_seqs_all.tsv` | per-tile reference and isolate sequences, for lifting hit coordinates onto a common axis |
| `data/clades.tsv` | isolate → clade assignment (`tile_id`, `Clade`) |
| `data/jaspar2024_human_core.meme` | JASPAR 2024 CORE vertebrate motifs |
| `data/TFs.tsv`, `family_precedence.tsv`, `family_composites.tsv` | TF panel and overlap-resolution rules |
| `data/activity/*.tsv` | MPRA activity and condition-comparison tables |
| `data/patients/` | patient ↔ isolate map and per-tile patient selections |

## Execution order

| Step | Script | Purpose | Writes to |
| --- | --- | --- | --- |
| 1 | `00_download_genomes.py` | *(optional)* fetch genomes and re-derive the genome-wide base composition. Already hard-coded as `FIXED_BG`, so only needed to reproduce that number. | `data/genomes/` |
| 2 | `00_PWMs.py` | filter JASPAR to the TF panel | `results/tf_panel/` |
| 3 | `01_generate_fastas.py` | one FASTA per tile from `sequences.tsv` | `results/isolates/tiles/` |
| 4 | `run.sh` → `02_motif_scans.py` | FIMO scan, family assignment, de-duplication | `results/isolates/motif_counts/` |
| 5 | `03_histogram_scores.py` | score distribution per TF (QC) | `results/isolates/figures/score_histograms/` |
| 6 | `04_piechart.py` | motif-count distribution by clade | `results/isolates/figures/clade_pies/` |
| 7 | `05_tile{6,13}_motif_pos_aligned.py` | lift hits to reference coordinates, plot positions. **Required before step 8.** | `results/isolates/figures/motif_positions/` |
| 8 | `06_tile{6,13}_motif_grammar.py` | bin sites, build per-isolate grammars | `results/isolates/motif_grammar/` |
| 9 | `07_tile{6,13}_plot_grammar_activity.py` | activity per grammar | `results/isolates/figures/grammar_activity/` |
| 10 | `08_scatter_IRF_IFNg.py` | IRF_x3 strength vs IFN-γ activity | `results/isolates/figures/irf_activity/` |
| 11 | `09_patients_variability_tile{6,13}.py` → `09_plot_…` | per-patient grammar variability (first script writes to **stdout** — redirect it) | `results/patients/figures/grammar_variability/` |
| 12 | `10_patients_activity_variation{,_jurkat,_jurkatinf}.py` | replicate variance vs activity | `results/patients/activity_variation/` |
| 13 | `10_plot_patients_activity_variation*.py` | grammar vs activity, patient isolates | `results/patients/figures/grammar_activity/` |
| — | `11_nfkb_sp.py` | QC: do SP/KLF and NFKB/REL calls overlap in tile 6? | `results/isolates/motif_counts/tile6_overlaps_*.tsv` |

```bash
python Motifs/code/01_generate_fastas.py
bash   Motifs/code/run.sh
python Motifs/code/05_tile6_motif_pos_aligned.py
python Motifs/code/06_tile6_motif_grammar.py
python Motifs/code/07_tile6_plot_grammar_activity.py
```

The patient track re-runs steps 4, 7 and 8 against the patient tiles:

```bash
python Motifs/code/05_tile6_motif_pos_aligned.py \
  --hits   Motifs/results/patients/motif_counts/tile_6.hits.tsv \
  --outdir Motifs/results/patients/figures/motif_positions/tile6
```

## How a hit becomes a call

A raw FIMO scan reports many overlapping matches per site. `02_motif_scans.py`
reduces these to one call per site, in this order:

1. **Score and significance** — keep hits with FIMO score ≥ `--min_fimo_score`
   (**10**) *and* p ≤ `--p_thresh` (**1e-4**) *and* q ≤ `--q_thresh` (**0.10**).
   The score cut is applied in addition to the p/q thresholds.
2. **Per-motif suppression** — among neighbouring matches of the same PWM, keep
   the strongest within a radius of `--nms_factor` (**0.8**) × motif length.
3. **Per-TF de-duplication** — collapse multiple PWMs for the same factor
   (`--tf_dedupe_bp 8 --tf_iou 0.4 --tf_shift_bp 2`).
4. **Composite collapse** — if two member families co-occur, replace with the
   meta-family (`AP1/ATF`, `ETS_mix`).
5. **Cross-family exclusivity** — at a shared locus keep exactly one family, by
   precedence → higher score → shorter motif → earlier start
   (`--family_dedupe_bp 10 --family_iou 0.4 --family_shift_bp 2`).

Scoring uses a **fixed HIV genome-wide background** (A 0.362054, C 0.176903,
G 0.239302, T 0.221741), overriding the background in the MEME header — base
composition in HIV is far from uniform, and using the JASPAR default would
inflate AT-rich matches.

Every hit is written to `*.hits.tsv`, kept or not: `dedup_kept` marks the
survivor and `dedup_reason` records why each other was dropped (`center`, `iou`,
`shift`, `precedence`, `q`). Nothing is silently discarded, so any call can be
audited.

## Motif grammar

`*.hits.tsv` holds coordinates in each isolate's own frame. Step 7 aligns each
isolate to the tile reference (Needleman–Wunsch) and lifts hits onto the
reference axis, writing `*.hits.aligned.tsv`. Step 8 then assigns each hit to a
fixed positional bin and records presence/absence.

**Tile 6** — four NF-κB sites and four SP/KLF sites:

| Site | Bin (bp) | | Site | Bin (bp) |
| --- | --- | --- | --- | --- |
| NFKB 1 | [75, 95) | | SP 1 | [120, 135) *(shared with NFKB 4)* |
| NFKB 2 | [95, 110) | | SP 2 | [135, 145) |
| NFKB 3 | [110, 120) | | SP 3 | [145, 155) |
| NFKB 4 | [120, 135) *(shared with SP 1)* | | SP 4 | [155, 170) |

Signature is `NFKB[1-4]|SP[1-4]`, e.g. `0111|0111`.

**Tile 13** — IRF, E2F and SP/KLF sites, with two mutually exclusive bins:

| Site | Bin (bp) |
| --- | --- |
| IRF_x2 site 1 | [10, 30) |
| IRF_x2 site 2 **or** E2F site 1 | [40, 55) |
| IRF_x2 site 3 **or** IRF_x3 site 1 | [60, 80) |
| E2F site 2 | [120, 135) |
| SP/KLF site 1 | [135, 150) |

Signature is `IRF_x2[1-3]|IRF_x3[1]|E2F[1-2]|SP/KLF[1]`, e.g. `000|1|10|0`.

The shared bins are the biologically interesting part: at [40,55) and [60,80) a
site can be read by either family, and which one an isolate presents is what the
grammar plots resolve against activity. Grammars seen in fewer than 10 isolates
are dropped (`--min-n 10`).

## Results

```
results/
├── tf_panel/                        JASPAR panel filtered to the TF list
├── isolates/
│   ├── tiles/                       per-tile FASTAs (one record per isolate)
│   ├── motif_counts/                hits + per-family counts per tile
│   ├── motif_grammar/               site presence / combination counts
│   └── figures/
│       ├── motif_positions/         positional distributions, tile6 & tile13
│       ├── grammar_activity/        activity per motif grammar
│       ├── clade_pies/              motif-count distribution by clade
│       ├── irf_activity/            IRF_x3 motif strength vs activity
│       └── score_histograms/        FIMO score distribution per TF (QC)
└── patients/
    ├── tiles/  motif_counts/  motif_grammar/     as above, patient subset
    ├── figures/
    │   ├── motif_positions/
    │   ├── grammar_activity/        jurkat/ and jurkat_ifng/ hold per-condition panels
    │   └── grammar_variability/     per-patient grammar variability
    └── activity_variation/          replicate variance vs activity
        ├── primaryT/  jurkat/  jurkat_ifng/
```

Isolates per tile: 6 → 1,932 · 9 → 3,360 · 11 → 3,335 · 13 → 1,739 ·
28 → 1,103 · 157 → 1,651.

### Reading the figures

Figures are written as both `.pdf` (vector) and `.png` (300 dpi) with the same
basename.

- **`grammar_activity/`** — suffixes record how the panel was built: `*Ordered`
  is the condition grammars are sorted by (`baseline`, `stim`, `ifng`); `3iso`
  restricts to grammars seen in ≥3 isolates; `CD4` uses primary CD4 T-cell
  measurements; `cladeVariationOnly` shows only within-clade variation.
  Companion `*_values.tsv` files hold the plotted numbers.
- **`motif_positions/`** — `*_hist.*` are midpoint distributions along the
  reference axis; `*_coverage.*` are motif-span coverage traces.
- **`activity_variation/`** — `activity_vs_variance_*` plot replicate spread
  (SD, CV, F-trend) against activity; `*_activity_variation_metrics.tsv` is the
  underlying per-oligo table.

## Notes

- Most downstream scripts filter to `dedup_kept == True` by default; pass
  `--all-hits` to include suppressed matches.
- Position analyses must use `*.hits.aligned.tsv`, not `*.hits.tsv` — indels
  between isolates otherwise shift equivalent sites into different bins.
- Tables under `activity_variation/` retain the library's positive and negative
  controls alongside the HIV oligos; see
  [Data availability](../README.md#data-availability).
- Analysis thresholds are set in [`code/run.sh`](code/run.sh) and documented in
  the [`02_motif_scans.py`](code/02_motif_scans.py) module docstring.
