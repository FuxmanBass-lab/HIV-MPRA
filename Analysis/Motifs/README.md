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
| 14 | `12_tile6_tata_calls.py` | call the tile 6 core-promoter TATA box per isolate | `results/isolates/motif_grammar/tile6_tata_calls.tsv` |
| 15 | `13_tile6_tata_grammar_activity.py` | TATA vs TATA-less activity **within** each grammar | `results/isolates/tata_activity/` |
| 16 | `14_tile6_tata_focus.py` | the same contrast inside one clade **and** one grammar | `results/isolates/tata_activity/focus/` |
| — | `11_nfkb_sp.py` | QC: do SP/KLF and NFKB/REL calls overlap in tile 6? | `results/isolates/motif_counts/tile6_overlaps_*.tsv` |

```bash
python Motifs/code/01_generate_fastas.py
bash   Motifs/code/run.sh
python Motifs/code/05_tile6_motif_pos_aligned.py
python Motifs/code/06_tile6_motif_grammar.py
python Motifs/code/07_tile6_plot_grammar_activity.py
python Motifs/code/12_tile6_tata_calls.py
python Motifs/code/13_tile6_tata_grammar_activity.py
python Motifs/code/14_tile6_tata_focus.py            # defaults: clade B, 0011|0111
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

## Tile 6 TATA box

Tile 6 also contains the core promoter, so the grammar above describes only the
enhancer half of the element. `12_tile6_tata_calls.py` adds the TATA box, and
`13_tile6_tata_grammar_activity.py` compares activity between TATA-containing
and TATA-less isolates **within** each grammar — holding the NFKB/SP
architecture fixed rather than confounding it with the core promoter.

The TF panel has no TBP motif, and a free PWM scan would be the wrong tool: the
HIV TATA box is one positionally fixed element with AT-rich decoys elsewhere in
the tile, and MA0108's `TATAAAA` consensus prefers a frame one base off HIV's
`TATAAG`. So the element is read off an alignment instead. The tile 6 reference
stops at `...GCTGCATATAA`, leaving nothing downstream to anchor against, so it is
extended 3' with the overlapping tile 9 reference; positions 0–190 are unchanged,
keeping the axis interchangeable with `*.hits.aligned.tsv` and the grammar bins.
Each isolate is aligned to it (Needleman–Wunsch, free end gaps) and the bases
landing on reference [180, 196) — `GCTGCATATAAGCAGC` — are read out.

| Call | Meaning | n |
| --- | --- | --- |
| `TATA` | window contains the canonical `TATAA` | 1,604 |
| `no_TATA` | element covered but disrupted | 305 |
| `not_covered` | tile stops 3' of the element | 22 |
| `ambiguous` | window aligns poorly, element not scorable | 1 |

Only `TATA` and `no_TATA` enter the comparison. The call is made on the window
rather than a fixed offset so a 1 bp indel in the flanks cannot shift the element
out of frame; `tbp_score` is the JASPAR TBP matrix (`MA0108.3`, trimmed to the 5
core positions) anchored on the element under the same fixed HIV background used
by the scans — 7.5 for `TATAA`, ~0 for the disrupted form.

The disruption is almost entirely one substitution, `TATAA → TAAAA` (303 of 305),
**and it is largely a lineage marker**: 244 of 305 TATA-less isolates are CRF01_AE
or a CRF01-containing recombinant. Read the outputs accordingly — the tables
report clade composition per group, a clade-adjusted model, and a repeat of every
test with the CRF01 lineage removed.

`14_tile6_tata_focus.py` removes the confounder outright by fixing the clade
*and* the grammar and comparing only inside that cell. Its defaults are clade B
and `0011|0111`, the cell holding the most TATA-less isolates outside the CRF01
lineage; `--clade` and `--signature` pick another. Two things it handles that the
panel-wide analysis does not:

- **Duplicate oligos.** Isolates sharing a byte-identical tile sequence share one
  oligo, and the activity table repeats its value under each accession — 217
  clade B / `0011|0111` TATA isolates are only 118 distinct sequences. Counting
  them separately inflates n. The default collapses to unique sequences
  (`--no-dedupe-sequences` to switch back); both countings are always written to
  the stats table.
- **What to read.** At n=8 vs 118 the p-value carries little; the reported
  Hodges–Lehmann shift and its bootstrap CI say which effect sizes remain
  compatible with the data. The permutation test uses the HL shift rather than
  the difference in medians, so the estimate, the interval and the p-value all
  describe the same quantity — a median-based permutation null is far tighter
  than the group's own spread at this size and can disagree with both.

## Results

```
results/
├── tf_panel/                        JASPAR panel filtered to the TF list
├── isolates/
│   ├── tiles/                       per-tile FASTAs (one record per isolate)
│   ├── motif_counts/                hits + per-family counts per tile
│   ├── motif_grammar/               site presence / combination counts,
│   │                                  plus tile6_tata_calls.tsv
│   ├── tata_activity/               TATA vs TATA-less activity, tile 6
│   │   ├── figures/
│   │   └── focus/                   one clade x one grammar, + figures/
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
- **`tata_activity/`** — four conditions per figure: Jurkat baseline, PMA+αCD3 Δ,
  TNF Δ, primary CD4 T baseline.
  `tile6_tata_by_grammar_activity` pairs a TATA and a TATA-less violin per
  grammar (`*` marks BH q, `Δ` the median difference), with a clade pie for each
  of the two groups on every row — read those first, they show how much of any
  row's contrast is lineage;
  `tile6_tata_effect_summary` is the one to read first — the same effect under
  three adjustments, showing how much survives once lineage is accounted for;
  `tile6_tata_lineage_split` shows the contrast inside and outside the CRF01
  lineage for the best-powered grammar; `tile6_tata_effect_forest` and
  `tile6_tata_marginal_activity` are the per-grammar shifts and the unstratified
  view. The tables are `tile6_tata_isolates.tsv` (per isolate),
  `tile6_tata_by_grammar.tsv` (`subset` = `all` or `non_CRF01`),
  `tile6_tata_overall.tsv`, `tile6_tata_clade_composition.tsv` and
  `tile6_tata_clade_by_grammar.tsv` (the numbers behind the pies).

  The pies use the palette of `grammar_activity/` for the pure subtypes, but
  split the recombinants that `07_tile6_plot_grammar_activity.py` sends to a
  single grey `Other`: `CRF01-rec` (CRF01-containing recombinants that are not
  CRF01_AE itself), `BC-rec` (the BC family) and `Unknown` are separate
  categories here. Lumping them would hide the distinction the analysis turns on;
  the same finer grouping is what the clade-adjusted model in
  `tile6_tata_overall.tsv` adjusts on.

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
