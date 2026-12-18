# TSS analysis of HIV MPRA

Mapping of the 5′ ends of MPRA reporter transcripts by template-switching (TSO)
sequencing, to ask whether transcription of a tested HIV element starts inside the
200-nt element (at its own start site) or at the minimal promoter of the vector. The
module reads the 5′ and 3′ TSO libraries of the OL53 run, maps every 5′ end to an oligo
position or to the constant vector region, removes PCR duplicates by UMI,
and summarises the result per tile and for the whole plasmid.

This module is independent of `SatMut/`, `Motifs/`, `Entropy/` and `Cohort/`. It starts
from sequencing reads; the committed tables in `results/` are enough to redraw every
figure without them.


## Scripts

| | Script | Produces |
| --- | --- | --- |
| 0 | `00_tile_coordinates.py` | Genome coordinate (HXB2 for HIV-1, ROD for HIV-2) of every position of the 15 reference tiles, by local alignment. → `results/tile_position_map.csv`, `results/tile_reference_sequences.tsv` |
| 1 | `01_map_5p_ends.py` | 5′-end tables per replicate: oligo position (or constant-vector position) × two counts: all reads and distinct UMIs. → `work/mapping/tss_oligo_<rep>.tsv.gz`, `tss_vector_<rep>.tsv`, `summary_5p_<rep>.txt` |
| 2 | `02_count_3p_barcodes.py` | Transcripts per oligo from the 3′ libraries (TSO 3′ denominator), and the manuscript count table summed per oligo (Jurkat RNA, plasmid DNA). → `work/mapping/oligo_counts_<rep>.tsv`, `count_by_oligo.tsv.gz` |
| 3 | `03_tile_tables.py` | Per-tile 5′-end tables, rates, background, vector budget, GGG control, plasmid profile — for both counting rules. → `results/*.csv` |
| 4 | `04_figures.py` | TSS maps of the two U3 tiles and the whole-plasmid map, one set per counting rule. → `results/figures/` |
| 5 | `05_isolate_panel_window.py` | Pooled 5′-end statistic of the HIV-1 U3 variant panel in the native start window. → `results/isolate_panel/` |
| — | `run.sh` | Runs 0–5 from environment variables (no machine-specific paths). |

```bash
python TSS/code/00_tile_coordinates.py --library-fasta OL53_collapsed.fa
python TSS/code/01_map_5p_ends.py --library-fasta OL53_collapsed.fa \
    --fastq rep1=<R2.fastq.gz> --fastq rep2=<R2.fastq.gz> --fastq rep3=<R2.fastq.gz>
python TSS/code/02_count_3p_barcodes.py --dictionary <barcode dictionary> \
    --fastq rep1=<R1.fastq.gz> --fastq rep2=<R1.fastq.gz> --fastq rep3=<R1.fastq.gz> --count-file OL53.count
python TSS/code/03_tile_tables.py --library-fasta OL53_collapsed.fa --attributes OL53.attributes
python TSS/code/04_figures.py            # reads only the committed tables in results/
python TSS/code/05_isolate_panel_window.py --library-fasta OL53_collapsed.fa --attributes OL53.attributes
```

Commands are written relative to `Analysis/`; every script runs from any working
directory (defaults are anchored to the module root). Steps 0–2 and 5 need the raw
inputs; step 4 needs only `results/`. Every script runs in a single process: no
multiprocessing and no external decompressor, so it also runs on a laptop. Step 1 takes
about 3 minutes for the ~25 M reads of the three 5′ libraries (< 1 GB of memory) and step 2
about 11 minutes for the ~180 M reads of the three 3′ libraries plus the count file (timings
on one core of a cluster node). `--max-reads N` uses only the first N reads of each FASTQ
for a smoke test; `run.sh` passes it on as `MAX_READS`.

## Method in brief

**A 5′ end.** A template-switched read (Read 2) is `[5-nt UMI][G-run][templated 5′ end]`:
the TSO ends in `…TTCCGATCT` + NNNNN (UMI) + GGG. Reads are kept only if `read[5]` and
`read[6]` (0-based; the UMI is `read[0:5]`) are both G. The templated sequence starts after
the G-run and must contain an exact 25-mer of the library (tried at offsets 0, 3, …, 45)
and agree with the reference over its first 12 bases (≤ 2 mismatches). The 25-mer places
the read on an oligo or on the constant vector region; a 25-mer shared by several oligos
is assigned to the one listed first in the library file, so 5′ ends cannot be attributed
to individual isolates that share sequence — only pooled statements are supported.

**The start base.** A transcript that itself starts with G merges into the TSO's G-run, so
the called start is the first non-G templated base: for a start inside `GGG` the exact +1
cannot be resolved, only a window. Position is reported as the 0-based oligo position
from the oligo 5′ end (transcript direction); the plasmid coordinate of an oligo position
is `2144 − (L − pos)` and of a vector position `2144 + const_pos` (pGL4.23:MPRAv3:gfp).

**Counting rules.** Reads are not discarded; two counts are written per position, and every table
and figure is made for both:

| Rule (`rule` column) | Count column | A 5′ end is one … |
| --- | --- | --- |
| `all_reads` | `n` | placed read (no duplicate removal) |
| `umi_only` | `n_umi` | distinct (replicate, oligo, position, UMI) |

Reads with the same UMI at the same position are PCR duplicates and are counted once, so
`umi_only` is closest to a molecule count. Replicates are counted separately and summed.

**Denominators and background.** Rates are 5′ ends per 10,000 transcripts, with the
transcripts of a tile taken from the 3′ libraries (`tso3p`) or from the Jurkat MPRA RNA
counts (`jurkat`). The background is the pooled ratio over negative-control oligos with
≥ 2,000 transcripts in the denominator, zero-end oligos kept.

**GGG control.** For every HIV saturation-mutagenesis tile containing a GGG, the share of
the tile's 5′ ends that start at a GGG is compared with the share of positions that start
a GGG; an enrichment well below 1 shows that 5′ ends are not generically produced at GGG.

**Isolate panel (script 5).** For natural isolates of the HIV-1 U3 tile
(`HIV-1:REJO:9:+_Modified_<accession>`) the R-region start is located in each sequence as the
best match (≤ 4 mismatches) of the first 19 nt of R, `GGGTCTCTCTGGTTAGACC` (HXB2 454–472);
j is the first base of the match. 5′ ends are tallied by position relative to j. Three
windows are reported: A = j−5…j+2, B = j−4…j+3 (−5…+2 around the annotated +1, HXB2 455),
C = j−3…j+3 (HXB2 451–457 in the reference tile, the window of the tile-level statement).
The manuscript uses the `umi_only` rule and window C.

## Inputs

None of the raw inputs are committed. The TSO sequencing is deposited in NCBI
GEO under its own accession,
**[GSE361099](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE361099)** —
separate from [GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900),
which holds the MPRA reads and activity tables. The remaining inputs are
produced by [`MPRA-pipeline/`](../../MPRA-pipeline/) when the OL53 run is
processed.

`OL53_collapsed.fa` is the pipeline's own library reference with no further
preparation — `gunzip -c OL53_reference.fasta.gz > OL53_collapsed.fa`.

| Input | Used by | Obtain from |
| --- | --- | --- |
| 5′ (TSO) libraries, Read 2, 3 replicates | 01 | GEO GSE361099 |
| 3′ libraries, Read 1, 3 replicates | 02 | GEO GSE361099 |
| Collapsed OL53 library `OL53_collapsed.fa` (headers `(A;B;…)` for identical oligos) | 00, 01, 03, 05 | The pipeline's library reference, `OL53_reference.fasta.gz` (GEO GSE326900), uncompressed. It is already collapsed: 7,375 of its 72,827 records carry a composite header. |
| `OL53.attributes` (`ID`, `project`, `sat_ref_parent`, …) | 03, 05 | `MPRA-pipeline/` model step, written by `scripts/make_attributes_oligo.py` (see `src/03_MPRA_model/run_model.sh`) |
| Barcode dictionary (MPRAmatch output: barcode, oligo) | 02 | `MPRA-pipeline/` match step (`src/01_MPRA_match/`) |
| `OL53.count` (MPRAcount output) | 02 | `MPRA-pipeline/` count step (`src/02_MPRA_count/`) |

Committed small inputs: `data/tiles.tsv` (the 15 tiles and their genome reference),
`data/reference/K03455.1.fasta` (HIV-1 HXB2) and `data/reference/M15390.1.fasta` (HIV-2 ROD),
both from NCBI.

## Outputs

`results/` is committed for browsing; scripts 0, 3, 4 and 5 regenerate it. Only HIV tiles
and library-wide aggregates are written — no per-oligo table of the other viruses in the
library (compare `Preprocessing/README.md`). The per-oligo mapping output of the whole
library stays in `work/` (git-ignored).

| File | Contents |
| --- | --- |
| `tile_position_map.csv`, `tile_reference_sequences.tsv` | genome coordinate and base of every tile position |
| `tss_positions_hiv_tiles.csv` | 5′ ends per tile position under the two rules, with genome coordinate |
| `tile_initiation_rates_by_rule.csv` | per tile and rule: in-tile 5′ ends, rate per 10k transcripts, fold over background, dominant position |
| `vector_5p_ends.csv`, `vector_5p_budget_by_rule.csv` | 5′ ends in the constant vector region, and the share of all placed 5′ ends per plasmid feature |
| `plasmid_5p_profile.csv` | 5′ ends per plasmid coordinate 1944–2343, per rule |
| `ggg_control_by_rule.csv` | GGG enrichment per HIV saturation-mutagenesis tile |
| `mapping_summary_by_replicate.csv` | reads, TSO-positive reads, placed reads and distinct placed UMIs per replicate |
| `isolate_panel/` | summary (rule × population × replicate × window), per-sequence table, start-relative profile |
| `figures/` | `fig_tss_map_<rule>` and `fig_plasmid_5p_map_<rule>` (PNG and PDF; each title names its rule) |

Headline values (rule `umi_only`; all values in the committed tables): HIV-1 U3 tile
(REJO:9) 14,708 distinct 5′-end UMIs, 94.1% in HXB2 451–457; HIV-2 U3 tile (ROD:188)
11,879, 71.8% in ROD 9495–9499; 81.4% of 175,118 placed 5′-end UMIs start inside the tested
oligo and 1.2% within ±10 nt of the minimal-promoter +1 (annotated at plasmid position 2273).
HIV-1 U3 variant panel, window C: 4,336 isolates with an identifiable R-region start
(451 distinct sequences carry 5′ ends), 88.0% of 11,227 pooled UMIs in the window.

## Environment

The module uses the shared environment of `Analysis/` (`mpra-env`: numpy, pandas,
matplotlib, biopython). Scripts 1 and 2 need only the Python standard library; biopython
is needed only by script 0. Nothing else is needed.

## Provenance

`01_map_5p_ends.py` and `02_count_3p_barcodes.py` are plain-Python reimplementations of the lab's
original TSO mapping script (single process, standard library only). Only two counts are kept,
all reads and distinct UMIs. They were checked against the scripts of the analysis run that
preceded this module, on the complete data: for the three 5′ libraries (24.6 M reads) the columns
`oligo`, `pos`, `n`, `n_umi` of `tss_oligo`, `tss_vector` and the read counts of the summary are
identical to the earlier output, and for the three 3′ libraries (180 M reads) the per-oligo counts
and `count_by_oligo.tsv.gz` are identical to the earlier files. `03_tile_tables.py` and
`05_isolate_panel_window.py` give tables identical to the earlier ones for both rules (tile rates,
background, vector budget, GGG control, position tables, isolate panel), `04_figures.py` reproduces the figures, and `00_tile_coordinates.py` reproduces
`tile_position_map.csv`. The figure comparison was byte-for-byte on the
environment used for that check; on a different matplotlib or freetype the
PNGs differ slightly in canvas size while the plotted data are unchanged. These values
are also the headline values quoted above.
