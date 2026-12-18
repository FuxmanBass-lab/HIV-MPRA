# Demo

A small, self-contained demonstration of the three analysis types in this
repository. It runs the **real analysis scripts** from `Analysis/` — nothing
here is a simplified reimplementation — on cut-down inputs that fit in 1.8 MB,
and then checks the results against the expected output committed alongside.

```bash
conda activate mpra-env        # see ../README.md, "Installation guide"
bash demo/run_demo.sh
```

Run it from anywhere; the script locates the repository from its own path.
Output goes to `demo/output/`, which is not tracked by git. Nothing outside
`demo/` is read or written, so the demo cannot disturb the full analyses.

- [What it runs](#what-it-runs)
- [Expected run time](#expected-run-time)
- [Expected output](#expected-output)
- [The demo data](#the-demo-data)
- [Running on your own data](#running-on-your-own-data)
- [Troubleshooting](#troubleshooting)

---

## What it runs

| # | Analysis | Scripts exercised | Demo input |
| --- | --- | --- | --- |
| 1 | **Saturation mutagenesis.** Per-variant effects on MPRA activity in the HIV-1 LTR, with empirical-Bayes shrinkage, Storey q-values and a sequence logo. | `Analysis/SatMut/code/0_` → `3_`, then `5_logos_other.py` | 570 single-nucleotide variants of HIV-1 REJO tile 6 (HXB2:250-431) in Jurkat cells |
| 2 | **Motif grammar.** Calls the core-promoter TATA box per isolate by alignment to an extended tile 6 reference, and scores it with the JASPAR TBP matrix. | `Analysis/Motifs/code/12_tile6_tata_calls.py` | 300 HIV-1 isolates, tile 6 |
| 3 | **Codon entropy and the circular-shift test.** Decomposes codon diversity into H(codon), H(a.a.) and H(codon\|a.a.) across *gag*, then tests a window for entropy depletion by circular-shift permutation. | `Analysis/Entropy/code/extract_hxb2_windows.py`, `sld_vs_motifs.py` | 300 LANL *gag* sequences including the HXB2 reference |

Together these touch every kind of computation in the paper: the MPRA activity
statistics, the alignment-based motif calls, and the permutation testing.

The two analyses that need resources not committed to this repository are **not**
part of the demo: the read-processing pipeline (`MPRA-pipeline/`) needs the
FASTQ files from GEO, and CREST (`MPRA-predictor/`) needs a GPU. Both are
documented in their own READMEs.

## Expected run time

**Under one minute**, start to finish, on a normal desktop computer.

Measured at **22-33 seconds** of wall clock across repeated runs on an Intel
Xeon Gold 6242 at 2.80 GHz running AlmaLinux 8.10, with Python 3.10.19 — the
spread is other load on a shared machine. Peak memory was **under 200 MB**, so
the demo runs comfortably on a laptop.

In the fastest run, 19 seconds of that was analysis and the rest staging files
and checking the results:

| Step | Time |
| --- | ---: |
| Saturation mutagenesis, steps 1-4 plus the logo | 9.9 s |
| TATA calls across 300 isolates | 1.2 s |
| Entropy decomposition and 10,000 permutations | 7.7 s |

Creating the conda environment is a separate, one-time cost — see
[Installation guide](../README.md#installation-guide) in the top-level README.

## Expected output

The script prints a check table at the end. A successful run ends with:

```
--- Checking output against demo/expected_output/ --------------------
  [ OK ] SatMut per-variant statistics
  [ OK ] Tile 6 TATA calls
  [ OK ] Codon entropy per position
  [ OK ] Circular-shift window test
  [ OK ] SatMut effect logo written
  [ OK ] Entropy window-test violin plot written
  [ OK ] Entropy decomposition plot written

==============================================================
Analyses finished in 0m 22s.
Output is in .../demo/output
Result: PASS
==============================================================
```

`check_output.py` compares every cell of every table: text must match exactly,
numbers to a relative tolerance of 1e-6. Rendered figures are checked for
existence only, because identical numbers can still produce byte-different
images across matplotlib and freetype versions.

### Files produced

| File under `demo/output/` | Contents |
| --- | --- |
| `SatMut/results/satmut_stats/*_Jurkat_satmut_effects_stats.tsv` | 570 variants × 29 columns: effect size, posterior mean, log2 skew, z, p and FDR |
| `SatMut/results/logos_effect/HIV-1_REJO_6_+__Jurkat.png` | Effect-size sequence logo, variants at FDR ≤ 0.1 |
| `motifs/tile6_tata_calls.tsv` | 300 isolates × 14 columns: TATA call, observed element, TBP score, alignment quality |
| `entropy/gag_demo.sld.tsv` | 431 codons × 11 columns: H(codon), H(a.a.), H(codon\|a.a.), SLD |
| `entropy/gag_demo.sld.window_test.summary.tsv` | The circular-shift test: Δ median and p per metric |
| `entropy/gag_demo.sld.*.png`, `*.pdf` | Entropy decomposition tracks, null distributions, violin summary |

### Key numbers printed along the way

Step 1 keeps all 571 saturation-mutagenesis rows, and the logo step reports:

```
FDR filter log2Skew_fdr<= 0.1: kept 268 of 570
```

Step 2 reports the TATA calls across the 300 demo isolates:

```
TATA calls:
TATA           271
no_TATA         22
not_covered      7

Median TBP score — TATA: 7.52 | no_TATA: 0.02
```

Step 3 reports the window test:

| metric | n_in | n_out | Δ median (ROI − rest) | p (one-sided) |
| --- | ---: | ---: | ---: | ---: |
| H(codon) | 7 | 423 | −0.573 | 0.025 |
| H(a.a.) | 7 | 423 | −0.081 | 0.149 |
| H(codon\|a.a.) | 7 | 423 | −0.249 | 0.062 |

## The demo data

All of it is real data drawn from the full inputs in `Analysis/`, not simulated.

| File | Size | Derived from |
| --- | ---: | --- |
| `data/satmut/OL53_run_Jurkat_activity_meta.tsv` | 104 KB | `Analysis/SatMut/data/raw/OL53_run_Jurkat_activity_meta.tsv`, rows with `project == viral_satmut` whose ID begins `HIV-1:REJO:6:` |
| `data/satmut/id_seq_map.tsv` | 124 KB | `Analysis/SatMut/data/metadata/id_seq_map.tsv`, the same oligos |
| `data/motifs/sequences.tsv` | 77 KB | `Analysis/Motifs/data/sequences.tsv`, tile 6, the first 300 isolates by accession |
| `data/motifs/ref_seqs.tsv` | 117 KB | `Analysis/Motifs/data/ref_seqs_all.tsv`, the tile 6 rows for those isolates plus one tile 9 row (needed to build the extended reference) |
| `data/motifs/TBP_MA0108.3.meme` | 510 B | `Analysis/Motifs/data/jaspar2024_human_core.meme`, the TBP matrix only |
| `data/entropy/gag_demo.fasta` | 820 KB | `Analysis/Entropy/data/HIV1_ALL_2022_gag_DNA.fasta`, the HXB2 record plus every 41st other record (300 in total) |

### How the demo numbers relate to the published ones

Two of the three demos are **exact**, which makes them a real check on an
installation rather than a smoke test:

- **Saturation mutagenesis** is byte-identical to the full run. The empirical-Bayes
  prior, the posterior and the FDR are all computed within one
  (reference oligo × cell type) group, so restricting the input to tile 6
  changes nothing about tile 6. Verified by diffing against a full-table run.
- **TATA calls** are identical to the committed
  `Analysis/Motifs/results/isolates/motif_grammar/tile6_tata_calls.tsv` for all
  300 demo isolates — each isolate is aligned independently.

- **Codon entropy** is the one that differs, and necessarily so: entropy is a
  property of the sequence set, and the demo uses 299 non-reference isolates
  where the paper uses 12,260. The values land close to the published ones
  (Δ median −0.573 / −0.081 / −0.249, against −0.578 / −0.084 / −0.250), but
  the p-values move with the smaller sample, and H(a.a.) is not significant in
  either. Reproducing the published entropy numbers needs the full alignment,
  which is committed at `Analysis/Entropy/data/`.

## Running on your own data

Each demo step is the ordinary script with its paths pointed at `demo/data/`,
so the same commands work on your own inputs — substitute your files and keep
the column names. The expected schemas are specified in
[`Analysis/README.md`](../Analysis/README.md#expected-input-schemas); the most
convenient way to start is to copy one of the files in `demo/data/` and replace
its rows.

```bash
# Saturation mutagenesis: scripts read from <module>/data/raw, so place your
# tables there, or copy SatMut/code/ beside your own data as run_demo.sh does.
python Analysis/SatMut/code/0_filter_data.py

# TATA calls on your own tile 6 sequences
python Analysis/Motifs/code/12_tile6_tata_calls.py \
  --sequences my_sequences.tsv --ref-seqs my_ref_seqs.tsv \
  --meme Analysis/Motifs/data/jaspar2024_human_core.meme \
  --outdir my_results/

# Entropy on your own alignment (must include an HXB2/K03455 record)
python Analysis/Entropy/code/extract_hxb2_windows.py \
  --aln my_alignment.fasta --ref-start 790 --codonize \
  --window my_window:1436-1554 --outdir my_results/windows
```

Full option lists are in each script's `--help` and module docstring. For the
complete execution order of every analysis in the paper, see
[`Analysis/README.md`](../Analysis/README.md#execution-order).

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'pandas'` | The environment is not active. Run `conda activate mpra-env`. |
| `Could not find conda environment: mpra-env` | The environment has not been created yet: `conda env create -f Analysis/environment.yml`. |
| The checker reports differences in the last digits | Expected on a different BLAS build or CPU; the tolerance is 1e-6 relative. Differences larger than that are a real problem — please report them. |
| `no output directory ... run demo/run_demo.sh first` | `check_output.py` was run before the demo. |
| You want to use a specific interpreter | `PYTHON=/path/to/python bash demo/run_demo.sh` |

The demo does **not** need the MEME Suite; `fimo` is only used by the full
motif-scanning step (`Analysis/Motifs/code/02_motif_scans.py`).
