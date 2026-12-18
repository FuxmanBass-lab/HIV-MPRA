# MPRA-pipeline

The MPRA processing pipeline used for this paper. It takes sequencing reads to
barcode counts, then to activity per oligo (log₂ RNA/DNA), then to condition
comparisons. The activity tables in [`../Analysis/`](../Analysis/) were
produced with this pipeline, then restricted to HIV oligos by the filter in
[`../Analysis/Preprocessing/`](../Analysis/Preprocessing/).

**You do not need to run this to reproduce the analyses.** The activity tables
are committed under `Analysis/`.

<!-- BEFORE RELEASE — delete once done:
  1. Check that the sample file names in GEO match column 1 of each acc_id.txt.
-->

## Runs

Both runs use library **OL53**. Each has its own configuration under
[`config/runs/`](config/runs/).

| Run | Samples | Produces |
| --- | --- | --- |
| [`OL53_Jurkat`](config/runs/OL53_Jurkat/) | Plasmid DNA ×5; Jurkat unstimulated (`Ctrl`), αCD3 + PMA (`JurkatStim`), TNFα (`TNF`) and IFNγ (`INFg`), 5 biological replicates each | activity per condition; TNFα, IFNγ and αCD3 + PMA vs. unstimulated comparisons |
| [`OL53_primaryT`](config/runs/OL53_primaryT/) | Plasmid DNA ×5; primary CD4⁺ T cells from 4 donors | activity in primary T cells |

Each run directory holds the three files the pipeline reads:

| File | Contents |
| --- | --- |
| `settings.sh` | paths, library and resource settings |
| `acc_id.txt` | sample FASTQ → replicate name → condition → DNA/RNA |
| `comparisons.tsv` | condition contrasts for the compare step (none for primary T cells) |

## Running a run

`pipeline.sh` and every step script read `config/settings.sh`, so copy a run's
configuration into place first:

```bash
cd MPRA-pipeline
conda env create -f env.yml                 # creates the "mpra" environment
cp config/runs/OL53_Jurkat/* config/         # or config/runs/OL53_primaryT/*
# In config/settings.sh, set SCC_PROJ and CONDA_INIT for your system
./pipeline.sh all                           # match → count → model → compare
```

`pipeline.sh` submits each step as an SGE (`qsub`) job, sized by `MEM`, `CORES`
and `RUNTIME` in `settings.sh`. [`PIPELINE.md`](PIPELINE.md) is the pipeline's
general documentation: each step, running steps individually, and every output
file.

Outputs land in `results/`:

| Step | Output |
| --- | --- |
| model | `results/03_model/out/results/<ID_OUT>_<condition>_activity.tsv` (with per-replicate activity columns) and `..._activity_meta.tsv` |
| compare | `results/04_compare/comparison_<name>.tsv` |

`<ID_OUT>` is `OL53_Jurkat` or `OL53_T`.

## Inputs

None of the inputs are committed: every file the pipeline reads is deposited in
NCBI GEO under accession
**[GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900)**,
as sample records for the reads and as supplementary files on the series record
for the library definition. Download them into the layout below before running.

> **Note for reviewers and editors.** GSE326900 is private until its scheduled
> release on **1 April 2027**. Use the secure reviewer token supplied with the
> manuscript to access it before then.

| File | Place at | Obtain from |
| --- | --- | --- |
| Sample reads, named as in column 1 of `acc_id.txt` | `data/samples/` | [GEO GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900) |
| Barcode–oligo association reads `OL53_r1.fastq.gz`, `OL53_r2.fastq.gz` | `data/library/` | GEO GSE326900 |
| `OL53_reference.fasta.gz` (1.0 MB) | `data/library/` | GEO GSE326900 |
| `tile_proj_map.tsv` (5.7 MB) | `data/library/` | GEO GSE326900 |

The per-project FASTAs (`exp.fasta.gz`, `negCtrl.fasta.gz`,
`posCtrl.fasta.gz`) are **not** inputs — the model step derives them from
`OL53_reference.fasta.gz` and `tile_proj_map.tsv` with
[`scripts/map_oligos_proj.py`](scripts/map_oligos_proj.py), writing them into
the model's input directory. `settings.sh` still defines `EXP_FASTA`,
`NEG_FASTA` and `POS_FASTA`; those variables are vestigial and nothing reads
them. Only `NEG_CTRL` and `POS_CTRL`, the group *names*, are used.

## Provenance

This directory is a snapshot of the lab's general pipeline,
[FuxmanBass-lab/MPRA](https://github.com/FuxmanBass-lab/MPRA) at commit
[`8c7194f`](https://github.com/FuxmanBass-lab/MPRA/tree/8c7194fffc1394d8cfa48ae4b18d0fb2d15531e4),
plus the local edits that were in place when these runs were made.
[`provenance/changes_from_8c7194f.patch`](provenance/changes_from_8c7194f.patch)
is the complete difference. Applying it to `8c7194f` reproduces this
directory's code exactly.

| File | Change |
| --- | --- |
| `src/03_MPRA_model/model.r` | Also writes per-replicate activity: each replicate's normalised RNA count divided by the oligo's mean normalised plasmid count. The added columns leave log₂FC and its statistics unchanged. |
| `src/03_MPRA_model/run_model.sh` | Library reference is `OL53_reference.fasta.gz`. The lab version hard-codes OL49's. |
| `src/04_MPRA_compare/compare.r` | Sample names in `comparisons.tsv` are not whitespace-trimmed. |
| `setup.sh` | Interactive prompts removed, since the configurations here are prewritten. |
| `src/01_MPRA_match/run_match.sh` | Trailing newline only. |
| `data/library/README.md`, `data/samples/README.md` | Rewritten to name this paper's OL53 files and point at GEO GSE326900, in place of the lab pipeline's generic OL49/A549 examples. Documentation only; not covered by the patch, which carries code. |

The configurations differ from those used on the cluster in these ways:
- `BASE_DIR` locates itself, and `SCC_PROJ` and `CONDA_INIT` are placeholders.
- The Jurkat run's suffix is `Jurkat`, so output files are prefixed `OL53_Jurkat_`. This changes names only.
- The Jurkat `comparisons.tsv` adds the αCD3 + PMA contrast `StimJurkat_vs_Ctrl`.
- The primary T cell `comparisons.tsv` is empty. Its original listed samples from another run, and the compare step was not run for primary T cells.

The lab pipeline has changed since `8c7194f`. Those later changes are not part of
this snapshot.

## License

MIT. See [`LICENSE`](LICENSE), carried over from the lab pipeline.
