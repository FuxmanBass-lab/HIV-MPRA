# HIV-MPRA

Code for the manuscript:

> **Cis-regulatory architecture shapes HIV transcription within individuals and across global viral diversity**

The repository has three parts:

| Directory | Contents | Methods section |
| --- | --- | --- |
| [`MPRA-pipeline/`](MPRA-pipeline/) | The MPRA processing pipeline as run for this paper: sequencing reads → activity per oligo → condition comparisons. It holds the two run configurations (Jurkat, and primary CD4⁺ T cells), and records exactly how this copy differs from the lab's general pipeline. | MPRA data analysis |
| [`Analysis/`](Analysis/) | The analyses behind the paper's figures and statistics: saturation mutagenesis, TF motif grammar, sequence conservation, clade- and patient-level activity, and transcription-start-site mapping. These run on the pipeline's activity tables, which are committed, so the pipeline does not need to be re-run. | Saturation mutagenesis analysis, and the motif, conservation, cohort and start-site analyses |
| [`MPRA-predictor/`](MPRA-predictor/) | CREST, the deep-learning model that predicts MPRA activity from sequence. In a git clone this is a submodule pinned to [FuxmanBass-lab/mpra-predictor](https://github.com/FuxmanBass-lab/mpra-predictor) at `c78807a`; in a zip built by `make_submission_zip.sh` its files are included directly, with the commit recorded in `MPRA-predictor/SUBMODULE_VERSION.txt`. | CREST model architecture |

Contents:

- [Getting the code](#getting-the-code)
- [System requirements](#system-requirements)
- [Installation guide](#installation-guide)
- [Demo](#demo)
- [Instructions for use](#instructions-for-use)
- [Reproducing the manuscript](#reproducing-the-manuscript)
- [Data](#data)
- [License and citation](#license-and-citation)

## Getting the code

```bash
git clone --recursive https://github.com/FuxmanBass-lab/HIV-MPRA.git
cd HIV-MPRA
```

`--recursive` also fetches `MPRA-predictor/`, which is a git submodule. GitHub's
**Download ZIP** leaves that directory empty. In a clone made without
`--recursive`, run `git submodule update --init`.

The checkout is about 640 MB — most of it the committed input tables and
results — so allow roughly 1 GB for the clone including its git history.

### Building a complete archive

A plain `zip` of a clone, and GitHub's **Download ZIP**, both ship
`MPRA-predictor/` empty, because a zip cannot carry a submodule. To build an
archive that contains everything:

```bash
bash make_submission_zip.sh
```

It writes `dist/HIV-MPRA-<version>.zip` containing the files git tracks for the
repository *and* for the submodule, verifies that CREST and the demo are
present and that `manuscript/` is not, and refuses to write anything if a check
fails. Pass `--from-worktree` to package uncommitted work, or `--output PATH`
to choose the destination.

---

## System requirements

### Operating systems

| | |
| --- | --- |
| **Tested on** | AlmaLinux 8.10 (kernel 4.18.0, x86-64) — the platform used for every result in the manuscript |
| **Expected to work on** | Any Linux distribution, and macOS (Intel or Apple silicon), via the same conda environment. No part of `Analysis/` uses a platform-specific library or a compiled extension of our own. |
| **Windows** | Not tested. Use WSL2. |

[`Analysis/environment.lock.yml`](Analysis/environment.lock.yml) is linux-64 only;
on other platforms use `environment.yml`, which pins versions and resolves
builds locally.

### Software dependencies

Everything in `Analysis/` runs in one conda environment, fully specified in
[`Analysis/environment.yml`](Analysis/environment.yml):

| Package | Version |
| --- | --- |
| python | 3.10.19 |
| pandas | 2.3.3 |
| numpy | 2.2.6 |
| scipy | 1.15.2 |
| matplotlib | 3.9.1 |
| seaborn | 0.13.2 |
| biopython | 1.86 |
| statsmodels | 0.14.6 |
| logomaker | 0.8.6 |
| mafft | 7.525 |
| requests | 2.32.3 |

conda itself: tested with **conda 25.11.1**; any version supporting
`conda env create` will do. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
is sufficient.

Three components have requirements of their own, and none is needed for the
demo or for most of the analyses:

| Component | Needs | Required for |
| --- | --- | --- |
| **MEME Suite 5.5.5** (`fimo`) | Separate environment — its `icu` dependency is not co-installable with the stack above. See [`Analysis/environment-meme.yml`](Analysis/environment-meme.yml). | The motif-scanning step only (`Analysis/Motifs/code/02_motif_scans.py --use_fimo`). Its outputs are committed, so downstream steps run without it. |
| **`MPRA-pipeline/`** | R 4.3 with DESeq2, minimap2 2.17, flash2, samtools, preseq, cromwell, Python 3.12 — see [`MPRA-pipeline/env.yml`](MPRA-pipeline/env.yml). Written for an SGE cluster (`qsub`). | Re-processing raw reads. Not needed: the activity tables it produces are committed. |
| **`MPRA-predictor/`** (CREST) | Python ≥ 3.12, PyTorch ≥ 2.8 — see [`MPRA-predictor/pyproject.toml`](MPRA-predictor/pyproject.toml). | Training or running CREST. |

### Hardware

**No non-standard hardware is required** for `Analysis/` or for the demo. Every
analysis is ordinary CPU work on a few hundred MB of data.

| | |
| --- | --- |
| **Measured peak memory** | 298 MB — the highest seen across the saturation-mutagenesis chain, the full-scale *gag* entropy analysis, the motif-grammar and TATA steps, and the cohort summaries, i.e. every analysis that reads one of the large inputs. 2 GB of RAM is ample. |
| **Disk** | ~1 GB for the clone, plus ~1.6 GB for the conda environment. |
| **CPU** | Any x86-64 or Apple-silicon processor. The timings quoted below were measured on an Intel Xeon Gold 6242 at 2.80 GHz. |
| **GPU** | Optional, and **only** for CREST (`MPRA-predictor/`), which uses CUDA when `torch.cuda.is_available()` and falls back to CPU otherwise. Nothing in `Analysis/` uses a GPU. |

---

## Installation guide

### Instructions

```bash
conda env create -f Analysis/environment.yml
conda activate mpra-env
```

That is the whole installation — the analysis code is run as scripts and is not
itself installed as a package.

To pin every transitive dependency to an exact version *and* build string
(linux-64 only):

```bash
conda env create -f Analysis/environment.lock.yml
```

For the optional components, see [`Analysis/README.md`](Analysis/README.md#meme-suite--fimo)
(MEME Suite), [`MPRA-pipeline/README.md`](MPRA-pipeline/README.md) and
[`MPRA-predictor/README.md`](MPRA-predictor/README.md).

### Typical install time

**About 5 minutes** on a normal desktop computer.

Measured at **307 seconds** on the machine described above, with the conda
package cache already populated. A first-time install on a fresh machine also
downloads the packages; allow extra time for that, depending on your
connection. The resulting environment occupies 1.6 GB.

### Verifying the installation

Run the demo — it exits non-zero if any result is wrong:

```bash
bash demo/run_demo.sh
```

This has been verified to pass in an environment created from
`Analysis/environment.yml` alone.

---

## Demo

[`demo/`](demo/) runs the real analysis scripts on small inputs (1.8 MB in
total) and checks the results against expected output committed beside them.

```bash
conda activate mpra-env
bash demo/run_demo.sh
```

| | |
| --- | --- |
| **What it does** | Three analyses: saturation mutagenesis of HIV-1 REJO tile 6 (570 variants) with sequence logo; TATA-box calls across 300 HIV-1 isolates; codon-entropy decomposition and a 10,000-permutation circular-shift test across *gag* (300 sequences). |
| **Expected output** | A `PASS` line, after seven `[ OK ]` checks. Tables, figures and the key numbers to expect are listed in [`demo/README.md`](demo/README.md#expected-output). Output is written to `demo/output/`. |
| **Expected run time** | **Under one minute** — measured at 22-33 seconds across repeated runs on the machine described above. |

Two of the three demos reproduce the full-scale results exactly, so the demo is
a real check on an installation and not only a smoke test; see
[`demo/README.md`](demo/README.md#how-the-demo-numbers-relate-to-the-published-ones).

---

## Instructions for use

### Running on your own data

Each analysis is a standalone script that takes its inputs as command-line
arguments or reads them from its module's `data/` directory. To run on your own
data, match the expected column schema and point the scripts at your files:

1. **Check the input schema.** Every input format is specified in
   [`Analysis/README.md`](Analysis/README.md#expected-input-schemas) — the
   activity tables, isolate sequences, clade assignments, the TF panel and the
   alignments. [`Analysis/SatMut/data/README.md`](Analysis/SatMut/data/README.md)
   additionally specifies the oligo `ID` mutation grammar.
2. **Start from a demo file.** The files in [`demo/data/`](demo/data/) are small,
   real examples of each format; copying one and replacing its rows is the
   quickest way to get the columns right.
3. **Point the scripts at your inputs.** Worked examples for each of the three
   analysis types are in
   [`demo/README.md`](demo/README.md#running-on-your-own-data). Every script
   documents its full option list under `--help` and in its module docstring.

Scripts run from any working directory: default paths are anchored to the
module root, while paths you pass explicitly resolve against the current
directory. See [Working directories](Analysis/README.md#working-directories).

### What each analysis computes

The methods are described in full in the manuscript — see
[Where the methods are described](#where-the-methods-are-described) below — and
each module README explains its own algorithms, parameters and output format:

| | |
| --- | --- |
| [`Analysis/SatMut/README.md`](Analysis/SatMut/README.md) | the empirical-Bayes statistics, output naming, reading the logos |
| [`Analysis/Motifs/README.md`](Analysis/Motifs/README.md) | TF panel, how a scan hit becomes a call, the grammar bins, the TATA box |
| [`Analysis/Entropy/README.md`](Analysis/Entropy/README.md) | regions analysed, the SLD entropy decomposition |
| [`Analysis/Cohort/README.md`](Analysis/Cohort/README.md) | the clade and per-participant summaries |
| [`Analysis/Preprocessing/README.md`](Analysis/Preprocessing/README.md) | pipeline output → the committed tables |

---

## Reproducing the manuscript

Every figure and statistic in the paper can be regenerated from the committed
inputs, without re-running the read-processing pipeline.

| To | Read |
| --- | --- |
| reproduce a figure or statistic | [`Analysis/README.md`](Analysis/README.md) — execution order, module by module |
| check the exact parameters used | [`Analysis/README.md`](Analysis/README.md#analysis-parameters) |
| re-process the sequencing reads | [`MPRA-pipeline/README.md`](MPRA-pipeline/README.md) |
| see how pipeline output becomes the analysis inputs | [`Analysis/Preprocessing/README.md`](Analysis/Preprocessing/README.md) |
| train or run CREST | [`MPRA-predictor/README.md`](MPRA-predictor/README.md) |

The four analysis modules are independent of one another and can be run in any
order. Within a module, the step order is given in
[`Analysis/README.md`](Analysis/README.md#execution-order).

**Run time at full scale.** Most steps finish in well under a minute: the
complete saturation-mutagenesis chain over all six activity tables took 47
seconds, and the *gag* entropy decomposition — 10,000 permutations over 12,261
sequences — took 28 seconds. Two steps are slower and worth planning for:

| Step | Measured | Note |
| --- | --- | --- |
| `Cohort/code/02_obtain_PWH_isolates.py` | 4 min 33 s | The slowest step measured, and the one that sets the 298 MB memory figure above. |
| `Motifs/code/02_motif_scans.py` | not timed | Calls FIMO over every isolate tile. Its outputs are committed, so it need not be re-run. |

### Where the methods are described

The manuscript's **Methods** section gives the complete, detailed description of
what the code does — the MPRA processing and activity model, the saturation-
mutagenesis statistics, motif scanning and grammar assignment, the entropy
decomposition and permutation test, and the CREST architecture. Each table in
[the repository structure](#hiv-mpra) above names the Methods subsection that
corresponds to it, and each module README restates the algorithm it implements.

---

## Data

The sequencing is deposited in NCBI GEO under two accessions:

| Accession | Holds |
| --- | --- |
| [GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900) | The MPRA reads and processed activity tables, and the OL53 library definition the pipeline needs (reference FASTA, barcode–oligo association reads, oligo→project map) |
| [GSE361099](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE361099) | The 5′ (TSO) and 3′ libraries behind the transcription-start-site analysis in `Analysis/TSS/` |

Almost nothing in GEO is needed to reproduce the figures — the inputs the
analyses read are committed here; see
[Data availability](Analysis/README.md#data-availability). GEO is required only
to re-run the read-processing pipeline
([`MPRA-pipeline/README.md`](MPRA-pipeline/README.md#inputs)) or the read-level
steps of the start-site analysis ([`Analysis/TSS/README.md`](Analysis/TSS/README.md#inputs));
the TSS figures redraw from committed tables.

One input comes from neither accession: the full isolate genomes used to
re-derive the motif-scan background, fetched from NCBI by
`Analysis/Motifs/code/00_download_genomes.py`. The background is hard-coded in
the scanner, so that step is optional.

## License and citation

Released under the [MIT License](LICENSE), an
[OSI-approved](https://opensource.org/licenses/MIT) licence.
`MPRA-pipeline/` carries the lab pipeline's MIT license, and `MPRA-predictor/`
carries its own (also MIT).

Source code repository: <https://github.com/FuxmanBass-lab/HIV-MPRA>

<!-- On release: add the Zenodo DOI for this repository here. -->
