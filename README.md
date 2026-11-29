# HIV-MPRA

Code for the manuscript:

> **Cis-regulatory architecture shapes HIV transcription within individuals and across global viral diversity**

The repository has three parts:

| Directory | Contents | Methods section |
| --- | --- | --- |
| [`MPRA-pipeline/`](MPRA-pipeline/) | The MPRA processing pipeline as run for this paper: sequencing reads → activity per oligo → condition comparisons. It holds the two run configurations (Jurkat, and primary CD4⁺ T cells), and records exactly how this copy differs from the lab's general pipeline. | MPRA data analysis |
| [`Analysis/`](Analysis/) | The analyses behind the paper's figures and statistics: saturation mutagenesis, TF motif grammar, sequence conservation, and clade- and patient-level activity. These run on the pipeline's activity tables, which are committed, so the pipeline does not need to be re-run. | Saturation mutagenesis analysis, and the motif, conservation and cohort analyses |
| [`MPRA-predictor/`](MPRA-predictor/) | CREST, the deep-learning model that predicts MPRA activity from sequence. Git submodule pinned to [FuxmanBass-lab/mpra-predictor](https://github.com/FuxmanBass-lab/mpra-predictor) at `c78807a`. | CREST model architecture |

## Getting the code

```bash
git clone --recursive https://github.com/FuxmanBass-lab/HIV-MPRA.git
```

`--recursive` also fetches `MPRA-predictor/`, which is a git submodule. GitHub's
**Download ZIP** leaves that directory empty. In a clone made without
`--recursive`, run `git submodule update --init`.

## Where to start

| To | Read |
| --- | --- |
| reproduce a figure or statistic | [`Analysis/README.md`](Analysis/README.md) |
| re-process the sequencing reads | [`MPRA-pipeline/README.md`](MPRA-pipeline/README.md) |
| see how pipeline output becomes the analysis inputs | [`Analysis/Preprocessing/README.md`](Analysis/Preprocessing/README.md) |
| train or run CREST | [`MPRA-predictor/README.md`](MPRA-predictor/README.md) |

## Data

Raw reads and processed activity tables are deposited in NCBI GEO under
accession [GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900).
That record is private until 1 April 2027; reviewers can use the token supplied
with the manuscript. The inputs the analyses need are committed in this
repository; see [Data availability](Analysis/README.md#data-availability).

## License

Released under the [MIT License](LICENSE). `MPRA-pipeline/` carries the lab
pipeline's MIT license, and `MPRA-predictor/` carries its own (also MIT).

<!-- On release: add the Zenodo DOI for this repository here. -->
