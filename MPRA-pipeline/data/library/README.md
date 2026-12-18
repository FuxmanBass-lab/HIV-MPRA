## Put the MPRA library files here

All of them are deposited in NCBI GEO under accession
[GSE326900](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE326900) —
the association reads as sample records, the library definition as
supplementary files on the series record. Both runs in this repository use
library **OL53**.

| File | Size | What it is |
| --- | ---: | --- |
| `OL53_r1.fastq.gz`, `OL53_r2.fastq.gz` | — | Barcode–oligo association reads |
| `OL53_reference.fasta.gz` | 1.0 MB | Oligo reference sequences. Already collapsed: oligos with identical sequence share one record under a composite `(A;B;…)` header (7,375 of 72,827 records). `Analysis/TSS/` reads this same file, uncompressed. |
| `tile_proj_map.tsv` | 5.7 MB | Oligo → project assignment |

That is the whole library. The per-project FASTAs (`exp.fasta.gz`,
`negCtrl.fasta.gz`, `posCtrl.fasta.gz`) do **not** belong here: the model step
derives them from the two files above using
[`scripts/map_oligos_proj.py`](../../scripts/map_oligos_proj.py) and writes them
into its own input directory.

GSE326900 is private until **1 April 2027**; reviewers and editors should use
the secure token supplied with the manuscript.
