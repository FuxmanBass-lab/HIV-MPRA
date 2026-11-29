# Preprocessing: pipeline output → analysis inputs

This directory records how the activity tables the analysis modules read
(`SatMut/data/raw/`, `Motifs/data/activity/`) are derived from the output of the
MPRA pipeline in [`../../MPRA-pipeline/`](../../MPRA-pipeline/).

**You do not need to run anything here to reproduce the analyses.** The tables
are committed.

```
FASTQ (GEO GSE326900)
  │   MPRA-pipeline/            match → count → model → compare
  ▼
activity and comparison tables, every virus in the OL53 library (121,598 oligos)
  │   code/restrict_to_hiv.py   keep HIV-1 / HIV-2 oligos + library controls
  ▼
SatMut/data/raw/*.tsv, Motifs/data/activity/*.tsv   (68,064 oligos)
```

## `code/restrict_to_hiv.py`

OL53 was a shared, multi-virus library design. The tables published here are
restricted to HIV-1 and HIV-2 oligos plus the library's positive and negative
controls. Rows for the other viruses in the library (papillomavirus,
herpesvirus, polyomavirus, adenovirus, HTLV) belong to separate studies.
[`code/restrict_to_hiv.py`](code/restrict_to_hiv.py) is the exact filter
applied.

Every statistic in the analyses is computed per tile, so removing non-HIV rows
does not change any HIV result: SatMut steps 0–3 give identical HIV rows on the
full and the restricted tables. Running the script on the committed tables
changes nothing; every file is reported unchanged.

```bash
python Preprocessing/code/restrict_to_hiv.py            # dry run: reports, changes nothing
python Preprocessing/code/restrict_to_hiv.py --apply    # rewrite in place
```

To go from fresh pipeline output, copy the model and compare tables into
`SatMut/data/raw/` and `Motifs/data/activity/`, then run with `--apply`. Originals are moved to a sibling `_unfiltered/`
directory (git-ignored), never deleted.
