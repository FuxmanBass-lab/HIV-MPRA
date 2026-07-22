# Entropy — sequence conservation and synonymous-leaning diversity

Conservation analyses on LANL HIV-1 whole-gene alignments, used to ask whether
the regulatory windows identified by the MPRA are more constrained than
surrounding sequence, and whether that constraint is explained by the protein
they encode.

Two questions are addressed:

1. **Per-site conservation** relative to HXB2 — nucleotide and amino-acid
   identity, and Shannon entropy, along each window.
2. **Synonymous-leaning diversity (SLD)** — how much of the codon-level
   diversity is *synonymous*, i.e. not visible to protein-level selection.
   Elevated constraint at synonymous sites is evidence for selection acting on
   the DNA itself (e.g. on a TF binding site) rather than on the protein.

This module is self-contained: it does **not** read anything from `Motifs/`.
Motif positions used for overlays come from the pre-computed
`data/env{1,2}_motifs.json`.

Run everything from the `Entropy/` directory.

## Regions analysed

Coordinates are HXB2. The `_codon` windows are expanded outward to whole codons
relative to the gene start (`--codonize`), which SLD requires.

| Window | Gene | HXB2 range | Codon frame | Protein |
| --- | --- | --- | --- | --- |
| `env1` | *env* (starts 6225) | 7432–7632 | 7431–7634 | Env aa 403–470 (68 aa) |
| `env2` | *env* (starts 6225) | 7762–7862 | 7761–7862 | Env aa 513–546 (34 aa) |
| `gag_mid` | *gag* (starts 790) | 1436–1554 | 1435–1554 | — |
| `gag_all` | *gag* (starts 790) | 790–2080 | 790–2082 | whole gene, for background |

These are also recorded in [`data/meta.tsv`](data/meta.tsv).

## Inputs

| File | Description |
| --- | --- |
| `data/HIV1_ALL_2022_env_DNA.fasta` | LANL 2022 filtered web alignment, *env*, DNA |
| `data/HIV1_ALL_2022_gag_DNA.fasta` | LANL 2022 filtered web alignment, *gag*, DNA |
| `data/env{1,2}_motifs.json` | Per-isolate motif calls within each env window, for the SLD overlays |
| `data/meta.tsv` | Window coordinates and codon frames (reference notes) |

Both alignments must contain an HXB2 / K03455 record and be a true alignment
(all records the same length). They are redistributed here for convenience; the
originals are at
[hiv.lanl.gov](https://www.hiv.lanl.gov/content/sequence/NEWALIGN/align.html).

## Execution order

### 1. Cut windows out of the whole-gene alignments

```bash
# env windows
python code/extract_hxb2_windows.py \
  --aln data/HIV1_ALL_2022_env_DNA.fasta --ref-start 6225 --codonize \
  --window env1:7432-7632 --window env2:7762-7862 \
  --outdir results/windows_env_codon

# gag: the MPRA window, and the whole gene as background
python code/extract_hxb2_windows.py \
  --aln data/HIV1_ALL_2022_gag_DNA.fasta --ref-start 790 --codonize \
  --window gag_mid:1436-1554 --outdir results/windows_gag_codon

python code/extract_hxb2_windows.py \
  --aln data/HIV1_ALL_2022_gag_DNA.fasta --ref-start 790 --codonize \
  --window gag_mid:790-2080 --outdir results/windows_gag_all_codon
```

`--ref-start` is the HXB2 coordinate of the first ungapped base of the gene in
that alignment (6225 for *env*, 790 for *gag*) — it anchors the requested window
onto alignment columns. Output filenames encode the realised codon-expanded
range, e.g. `env1_HXB2_7431_7634.aln.fasta`.

### 2. Per-site conservation vs HXB2

```bash
python code/site_conservation_vs_hxb2.py \
  --aln results/windows_env_codon/env1_HXB2_7431_7634.aln.fasta \
  --hxb2-start 7431 --env-start 6225 \
  --out results/conservation/env1.tsv \
  --plot --include-gaps --codon-track --aa-track
```

Repeat for `env2` (`--hxb2-start 7761`). `--aa-track` adds the codon→amino-acid
comparison, which needs `--env-start` so the reading frame is known.

### 3. Synonymous-leaning diversity, tested against motifs

```bash
# env windows, with motif overlays
python code/sld_vs_motifs.py \
  --aln results/windows_env_codon/env1_HXB2_7431_7634.aln.fasta \
  --hxb2-start 7431 --env-start 6225 \
  --out results/syn/env1.sld.tsv --plot-prefix results/syn_env/env1.sld \
  --motifs-json data/env1_motifs.json --motif-types SP,ETS

# gag whole gene, permutation-testing the motif region against background
python code/sld_vs_motifs.py \
  --aln results/windows_gag_all_codon/gag_mid_HXB2_790_2082.aln.fasta \
  --hxb2-start 790 --env-start 790 \
  --out results/syn_all/gag_all.sld.tsv --plot-prefix results/syn_gag_all/gag_all.sld \
  --window-test motifRegion:1486-1504 --window-test-nperm 10000
```

## Outputs

| Directory | Contents |
| --- | --- |
| `results/windows_env_codon/` | env1/env2 window alignments + HXB2 protein translations |
| `results/windows_gag_codon/` | gag MPRA-window alignment |
| `results/windows_gag_all_codon/` | whole-*gag* alignment (background for the permutation test) |
| `results/conservation/` | per-site conservation/entropy tables and plots, nucleotide and amino-acid, overall and per clade (A/B/C) |
| `results/syn/`, `results/syn_all/` | SLD tables (`*.sld.tsv`) |
| `results/syn_env/` | SLD plots for the env windows, including per-motif-family (`SLD.SP`, `SLD.ETS`, `SLD.MITF`) and per-clade panels |
| `results/syn_gag/`, `results/syn_gag_all/` | SLD plots for the gag window and whole gene, plus entropy decomposition |

### Reading the SLD outputs

For each codon, the script decomposes codon-level Shannon entropy using the fact
that the amino acid is a deterministic function of the codon:

```
H_codon = H(X)            entropy over the 64 codon states
H_aa    = H(Y),  Y = f(X) entropy over encoded amino acids
H_syn   = H(X|Y) = H_codon - H_aa
```

`H_syn` is the diversity that does **not** change the protein. Because amino
acids differ in codon degeneracy (Met has 1 codon, Leu has 6), the script
normalises against the degeneracy expected for the observed amino-acid
composition — this is what makes the values comparable across sites.
`*.entropy_decomposition.*` plots show the three terms together.

Clade-stratified panels (`*.cladeA`, `*.cladeB`, `*.cladeC`) repeat the analysis
within each major clade, so a signal is not driven by clade composition.

## Notes

- Sites with few usable (non-gap, non-ambiguous) codons are unstable; the
  scripts drop them via `--min-used` (default 50; 30 for clade-stratified
  panels).
- Permutation tests (`--window-test`, `--motif-tests-nperm`) are seeded
  (`--motif-tests-seed`, default 1), so reruns reproduce exactly.
- Some usage examples inside the script docstrings refer to an older
  `results/windows_codon/` directory. The commands above use the directory names
  the committed results actually live in.
