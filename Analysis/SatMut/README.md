# SatMut — saturation mutagenesis of HIV regulatory elements

Every single-nucleotide substitution across the tiles of interest was
synthesised alongside its unmutated reference and measured by MPRA. This module
turns those measurements into per-position mutational effects and sequence
logos.

The chain is: raw activity table → mutation parsed out of the oligo ID → effect
relative to the tile's own reference (`Δ` and `log2Skew`) → empirical-Bayes
shrinkage and Storey q-values → logo figures.

## Inputs

Place data as described in [`data/README.md`](data/README.md), which specifies
the required columns and the `ID` mutation grammar. In short:

- `data/raw/*.tsv[.gz]` — MPRA activity tables, one per cell type / condition
- `data/metadata/id_seq_map.tsv` — oligo ID → designed sequence

Mutations are encoded in the final `:m…` segment of the oligo ID:
`…:m0` is the reference oligo, `…:mA192G` is `A`→`G` at 1-based position 192.
**Every mutant must have a matching `:m0` row** sharing the same prefix — that
row supplies the reference activity and anchors the per-tile prior.

## Execution order

All steps resolve their default paths from the script's own location, so they
run from any working directory. Full commands are in
[`code/pipeline.txt`](code/pipeline.txt).

| Step | Script | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `0_filter_data.py` | `data/raw/` | `data/filtered/` |
| 2 | `1_infer_mutation.py` | `data/filtered/`, `data/metadata/id_seq_map.tsv` | `data/complete/` |
| 3 | `2_delta_activity.py` | `data/complete/` | `results/delta_activity/` |
| 4 | `3_satmut_stats.py` | `results/delta_activity/`, `data/complete/` | `results/satmut_stats/` |
| 5 | `4_logos_lolipop.py` | `results/satmut_stats/` | `results/logos_lolipop_*/` |
| 6 | `5_logos_other.py` | `results/satmut_stats/` | `results/logos_effect/`, `results/logos_ic/` |

```bash
python SatMut/code/0_filter_data.py
python SatMut/code/1_infer_mutation.py
python SatMut/code/2_delta_activity.py
python SatMut/code/3_satmut_stats.py
# then the logo commands — see "Output file naming" below
```

**Step 1** keeps only rows with `project == viral_satmut` whose ID ends in a
`:m…` segment; library controls and other sub-libraries are dropped here and
never reach the statistics. **Step 3** computes, per mutant,
`delta_activity = mut_activity − ref_activity` against its own `:m0` row.

## What step 4 computes

Effect sizes for single mutants are noisy, so each is shrunk toward a prior
estimated from the distribution of *all* mutants of the same tile:

- **Prior** — mean and variance of `log2FoldChange` within a tile, computed on
  a trimmed set (inter-quartile for `prior_mu`/`prior_sigmasq`, 5–95% for the
  `_full` variants) so that a few strong effects do not inflate it.
- **Posterior** — precision-weighted combination of the prior and the observed
  mutant estimate, giving `post_mu` / `post_log2FC`.
- **Skew** — `log2Skew = mut_log2FC − prior_mu`, i.e. the mutant's activity
  relative to its tile's baseline, with `log2Skew_SE` propagating both the
  mutant's standard error and the baseline's.
- **Significance** — a two-sided z-test on `log2Skew`, converted to Storey
  q-values (`log2Skew_fdr`) **within each tile × cell type**.

`post_log2Skew` — the shrunken, baseline-relative effect — is the metric the
logos plot by default.

Because every quantity is grouped per tile, tiles never influence one another.

## Output file naming

`3_satmut_stats.py` names its output from the input stem *and* the cell type it
infers from that stem:

```
<input stem>__<cell type>_satmut_effects_stats.tsv
```

e.g. `OL53_run_Jurkat_activity_meta_virus_satmut_with_mut__Jurkat_satmut_effects_stats.tsv`.

> **The `--pattern` values in `code/pipeline.txt` predate this naming and will
> not match.** They are short names such as
> `Jurkat_activity_satmut_effects_stats.tsv`, left over from an earlier run;
> `results/satmut_stats/` still contains those older files. On a fresh run the
> logo steps will report `No files matched` unless you use a pattern that
> matches the current names. Working patterns:

| Condition | `--pattern` | `--cell-type` |
| --- | --- | --- |
| Jurkat | `OL53_run_Jurkat_activity*_stats.tsv` | `Jurkat` |
| Jurkat + stimulation | `OL53_run_JurkatStim_activity*_stats.tsv` | `JurkatStim` |
| HEK293 | `OL53_run_HEK293_activity*_stats.tsv` | `HEK293` |
| Jurkat + TNF | `OL53_Berkay_Jurkat_tnf_activity*_stats.tsv` | `Jurkat_tnf` |
| Jurkat + IFN-γ | `OL53_Berkay_Jurkat_infg_activity*_stats.tsv` | `Jurkat_infg` |
| Primary T cells | `OL53_T_primaryT_activity*_stats.tsv` | `primaryT` |

Match on the *input stem*, not the inferred cell type: the TNF and IFN-γ files
both infer `Jurkat`, so a pattern like `*__Jurkat_*` matches three files at once.
The primary-T file infers `unknown`, since the detector looks for a
`run_<CELLTYPE>_activity` stem.

Example:

```bash
python SatMut/code/4_logos_lolipop.py \
  --in-dir SatMut/results/satmut_stats \
  --pattern 'OL53_run_Jurkat_activity*_stats.tsv' \
  --metric post_log2Skew --agg mean --y-symmetric \
  --out-dir SatMut/results/logos_lolipop_jurkat \
  --cell-type Jurkat \
  --bp-per-inch 8 --min-width 12 --height 4 --font-size 10 \
  --lollipop_alpha 0.18 --stem_width 0.6 --lollipop_jitter 0.0
```

## Outputs

| Directory | Contents | Committed |
| --- | --- | --- |
| `data/filtered/`, `data/complete/` | intermediates | no |
| `results/delta_activity/` | raw per-mutant effects | no |
| `results/satmut_stats/` | full statistics tables — the source for every figure and reported number | no |
| `results/logos_lolipop_jurkat/`, `results/logos_lolipop_T/` | hybrid logo + lollipop figures, one per tile × cell type | yes |
| `results/logos_effect/` | effect-size logos, FDR ≤ 0.1 | yes |
| `results/logos_ic/` | information-content logos | no |

### Reading the logo figures

- **Lollipop mode** (`4_logos_lolipop.py`) — the reference base is drawn as a
  large letter whose height is its measured activity; the three alternate bases
  appear as faint stems with circular tips at the same position. Reference and
  alternate activities are computed identically, so heights are directly
  comparable; only the rendering differs.
- **Effect mode** (`5_logos_other.py`) — letter height is the mutational effect,
  pointing up for activating and down for repressing substitutions. `--fdr-max`
  filters to significant positions.
- **IC mode** (`5_logos_other.py --mode ic`) — effects converted to information
  content in bits via a softmax with temperature `--temperature`. Useful for
  comparison with conventional PWM logos, but the y-axis is not an effect size.

Figures are named `<tile id>__<cell type>.{pdf,png}`.

## Notes

- `results/satmut_stats/` currently holds files under both the old and current
  naming; only the `*_with_mut__*` files come from the current code.
- Older stats files contain a stray `index` column, an artefact of the previous
  prior-estimation implementation. Current output does not have it.
