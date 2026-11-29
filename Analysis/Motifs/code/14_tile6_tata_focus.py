#!/usr/bin/env python3
"""
Tile 6: TATA vs TATA-less inside a single clade and a single motif grammar.

The panel-wide comparison in `13_tile6_tata_grammar_activity.py` cannot separate
the TATA box from lineage — 244 of 306 TATA-less isolates are CRF01_AE or a
CRF01-containing recombinant. This script drops that confounder by brute force:
it fixes the clade *and* the grammar and compares only within that cell, so the
two groups differ in the core promoter and little else. The price is sample size,
which the outputs report honestly.

Defaults are clade B and grammar `0011|0111` — the cell with the most TATA-less
isolates outside the CRF01 lineage.

Duplicate oligos
----------------
Several isolates share a byte-identical tile sequence, so the library holds one
oligo for them and the activity table repeats its value under each accession.
Counting those as independent observations inflates n and shrinks p. By default
the test collapses isolates to unique tile sequences (`--dedupe-sequences`,
on by default; `--no-dedupe-sequences` to compare on raw isolate counts). Both
are reported side by side in the stats table regardless.

Statistics
----------
Mann-Whitney U (exact where the sample allows), rank-biserial effect size, and
the Hodges-Lehmann shift with both a bootstrap CI and a label-permutation
p-value. Read the interval, not the p-value: at this sample size the honest
output is how wide a range of effects remains compatible with the data.

Outputs (under --outdir, default results/isolates/tata_activity/focus)
---------------------------------------------------------------------
tile6_tata_focus_<clade>_<grammar>_isolates.tsv   the isolates compared
tile6_tata_focus_<clade>_<grammar>_stats.tsv      per condition, both countings
figures/tile6_tata_focus_<clade>_<grammar>       one panel per condition

Usage
-----
python 14_tile6_tata_focus.py
python 14_tile6_tata_focus.py --clade C --signature '0111|0111'
python 14_tile6_tata_focus.py --no-dedupe-sequences
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy import stats

# Default paths below are anchored to the module root (the parent of code/), so
# this script produces identical results from any working directory. Paths given
# explicitly on the command line are still resolved against the current
# directory.
_MODULE_ROOT = Path(__file__).resolve().parents[1]

COL_TATA = "#0072B2"
COL_NOTATA = "#D55E00"

CONDITIONS = [
    ("jurkat_baseline", "Jurkat baseline\nactivity (log2FC)"),
    ("jurkat_stim", "PMA+aCD3 delta\nactivity (log2FC)"),
    ("jurkat_tnf", "TNF delta\nactivity (log2FC)"),
    ("primaryT_baseline", "Primary CD4 T baseline\nactivity (log2FC)"),
]

N_BOOT = 10_000
N_PERM = 10_000
SEED = 0


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def hodges_lehmann(x: np.ndarray, y: np.ndarray) -> float:
    """Median of all pairwise differences x_i - y_j."""
    if len(x) == 0 or len(y) == 0:
        return np.nan
    return float(np.median(x[:, None] - y[None, :]))


def bootstrap_ci(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the Hodges-Lehmann shift, resampling both groups."""
    if len(x) < 2 or len(y) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(SEED)
    shifts = np.empty(n_boot)
    for b in range(n_boot):
        xb = rng.choice(x, size=len(x), replace=True)
        yb = rng.choice(y, size=len(y), replace=True)
        shifts[b] = np.median(xb[:, None] - yb[None, :])
    return tuple(np.percentile(shifts, [100 * alpha / 2, 100 * (1 - alpha / 2)]))


def permutation_p(x: np.ndarray, y: np.ndarray, n_perm: int = N_PERM) -> float:
    """Two-sided label-permutation p for the Hodges-Lehmann shift.

    The statistic is HL, not the difference in medians, so that the p-value, the
    point estimate and the bootstrap CI all describe the same quantity. It also
    matters at these sample sizes: the median of a 9-observation group is a
    fragile statistic whose permutation null is far tighter than the group's own
    spread, which can hand back a small p while the rank test — and the interval
    — say the two groups overlap. HL uses every pair and does not have that
    failure mode.
    """
    if len(x) < 2 or len(y) < 2:
        return np.nan
    rng = np.random.default_rng(SEED)
    pooled = np.concatenate([x, y])
    n1 = len(x)
    observed = abs(hodges_lehmann(x, y))
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(pooled)
        if abs(np.median(np.subtract.outer(p[:n1], p[n1:]))) >= observed - 1e-12:
            count += 1
    return (count + 1) / (n_perm + 1)


def compare(x: np.ndarray, y: np.ndarray) -> dict:
    """TATA (x) vs TATA-less (y) for one condition."""
    out = {
        "n_TATA": len(x), "n_noTATA": len(y),
        "median_TATA": float(np.median(x)) if len(x) else np.nan,
        "median_noTATA": float(np.median(y)) if len(y) else np.nan,
        "mean_TATA": float(np.mean(x)) if len(x) else np.nan,
        "mean_noTATA": float(np.mean(y)) if len(y) else np.nan,
        "sd_TATA": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
        "sd_noTATA": float(np.std(y, ddof=1)) if len(y) > 1 else np.nan,
        "delta_median": np.nan, "hodges_lehmann": np.nan,
        "hl_ci_low": np.nan, "hl_ci_high": np.nan,
        "U": np.nan, "p_mwu": np.nan, "p_perm": np.nan, "rank_biserial": np.nan,
    }
    if not len(x) or not len(y):
        return out
    out["delta_median"] = out["median_TATA"] - out["median_noTATA"]
    out["hodges_lehmann"] = hodges_lehmann(x, y)
    out["hl_ci_low"], out["hl_ci_high"] = bootstrap_ci(x, y)
    # Exact U is only defined without ties; fall back to the tie-corrected normal.
    method = "exact" if len(np.unique(np.concatenate([x, y]))) == len(x) + len(y) else "asymptotic"
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided", method=method)
    out["U"], out["p_mwu"] = float(u), float(p)
    out["mwu_method"] = method
    out["rank_biserial"] = 2.0 * u / (len(x) * len(y)) - 1.0
    out["p_perm"] = permutation_p(x, y)
    return out


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def plot_focus(sub: pd.DataFrame, stats_df: pd.DataFrame, clade: str, signature: str,
               unit: str, outprefix: Path):
    """One panel per condition: TATA distribution vs every TATA-less point."""
    fig, axes = plt.subplots(1, len(CONDITIONS), figsize=(3.15 * len(CONDITIONS), 4.6))
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(SEED)
    st = stats_df.set_index("condition")

    for ax, (key, label) in zip(axes, CONDITIONS):
        groups = [("TATA", COL_TATA, 0), ("no_TATA", COL_NOTATA, 1)]
        for name, color, xpos in groups:
            vals = sub.loc[sub["tata_call"] == name, key].dropna().values
            if vals.size == 0:
                continue
            # No violin for a handful of points — a KDE over 8 observations draws
            # a smooth density the data cannot support. Those groups show as
            # points and a box.
            if vals.size >= 15 and np.ptp(vals) > 0:
                parts = ax.violinplot([vals], positions=[xpos], widths=0.55,
                                      showextrema=False)
                for b in parts["bodies"]:
                    b.set_facecolor(color)
                    b.set_alpha(0.22)
                    b.set_edgecolor(color)
            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            ax.add_patch(Rectangle((xpos - 0.13, q25), 0.26, q75 - q25,
                                   facecolor=color, alpha=0.35, edgecolor="none"))
            ax.hlines(q50, xpos - 0.24, xpos + 0.24, colors=color, linewidth=2.4, zorder=4)
            # Every observation is drawn — at these sample sizes the reader should
            # be able to count the points the conclusion rests on.
            jitter = rng.uniform(-0.11, 0.11, size=vals.size)
            ax.scatter(xpos + jitter, vals, s=14 if vals.size > 40 else 26,
                       facecolor=color, alpha=0.55 if vals.size > 40 else 0.9,
                       edgecolor="white", linewidth=0.4, zorder=3)

        r = st.loc[key]
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"TATA\nn={int(r['n_TATA'])}", f"TATA-less\nn={int(r['n_noTATA'])}"],
                           fontsize=8.5)
        ax.set_ylabel(label, fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(
            f"Δmed={r['delta_median']:+.2f}\nHL={r['hodges_lehmann']:+.2f} "
            f"[{r['hl_ci_low']:+.2f}, {r['hl_ci_high']:+.2f}]\n"
            f"MWU p={r['p_mwu']:.2g} · perm p={r['p_perm']:.2g}",
            fontsize=7.5)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)

    fig.suptitle(f"Tile 6 TATA box within clade {clade}, grammar {signature} "
                 f"({unit})", fontsize=11.5, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    outprefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{outprefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{outprefix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outprefix}.pdf / .png")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Tile 6: TATA vs TATA-less within one clade and one grammar")
    ap.add_argument("--isolates",
                    default=str(_MODULE_ROOT / "results/isolates/tata_activity/tile6_tata_isolates.tsv"),
                    help="Per-isolate table from 13_tile6_tata_grammar_activity.py")
    ap.add_argument("--sequences", default=str(_MODULE_ROOT / "data/sequences.tsv"),
                    help="Tile sequences, used to collapse duplicate oligos")
    ap.add_argument("--clade", default="B", help="Super-clade to restrict to (default: B)")
    ap.add_argument("--signature", default="0011|0111",
                    help="Motif grammar to restrict to (default: 0011|0111)")
    ap.add_argument("--dedupe-sequences", dest="dedupe", action="store_true", default=True,
                    help="Collapse isolates sharing a tile sequence (default)")
    ap.add_argument("--no-dedupe-sequences", dest="dedupe", action="store_false",
                    help="Treat every isolate as an independent observation")
    ap.add_argument("--outdir",
                    default=str(_MODULE_ROOT / "results/isolates/tata_activity/focus"))
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.clade}_{args.signature.replace('|', '-')}"

    df = pd.read_csv(args.isolates, sep="\t")
    sub = df[(df["super_clade"] == args.clade)
             & (df["signature"] == args.signature)
             & (df["tata_call"].isin(["TATA", "no_TATA"]))].copy()
    if sub.empty:
        raise SystemExit(f"No isolates with clade {args.clade} and grammar {args.signature}")

    # Attach the tile sequence so duplicate oligos can be identified.
    seqs = pd.read_csv(args.sequences, sep="\t")
    seqs = seqs[seqs["tile_id"].astype(str).str.contains(":6:")].copy()
    seqs["isolate"] = seqs["tile_id"].astype(str).str.split("_").str[-1]
    sub = sub.merge(seqs[["isolate", "tile_sequence"]].drop_duplicates("isolate"),
                    on="isolate", how="left")

    print(f"Clade {args.clade}, grammar {args.signature}")
    for name in ("TATA", "no_TATA"):
        g = sub[sub["tata_call"] == name]
        print(f"  {name:8s} isolates={len(g):4d}  unique tile sequences={g['tile_sequence'].nunique()}")

    missing = [n for n in ("TATA", "no_TATA") if not (sub["tata_call"] == n).any()]
    if missing:
        raise SystemExit(
            f"Nothing to compare: clade {args.clade} / grammar {args.signature} has no "
            f"{' or '.join(missing)} isolates. `tile6_tata_clade_by_grammar.tsv` lists "
            "which cells hold both groups.")

    value_cols = [k for k, _ in CONDITIONS]
    sub.to_csv(outdir / f"tile6_tata_focus_{tag}_isolates.tsv", sep="\t", index=False)
    print(f"Wrote {outdir / f'tile6_tata_focus_{tag}_isolates.tsv'}")

    # One row per unique oligo; identical sequences carry identical activity, so
    # the mean here just collapses repeats rather than averaging anything real.
    deduped = (sub.groupby(["tile_sequence", "tata_call"], as_index=False)
                  .agg({**{c: "mean" for c in value_cols},
                        "isolate": lambda s: ",".join(sorted(s))}))

    views = {"isolates": sub, "unique_sequences": deduped}
    records = []
    for view_name, data in views.items():
        for key, _label in CONDITIONS:
            rec = {"view": view_name, "condition": key}
            rec.update(compare(data.loc[data["tata_call"] == "TATA", key].dropna().values,
                               data.loc[data["tata_call"] == "no_TATA", key].dropna().values))
            records.append(rec)
    stats_df = pd.DataFrame(records)
    stats_df.to_csv(outdir / f"tile6_tata_focus_{tag}_stats.tsv", sep="\t", index=False)
    print(f"Wrote {outdir / f'tile6_tata_focus_{tag}_stats.tsv'}")

    primary_view = "unique_sequences" if args.dedupe else "isolates"
    plot_focus(views[primary_view], stats_df[stats_df["view"] == primary_view],
               args.clade, args.signature,
               "one point per unique oligo" if args.dedupe else "one point per isolate",
               outdir / "figures" / f"tile6_tata_focus_{tag}")

    print(f"\n=== clade {args.clade}, grammar {args.signature} "
          f"[{primary_view}] ===")
    for _, r in stats_df[stats_df["view"] == primary_view].iterrows():
        print(f"\n{r['condition']}  (n={int(r['n_TATA'])} TATA vs {int(r['n_noTATA'])} TATA-less)")
        print(f"  median   : {r['median_TATA']:+.3f} vs {r['median_noTATA']:+.3f}   "
              f"Δ={r['delta_median']:+.3f}")
        print(f"  HL shift : {r['hodges_lehmann']:+.3f}  95% CI "
              f"[{r['hl_ci_low']:+.3f}, {r['hl_ci_high']:+.3f}]")
        print(f"  MWU p    : {r['p_mwu']:.3g} ({r.get('mwu_method', '')})   "
              f"permutation p: {r['p_perm']:.3g}   rank-biserial: {r['rank_biserial']:+.3f}")

    print("\n(other view, for comparison)")
    other = "isolates" if args.dedupe else "unique_sequences"
    cols = ["condition", "n_TATA", "n_noTATA", "delta_median", "hodges_lehmann",
            "p_mwu", "p_perm"]
    with pd.option_context("display.width", 200):
        print(stats_df.loc[stats_df["view"] == other, cols]
              .to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
