#!/usr/bin/env python3
"""
Tile 6: does the TATA box change activity, holding the NFKB/SP grammar fixed?

Takes the per-isolate motif grammar from `06_tile6_motif_grammar.py` and the
per-isolate TATA-box call from `12_tile6_tata_calls.py`, and within each grammar
compares MPRA activity between TATA-containing and TATA-less tiles.

Why stratify. Both the TATA box and the NFKB/SP architecture vary across the
isolate panel, and they vary together — so a marginal TATA+ vs TATA- comparison
confounds the core promoter with the enhancer. Comparing within a grammar holds
the enhancer fixed.

Read the clade columns before the p-values. The disrupted TATA box is largely a
lineage marker, so the TATA contrast is partly a clade contrast; the outputs
report clade composition per group, a clade-adjusted model, and a sensitivity
analysis restricted to isolates outside the dominant TATA-less lineage.

Statistics
----------
per grammar x condition   Mann-Whitney U (two-sided), rank-biserial effect size,
                          Hodges-Lehmann shift, BH q across grammars
across grammars           van Elteren test — Wilcoxon rank-sum stratified by
                          grammar, weights 1/(N_stratum + 1) — plus OLS
                          `log2FC ~ TATA + C(signature)` and the same model with
                          clade added
marginal                  unstratified Mann-Whitney, for reference only

Outputs (under --outdir, default results/isolates/tata_activity/)
----------------------------------------------------------------
tile6_tata_isolates.tsv          per isolate: grammar, TATA call, clade, activity
tile6_tata_by_grammar.tsv        per grammar x condition test
tile6_tata_overall.tsv           per condition: marginal, stratified, models
tile6_tata_clade_composition.tsv clade x TATA call, overall and per grammar
figures/                         paired violins per grammar, forest plot,
                                 marginal distributions

Usage
-----
python 13_tile6_tata_grammar_activity.py
python 13_tile6_tata_grammar_activity.py --min-n 10 --min-group 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge
from scipy import stats

# Default paths below are anchored to the module root (the parent of code/), so
# this script produces identical results from any working directory. Paths given
# explicitly on the command line are still resolved against the current
# directory.
_MODULE_ROOT = Path(__file__).resolve().parents[1]

FAM_NFKB = "NFKB/REL"
FAM_SPKLF = "SP/KLF"

# Grammar glyph, matching 07_tile6_plot_grammar_activity.py
COL_NFKB = "#66a3a3"
COL_SP = "#9370db"
COL_ABS = "#eeeeee"
EDGE = "#555555"
SITES = [
    f"{FAM_NFKB}_site1",
    f"{FAM_NFKB}_site2",
    f"{FAM_NFKB}_site3",
    (f"{FAM_NFKB}_site4", f"{FAM_SPKLF}_site1"),  # shared bin
    f"{FAM_SPKLF}_site2",
    f"{FAM_SPKLF}_site3",
    f"{FAM_SPKLF}_site4",
]

# TATA status colours (Okabe-Ito, safe for common colour-vision deficiencies)
COL_TATA = "#0072B2"
COL_NOTATA = "#D55E00"

# The activity tables, in the order they are panelled.
CONDITIONS = [
    ("jurkat_baseline", "data/activity/OL53_run_Jurkat_berkay_activity.tsv",
     "Jurkat baseline activity (log2FC)"),
    ("jurkat_stim", "data/activity/comparison_StimJurkat_vs_Jurkat_berkay.tsv",
     "PMA+aCD3 delta activity (log2FC)"),
    ("jurkat_tnf", "data/activity/comparison_TNF_vs_Ctrl.tsv",
     "TNF delta activity (log2FC)"),
    ("primaryT_baseline", "data/activity/OL53_T_primaryT_activity.tsv",
     "Primary CD4 T baseline activity (log2FC)"),
]

SUBTYPE_MAP = {
    "A1": "A", "A6": "A", "A4": "A", "A2": "A", "A": "A",
    "B": "B", "C": "C", "D": "D",
    "F1": "F", "F2": "F", "F1F2": "F",
    "G": "G", "O": "O", "U": "Other", "N": "Other",
    "H": "H", "L": "Other", "J": "Other",
    "AE": "AE", "CRF01_AE": "AE",
}

# Pure subtypes keep the names and palette of 07_tile6_plot_grammar_activity.py so
# the pies read the same way. Where this script goes further is the recombinants:
# 07's map sends every CRF to a single grey "Other", which here would hide the one
# distinction the analysis turns on — most TATA-less isolates are CRF01-containing
# recombinants, not CRF01_AE proper. They are split out as `CRF01-rec` (kin colour
# to AE), the large BC recombinant family as `BC-rec`, and unassigned isolates as
# `Unknown` rather than pooled with real lineages.
CLADE_ORDER = ["A", "B", "C", "D", "AE", "CRF01-rec", "F", "G", "H", "O",
               "BC-rec", "Unknown", "Other"]
CLADE_COLORS = {
    "A": "#4E79A7", "B": "#E15759", "C": "#59A14F", "D": "#B07AA1",
    "AE": "#EDC948", "CRF01-rec": "#B8912F", "F": "#76B7B2", "G": "#F28E2B",
    "H": "#9C755F", "O": "#FF9DA7", "BC-rec": "#2E6F73", "Unknown": "#DDDDDD",
    "Other": "#BAB0AC",
}


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def isolate_from_id(s) -> str:
    return str(s).split("_")[-1]


def load_activity(path: Path, tile_num: int = 6) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if "ID" not in df.columns or "log2FoldChange" not in df.columns:
        raise ValueError(f"{path} must contain columns ID and log2FoldChange")
    df = df[df["ID"].astype(str).str.contains(f":{tile_num}:", na=False)].copy()
    df["isolate"] = df["ID"].map(isolate_from_id)
    df["log2FoldChange"] = pd.to_numeric(df["log2FoldChange"], errors="coerce")
    df = df.dropna(subset=["log2FoldChange"])
    return df[["isolate", "log2FoldChange"]].drop_duplicates("isolate")


def super_clade(c) -> str:
    """Collapse a LANL subtype string to one of CLADE_ORDER.

    Pure subtypes follow SUBTYPE_MAP. Recombinants are then split by parentage
    instead of all landing in one bucket: anything CRF01-containing that is not
    CRF01_AE itself becomes `CRF01-rec`, the BC family becomes `BC-rec`. CRF01 is
    tested first, so a CRF01/BC recombinant counts as CRF01.
    """
    c = str(c).strip()
    if c in SUBTYPE_MAP:
        return SUBTYPE_MAP[c]
    if c in CLADE_ORDER:
        return c
    u = c.upper()
    if "AE" in u:
        return "AE"
    if not u or u in {"UNKNOWN", "NA", "NAN", "?"}:
        return "Unknown"
    if "01" in u:
        return "CRF01-rec"
    if "BC" in u or u == "07C":
        return "BC-rec"
    return "Other"


def load_clades(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, sep="\t")
    except Exception:
        df = pd.DataFrame()
    if not {"tile_id", "Clade"}.issubset(df.columns):
        df = pd.read_csv(path, sep="\t", header=None, names=["tile_id", "Clade"])
    df["isolate"] = df["tile_id"].map(isolate_from_id)
    df["clade"] = df["Clade"].astype(str).str.strip()
    df["super_clade"] = df["Clade"].map(super_clade)
    # CRF01_AE and the recombinants that carry a CRF01 LTR share the disrupted
    # element; group them so the sensitivity analysis can exclude the lineage.
    df["crf01_lineage"] = df["super_clade"].isin(["AE", "CRF01-rec"])
    return df.drop_duplicates("isolate")[["isolate", "clade", "super_clade", "crf01_lineage"]]


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def rank_biserial(x: np.ndarray, y: np.ndarray, u: float) -> float:
    """Rank-biserial correlation: +1 if every x exceeds every y, -1 if reversed."""
    n1, n2 = len(x), len(y)
    return 2.0 * u / (n1 * n2) - 1.0 if n1 and n2 else np.nan


def hodges_lehmann(x: np.ndarray, y: np.ndarray, max_pairs: int = 4_000_000) -> float:
    """Median of all pairwise differences x_i - y_j (median-of-sample if huge)."""
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return np.nan
    if n1 * n2 > max_pairs:
        rng = np.random.default_rng(0)
        xs = rng.choice(x, size=min(n1, 2000), replace=False)
        ys = rng.choice(y, size=min(n2, 2000), replace=False)
    else:
        xs, ys = x, y
    return float(np.median(xs[:, None] - ys[None, :]))


def mwu_block(x: np.ndarray, y: np.ndarray) -> dict:
    """Mann-Whitney U of x (TATA) vs y (no_TATA) plus descriptive statistics."""
    out = {
        "n_TATA": len(x), "n_noTATA": len(y),
        "median_TATA": float(np.median(x)) if len(x) else np.nan,
        "median_noTATA": float(np.median(y)) if len(y) else np.nan,
        "mean_TATA": float(np.mean(x)) if len(x) else np.nan,
        "mean_noTATA": float(np.mean(y)) if len(y) else np.nan,
        "delta_median": np.nan, "hodges_lehmann": np.nan,
        "U": np.nan, "p_mwu": np.nan, "rank_biserial": np.nan,
    }
    if len(x) and len(y):
        out["delta_median"] = out["median_TATA"] - out["median_noTATA"]
        out["hodges_lehmann"] = hodges_lehmann(x, y)
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        out["U"], out["p_mwu"] = float(u), float(p)
        out["rank_biserial"] = rank_biserial(x, y, u)
    return out


def bh_qvalues(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR, NaNs passed through."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order]
    n = len(ranked)
    adj = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    q[ok] = out
    return q


def van_elteren(strata: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Wilcoxon rank-sum stratified by grammar, design-free weights 1/(N+1).

    Each stratum contributes its own within-stratum rank sum; weighting by
    1/(N_i + 1) keeps a large stratum from swamping the rest. Midranks and the
    tie-corrected variance are used throughout.
    """
    num = 0.0
    var = 0.0
    n_used = 0
    for x, y in strata:
        n1, n2 = len(x), len(y)
        n = n1 + n2
        if n1 == 0 or n2 == 0 or n < 2:
            continue
        n_used += 1
        ranks = stats.rankdata(np.concatenate([x, y]))
        w1 = ranks[:n1].sum()
        e1 = n1 * (n + 1) / 2.0
        # tie-corrected variance of the rank sum
        _, counts = np.unique(np.concatenate([x, y]), return_counts=True)
        tie_term = (counts ** 3 - counts).sum()
        v1 = n1 * n2 / 12.0 * ((n + 1) - tie_term / (n * (n - 1))) if n > 1 else np.nan
        w = 1.0 / (n + 1)
        num += w * (w1 - e1)
        var += w * w * v1
    if n_used == 0 or not np.isfinite(var) or var <= 0:
        return {"z": np.nan, "p": np.nan, "n_strata": n_used}
    z = num / np.sqrt(var)
    return {"z": float(z), "p": float(2 * stats.norm.sf(abs(z))), "n_strata": n_used}


def ols_effect(df: pd.DataFrame, value: str, covariates: list[str]) -> dict:
    """OLS of activity on TATA status with categorical covariates as fixed effects."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return {"beta": np.nan, "se": np.nan, "p": np.nan, "n": len(df)}
    d = df.dropna(subset=[value, "tata_call"]).copy()
    d = d[d["tata_call"].isin(["TATA", "no_TATA"])]
    # Keep only covariate levels that occur with both TATA states, otherwise the
    # fixed effect absorbs the contrast entirely.
    for cov in covariates:
        both = d.groupby(cov)["tata_call"].nunique()
        d = d[d[cov].isin(both[both == 2].index)]
    if d["tata_call"].nunique() < 2 or len(d) < 5:
        return {"beta": np.nan, "se": np.nan, "p": np.nan, "n": len(d)}
    d["is_tata"] = (d["tata_call"] == "TATA").astype(int)
    rhs = " + ".join(["is_tata"] + [f"C(Q('{c}'))" for c in covariates])
    fit = smf.ols(f"Q('{value}') ~ {rhs}", data=d).fit()
    return {
        "beta": float(fit.params["is_tata"]),
        "se": float(fit.bse["is_tata"]),
        "p": float(fit.pvalues["is_tata"]),
        "n": int(fit.nobs),
    }


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def draw_grammar_glyph(ax, y: float, pres_row: pd.Series, width: float = 7.0, height: float = 0.7):
    seg = width / 7.0
    y0 = y - height / 2

    def rect(x, w, color):
        ax.add_patch(Rectangle((x, y0), w, height, facecolor=color, edgecolor=EDGE, linewidth=0.5))

    for k, slot in enumerate(SITES):
        x = k * seg
        if isinstance(slot, tuple):
            n4, s1 = slot
            has_n4, has_s1 = bool(pres_row.get(n4, False)), bool(pres_row.get(s1, False))
            if has_n4 and has_s1:
                rect(x, seg / 2, COL_NFKB)
                rect(x + seg / 2, seg / 2, COL_SP)
            elif has_n4:
                rect(x, seg, COL_NFKB)
            elif has_s1:
                rect(x, seg, COL_SP)
            else:
                rect(x, seg, COL_ABS)
        else:
            if bool(pres_row.get(slot, False)):
                rect(x, seg, COL_NFKB if FAM_NFKB in slot else COL_SP)
            else:
                rect(x, seg, COL_ABS)


def clade_counts(df: pd.DataFrame) -> dict:
    """Super-clade tally for a set of isolates, keyed by CLADE_ORDER."""
    counts = {c: 0 for c in CLADE_ORDER}
    for c in df["super_clade"].fillna("Other"):
        counts[c if c in counts else "Other"] += 1
    return counts


def draw_pie(ax, counts: dict, ring: str | None = None):
    """Fill `ax` with a clade pie of unit radius; `ring` outlines it in a colour.

    Drawn into its own square axes rather than as patches on a shared axes: a
    Wedge is circular in *data* units, so on an axes whose data aspect is not 1
    it comes out elliptical, and forcing the aspect instead collapses the column
    out of alignment with the rows beside it.
    """
    ax.set_axis_off()
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    total = sum(counts.values())
    if total <= 0:
        return
    start = 90.0
    for clade in CLADE_ORDER:
        v = counts.get(clade, 0)
        if v <= 0:
            continue
        theta = 360.0 * v / total
        ax.add_patch(Wedge((0, 0), 1.0, start, start + theta,
                           facecolor=CLADE_COLORS.get(clade, "#cccccc"),
                           edgecolor="#333333", linewidth=0.4))
        start += theta
    if ring:
        ax.add_patch(Wedge((0, 0), 1.16, 0, 360, width=0.14,
                           facecolor=ring, edgecolor="none"))


def pie_grid(fig, host_ax, n_rows: int, x_fracs: list[float]):
    """Square inset axes on `host_ax`, one per (row, x position).

    Returns a list of rows, each a list of axes matching `x_fracs`. Sizing is done
    in inches off the host's own box so the insets stay square whatever the figure
    aspect works out to be.
    """
    bbox = host_ax.get_position()
    w_in = bbox.width * fig.get_figwidth()
    h_in = bbox.height * fig.get_figheight()
    side_in = min(w_in / (len(x_fracs) + 0.35), h_in / (n_rows + 0.45))
    w_frac, h_frac = side_in / w_in, side_in / h_in
    grid = []
    for i in range(n_rows):
        y_center = 1.0 - (i + 0.5) / n_rows  # rows run top to bottom
        row = [host_ax.inset_axes([xc - w_frac / 2, y_center - h_frac / 2,
                                   w_frac, h_frac])
               for xc in x_fracs]
        grid.append(row)
    return grid


def half_violin(ax, vals: np.ndarray, y: float, color: str, offset: float, width: float = 0.34):
    """Horizontal violin at y+offset with a median bar and IQR box."""
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return
    pos = y + offset
    if vals.size >= 3 and np.ptp(vals) > 0:
        parts = ax.violinplot([vals], positions=[pos], vert=False,
                              showextrema=False, widths=width)
        for b in parts["bodies"]:
            b.set_facecolor(color)
            b.set_alpha(0.30)
            b.set_edgecolor(color)
            b.set_linewidth(0.8)
    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    ax.add_patch(Rectangle((q25, pos - width / 5), q75 - q25, 2 * width / 5,
                           facecolor=color, alpha=0.45, edgecolor="none"))
    ax.vlines(q50, pos - width / 2.4, pos + width / 2.4, colors=color, linewidth=2.2)


def stars(q: float) -> str:
    if not np.isfinite(q):
        return ""
    if q < 1e-4:
        return "****"
    if q < 1e-3:
        return "***"
    if q < 1e-2:
        return "**"
    if q < 0.05:
        return "*"
    return "ns"


def plot_grammar_panels(rows: list[dict], conditions: list[tuple], stats_df: pd.DataFrame,
                        pres: pd.DataFrame, outprefix: Path):
    """Grammar glyph column + one paired-violin panel per condition."""
    n = len(rows)
    if n == 0:
        print("No grammar has both TATA groups above the threshold — nothing to plot.")
        return

    ncond = len(conditions)
    fig = plt.figure(figsize=(5.4 + 3.6 * ncond, max(4.0, 1.05 * n + 1.8)))
    gs = fig.add_gridspec(nrows=1, ncols=2 + ncond,
                          width_ratios=[1.35, 1.15] + [3.0] * ncond, wspace=0.12)
    axP = fig.add_subplot(gs[0, 0])
    axG = fig.add_subplot(gs[0, 1])

    ypos = np.arange(1, n + 1)
    # ylim is (0.5, n+0.5) everywhere so row i sits at axes fraction
    # 1 - (i - 0.5)/n, which is exactly where pie_grid places its insets.
    ylim = (0.5, n + 0.5)

    # Clade pies: one per TATA status, so the lineage make-up of the two groups
    # being compared on each row sits right next to the comparison itself. The row
    # labels hang off this axis — the leftmost column — to stay clear of the pies.
    axP.set_xlim(0, 1)
    axP.set_ylim(*ylim)
    axP.set_xticks([])
    axP.set_yticks(ypos)
    axP.set_yticklabels(
        [f"{r['signature']}\nTATA n={r['n_TATA']} / no n={r['n_noTATA']}" for r in rows],
        fontsize=8)
    axP.invert_yaxis()
    axP.tick_params(axis="y", length=0, pad=2)
    for sp in ["top", "right", "bottom", "left"]:
        axP.spines[sp].set_visible(False)

    x_fracs = [0.42, 0.83]
    for row_axes, r in zip(pie_grid(fig, axP, n, x_fracs), rows):
        draw_pie(row_axes[0], r["clades"]["TATA"], ring=COL_TATA)
        draw_pie(row_axes[1], r["clades"]["no_TATA"], ring=COL_NOTATA)
    for xc, text, color in zip(x_fracs, ["TATA", "TATA-less"], [COL_TATA, COL_NOTATA]):
        axP.text(xc, 1.008, text, transform=axP.transAxes, ha="center", va="bottom",
                 fontsize=8.5, color=color)

    axG.set_xlim(0, 7.0)
    axG.set_ylim(*ylim)
    axG.set_xticks([])
    axG.set_yticks([])
    for i, r in enumerate(rows, start=1):
        pres_row = pres[pres["signature"] == r["signature"]].iloc[0]
        draw_grammar_glyph(axG, i, pres_row)
    axG.invert_yaxis()
    axG.text(0.5, 1.008, "motif grammar", transform=axG.transAxes, ha="center",
             va="bottom", fontsize=8.5, color="#333333")
    for sp in ["top", "right", "bottom", "left"]:
        axG.spines[sp].set_visible(False)

    for ci, (key, _path, label) in enumerate(conditions):
        ax = fig.add_subplot(gs[0, 2 + ci])
        ax.set_ylim(*ylim)
        ax.set_yticks(ypos)
        ax.set_yticklabels([])
        sub = stats_df[stats_df["condition"] == key].set_index("signature")
        for i, r in enumerate(rows, start=1):
            half_violin(ax, r["vals"][key]["TATA"], i, COL_TATA, -0.20)
            half_violin(ax, r["vals"][key]["no_TATA"], i, COL_NOTATA, +0.20)
        ax.invert_yaxis()
        xmin, xmax = ax.get_xlim()
        span = xmax - xmin
        for i, r in enumerate(rows, start=1):
            if r["signature"] in sub.index:
                q = sub.loc[r["signature"], "q_mwu"]
                d = sub.loc[r["signature"], "delta_median"]
                if np.isfinite(q):
                    ax.text(xmax - 0.02 * span, i, f"{stars(q)}  Δ={d:+.2f}",
                            ha="right", va="center", fontsize=7.5, color="#333333")
        ax.set_xlim(xmin, xmax + 0.02 * span)
        ax.axvline(0, color="#999999", linewidth=0.7, linestyle=":")
        ax.set_xlabel(label, fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=COL_TATA, alpha=0.6, edgecolor=COL_TATA),
        Rectangle((0, 0), 1, 1, facecolor=COL_NOTATA, alpha=0.6, edgecolor=COL_NOTATA),
        Rectangle((0, 0), 1, 1, facecolor=COL_NFKB, edgecolor=EDGE, linewidth=0.5),
        Rectangle((0, 0), 1, 1, facecolor=COL_SP, edgecolor=EDGE, linewidth=0.5),
    ]
    fig.legend(handles, ["TATA box", "TATA-less", "NFKB/REL site", "SP/KLF site"],
               loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.005))
    clade_handles = [Rectangle((0, 0), 1, 1, facecolor=CLADE_COLORS[c],
                               edgecolor=EDGE, linewidth=0.4) for c in CLADE_ORDER]
    fig.legend(clade_handles, CLADE_ORDER, loc="upper center", ncol=len(CLADE_ORDER),
               frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.06),
               title="clade (pies)", title_fontsize=8, columnspacing=1.1,
               handletextpad=0.5)
    fig.suptitle("Tile 6 activity by TATA-box status, within motif grammar",
                 fontsize=12, y=1.14)
    save(fig, outprefix)


def plot_forest(stats_df: pd.DataFrame, conditions: list[tuple], outprefix: Path):
    """Hodges-Lehmann shift (TATA - TATA-less) per grammar, one panel per condition."""
    sigs = sorted(stats_df["signature"].unique())
    if not sigs:
        return
    ncond = len(conditions)
    fig, axes = plt.subplots(1, ncond, figsize=(3.4 * ncond, max(3.2, 0.42 * len(sigs) + 1.6)),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, _p, label) in zip(axes, conditions):
        sub = stats_df[stats_df["condition"] == key].set_index("signature")
        ys, xs, cols = [], [], []
        for i, sig in enumerate(sigs):
            if sig not in sub.index:
                continue
            row = sub.loc[sig]
            ys.append(i)
            xs.append(row["hodges_lehmann"])
            cols.append("#1a1a1a" if np.isfinite(row["q_mwu"]) and row["q_mwu"] < 0.05 else "#aaaaaa")
        ax.axvline(0, color="#999999", linewidth=0.8, linestyle=":")
        ax.scatter(xs, ys, c=cols, s=34, zorder=3)
        ax.set_yticks(range(len(sigs)))
        ax.set_yticklabels(sigs, fontsize=8, family="monospace")
        ax.invert_yaxis()
        ax.set_xlabel(label, fontsize=8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("motif grammar", fontsize=9)
    fig.suptitle("Activity shift, TATA minus TATA-less (Hodges–Lehmann); filled = BH q < 0.05",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, outprefix)


def plot_marginal(df: pd.DataFrame, conditions: list[tuple], overall: pd.DataFrame,
                  outprefix: Path):
    """Marginal and clade-restricted distributions, one panel per condition."""
    ncond = len(conditions)
    fig, axes = plt.subplots(1, ncond, figsize=(3.3 * ncond, 4.0))
    axes = np.atleast_1d(axes)
    ov = overall.set_index("condition")
    for ax, (key, _p, label) in zip(axes, conditions):
        groups = [
            ("all\nisolates", df, 0),
            ("excl. CRF01\nlineage", df[~df["crf01_lineage"].fillna(False)], 1),
        ]
        for gname, gdf, xpos in groups:
            for tata, color, off in (("TATA", COL_TATA, -0.18), ("no_TATA", COL_NOTATA, 0.18)):
                vals = gdf.loc[gdf["tata_call"] == tata, key].dropna().values
                if vals.size == 0:
                    continue
                if vals.size >= 3 and np.ptp(vals) > 0:
                    parts = ax.violinplot([vals], positions=[xpos + off], widths=0.3,
                                          showextrema=False)
                    for b in parts["bodies"]:
                        b.set_facecolor(color)
                        b.set_alpha(0.30)
                        b.set_edgecolor(color)
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                ax.add_patch(Rectangle((xpos + off - 0.055, q25), 0.11, q75 - q25,
                                       facecolor=color, alpha=0.5, edgecolor="none"))
                ax.hlines(q50, xpos + off - 0.10, xpos + off + 0.10, colors=color, linewidth=2.2)
                ax.text(xpos + off, ax.get_ylim()[0], f"n={vals.size}", ha="center",
                        va="bottom", fontsize=7, color=color)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([g[0] for g in groups], fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.axhline(0, color="#999999", linewidth=0.7, linestyle=":")
        if key in ov.index:
            r = ov.loc[key]
            ax.set_title(f"stratified p={r['vanElteren_p']:.2g}\ngrammar-adj β={r['ols_grammar_beta']:+.2f}",
                         fontsize=8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=COL_TATA, alpha=0.6),
               Rectangle((0, 0), 1, 1, facecolor=COL_NOTATA, alpha=0.6)]
    fig.legend(handles, ["TATA box", "TATA-less"], loc="upper center", ncol=2,
               frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, outprefix)


def plot_effect_summary(overall: pd.DataFrame, conditions: list[tuple], outprefix: Path):
    """Grammar-adjusted TATA effect under three adjustments, with 95% CIs.

    The point of the figure is the shrinkage from left to right: how much of the
    apparent TATA effect survives once lineage is accounted for.
    """
    models = [
        ("ols_grammar", "grammar-adjusted", "#444444"),
        ("ols_grammar_clade", "grammar + clade", "#7570b3"),
        ("nonCRF01_ols", "grammar-adj.,\nexcl. CRF01 lineage", "#1b9e77"),
    ]
    ov = overall.set_index("condition")
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(conditions) * len(models) + 1.8))
    yticks, ylabels = [], []
    y = 0.0
    for key, _p, label in conditions:
        for prefix, mlabel, color in models:
            b = ov.loc[key, f"{prefix}_beta"]
            se = ov.loc[key, f"{prefix}_se"]
            if np.isfinite(b) and np.isfinite(se):
                ax.errorbar(b, y, xerr=1.96 * se, fmt="o", color=color, markersize=5,
                            capsize=3, linewidth=1.4)
                p = ov.loc[key, f"{prefix}_p"]
                ax.text(b, y - 0.32, f"p={p:.2g}", ha="center", va="top",
                        fontsize=6.5, color=color)
            yticks.append(y)
            ylabels.append(mlabel)
            y += 1
        y += 0.8
    ax.axvline(0, color="#999999", linewidth=0.9, linestyle=":")
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("TATA-box effect on activity (log2FC units, TATA minus TATA-less)", fontsize=9)
    # condition banners on the right
    y = 0.0
    for key, _p, label in conditions:
        ax.text(1.01, (y + len(models) / 2 - 0.5), label.split(" (")[0],
                transform=ax.get_yaxis_transform(), rotation=270,
                va="center", ha="left", fontsize=8)
        y += len(models) + 0.8
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.set_title("How much of the TATA effect survives adjustment", fontsize=11)
    fig.tight_layout()
    save(fig, outprefix)


def pick_lineage_split_grammar(df: pd.DataFrame) -> str | None:
    """Grammar with the most balanced TATA contrast *outside* the CRF01 lineage.

    That is the grammar where the within-lineage comparison actually has data on
    both sides, which is the comparison the figure exists to show.
    """
    non01 = df[~df["crf01_lineage"].fillna(False) & df["tata_call"].isin(["TATA", "no_TATA"])]
    if non01.empty:
        return None
    counts = non01.groupby(["signature", "tata_call"]).size().unstack(fill_value=0)
    if "TATA" not in counts or "no_TATA" not in counts:
        return None
    balance = counts[["TATA", "no_TATA"]].min(axis=1)
    return balance.idxmax() if balance.max() > 0 else None


def plot_lineage_split(df: pd.DataFrame, conditions: list[tuple], sig: str | None,
                       outprefix: Path):
    """Within one grammar, TATA vs TATA-less split by CRF01 lineage."""
    if not sig:
        return
    g = df[(df["signature"] == sig) & df["tata_call"].isin(["TATA", "no_TATA"])]
    ncond = len(conditions)
    fig, axes = plt.subplots(1, ncond, figsize=(3.1 * ncond, 4.2))
    axes = np.atleast_1d(axes)
    for ax, (key, _p, label) in zip(axes, conditions):
        for xpos, (lin_label, lin_val) in enumerate([("non-CRF01", False), ("CRF01 lineage", True)]):
            sub = g[g["crf01_lineage"].fillna(False) == lin_val]
            for tata, color, off in (("TATA", COL_TATA, -0.18), ("no_TATA", COL_NOTATA, 0.18)):
                vals = sub.loc[sub["tata_call"] == tata, key].dropna().values
                if vals.size == 0:
                    continue
                if vals.size >= 3 and np.ptp(vals) > 0:
                    parts = ax.violinplot([vals], positions=[xpos + off], widths=0.3,
                                          showextrema=False)
                    for b in parts["bodies"]:
                        b.set_facecolor(color)
                        b.set_alpha(0.30)
                        b.set_edgecolor(color)
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                ax.add_patch(Rectangle((xpos + off - 0.055, q25), 0.11, q75 - q25,
                                       facecolor=color, alpha=0.5, edgecolor="none"))
                ax.hlines(q50, xpos + off - 0.10, xpos + off + 0.10, colors=color, linewidth=2.2)
                ax.annotate(f"n={vals.size}", (xpos + off, q25), textcoords="offset points",
                            xytext=(0, -10), ha="center", fontsize=6.5, color=color)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["non-CRF01", "CRF01\nlineage"], fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.axhline(0, color="#999999", linewidth=0.7, linestyle=":")
        ax.tick_params(axis="y", labelsize=8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=COL_TATA, alpha=0.6),
               Rectangle((0, 0), 1, 1, facecolor=COL_NOTATA, alpha=0.6)]
    fig.suptitle(f"Grammar {sig}: the TATA contrast, split by lineage", fontsize=11, y=0.99)
    fig.legend(handles, ["TATA box", "TATA-less"], loc="upper center", ncol=2,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.945))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, outprefix)


def save(fig, outprefix: Path):
    outprefix = Path(outprefix)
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
        description="Tile 6: activity of TATA vs TATA-less tiles within each motif grammar")
    ap.add_argument("--presence", default=str(_MODULE_ROOT / "results/isolates/motif_grammar/tile6_site_presence_fixedbins.tsv"))
    ap.add_argument("--counts", default=str(_MODULE_ROOT / "results/isolates/motif_grammar/tile6_site_combination_counts_fixedbins.tsv"))
    ap.add_argument("--tata", default=str(_MODULE_ROOT / "results/isolates/motif_grammar/tile6_tata_calls.tsv"))
    ap.add_argument("--clades", default=str(_MODULE_ROOT / "data/clades.tsv"))
    ap.add_argument("--outdir", default=str(_MODULE_ROOT / "results/isolates/tata_activity"))
    ap.add_argument("--min-n", type=int, default=10,
                    help="Minimum isolates per grammar to consider it at all (default: 10)")
    ap.add_argument("--min-group", type=int, default=3,
                    help="Minimum isolates per TATA group for a within-grammar test (default: 3)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    figdir = outdir / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    pres = pd.read_csv(args.presence, sep="\t")
    cnts = pd.read_csv(args.counts, sep="\t")
    tata = pd.read_csv(args.tata, sep="\t")
    clades = load_clades(Path(args.clades))

    df = pres.merge(tata[["isolate", "tata_call", "core", "tbp_score", "window_cov"]],
                    on="isolate", how="inner")
    df = df.merge(clades, on="isolate", how="left")
    print(f"Isolates with both a grammar and a TATA call: {len(df)}")
    print(df["tata_call"].value_counts().to_string())

    for key, path, _label in CONDITIONS:
        act = load_activity(_MODULE_ROOT / path)
        df = df.merge(act.rename(columns={"log2FoldChange": key}), on="isolate", how="left")

    df.to_csv(outdir / "tile6_tata_isolates.tsv", sep="\t", index=False)
    print(f"Wrote {outdir / 'tile6_tata_isolates.tsv'}")

    # ---- clade composition -------------------------------------------------
    comp = (df.groupby(["clade", "tata_call"]).size().rename("n").reset_index()
              .pivot(index="clade", columns="tata_call", values="n").fillna(0).astype(int))
    comp["total"] = comp.sum(axis=1)
    comp = comp.sort_values("total", ascending=False)
    comp.to_csv(outdir / "tile6_tata_clade_composition.tsv", sep="\t")
    print(f"Wrote {outdir / 'tile6_tata_clade_composition.tsv'}")

    # The numbers behind the clade pies: super-clade x TATA status, per grammar.
    pies = (df[df["tata_call"].isin(["TATA", "no_TATA"])]
            .groupby(["signature", "tata_call", "super_clade"]).size()
            .rename("n").reset_index()
            .pivot_table(index=["signature", "tata_call"], columns="super_clade",
                         values="n", fill_value=0))
    pies = pies.reindex(columns=[c for c in CLADE_ORDER if c in pies.columns])
    pies["total"] = pies.sum(axis=1)
    pies.to_csv(outdir / "tile6_tata_clade_by_grammar.tsv", sep="\t")
    print(f"Wrote {outdir / 'tile6_tata_clade_by_grammar.tsv'}")

    # ---- grammars to test --------------------------------------------------
    keep_sigs = set(cnts.loc[cnts["n_isolates"] >= args.min_n, "signature"])
    d2 = df[df["tata_call"].isin(["TATA", "no_TATA"]) & df["signature"].isin(keep_sigs)].copy()

    # ---- per grammar x condition -------------------------------------------
    # Run twice: once over everything, once with the CRF01 lineage removed. The
    # disrupted element is largely a CRF01 marker, so the second pass is what
    # says whether the TATA box matters independently of lineage.
    subsets = {"all": d2, "non_CRF01": d2[~d2["crf01_lineage"].fillna(False)]}
    records = []
    for subset_name, dsub in subsets.items():
        for key, _path, _label in CONDITIONS:
            for sig, g in dsub.groupby("signature"):
                x = g.loc[g["tata_call"] == "TATA", key].dropna().values
                y = g.loc[g["tata_call"] == "no_TATA", key].dropna().values
                rec = {"subset": subset_name, "condition": key, "signature": sig}
                rec.update(mwu_block(x, y))
                sub = g[g["tata_call"] == "no_TATA"]
                rec["top_clade_noTATA"] = (sub["clade"].mode().iat[0]
                                           if len(sub) and sub["clade"].notna().any() else "")
                rec["frac_noTATA_crf01"] = float(sub["crf01_lineage"].mean()) if len(sub) else np.nan
                rec["tested"] = (rec["n_TATA"] >= args.min_group) and (rec["n_noTATA"] >= args.min_group)
                records.append(rec)
    by_gram = pd.DataFrame(records)
    # BH within (subset, condition), over the grammars that met the group threshold
    by_gram["q_mwu"] = np.nan
    for (subset_name, key), idx in by_gram.groupby(["subset", "condition"]).groups.items():
        m = by_gram.index.isin(idx) & by_gram["tested"]
        by_gram.loc[m, "q_mwu"] = bh_qvalues(by_gram.loc[m, "p_mwu"].values)
    by_gram = by_gram.sort_values(["subset", "condition", "n_noTATA"],
                                  ascending=[True, True, False])
    by_gram.to_csv(outdir / "tile6_tata_by_grammar.tsv", sep="\t", index=False)
    print(f"Wrote {outdir / 'tile6_tata_by_grammar.tsv'}")

    # ---- overall -----------------------------------------------------------
    overall = []
    for key, _path, _label in CONDITIONS:
        x_all = d2.loc[d2["tata_call"] == "TATA", key].dropna().values
        y_all = d2.loc[d2["tata_call"] == "no_TATA", key].dropna().values
        rec = {"condition": key}
        marg = mwu_block(x_all, y_all)
        rec.update({f"marginal_{k}": v for k, v in marg.items()})

        strata = []
        for sig, g in d2.groupby("signature"):
            xs = g.loc[g["tata_call"] == "TATA", key].dropna().values
            ys = g.loc[g["tata_call"] == "no_TATA", key].dropna().values
            if len(xs) and len(ys):
                strata.append((xs, ys))
        ve = van_elteren(strata)
        rec["vanElteren_z"], rec["vanElteren_p"], rec["vanElteren_n_strata"] = ve["z"], ve["p"], ve["n_strata"]

        m1 = ols_effect(d2, key, ["signature"])
        rec.update({f"ols_grammar_{k}": v for k, v in m1.items()})
        m2 = ols_effect(d2, key, ["signature", "super_clade"])
        rec.update({f"ols_grammar_clade_{k}": v for k, v in m2.items()})

        # sensitivity: drop the lineage that carries most TATA-less tiles
        non01 = d2[~d2["crf01_lineage"].fillna(False)]
        s = mwu_block(non01.loc[non01["tata_call"] == "TATA", key].dropna().values,
                      non01.loc[non01["tata_call"] == "no_TATA", key].dropna().values)
        rec.update({f"nonCRF01_{k}": v for k, v in s.items()})
        m3 = ols_effect(non01, key, ["signature"])
        rec.update({f"nonCRF01_ols_{k}": v for k, v in m3.items()})
        overall.append(rec)
    overall = pd.DataFrame(overall)
    overall.to_csv(outdir / "tile6_tata_overall.tsv", sep="\t", index=False)
    print(f"Wrote {outdir / 'tile6_tata_overall.tsv'}")

    # ---- figures -----------------------------------------------------------
    tested_all = by_gram[(by_gram["subset"] == "all") & by_gram["tested"]]
    plot_sigs = (tested_all.groupby("signature")["n_noTATA"].max()
                           .sort_values(ascending=False).index.tolist())
    rows = []
    for sig in plot_sigs:
        g = d2[d2["signature"] == sig]
        rows.append({
            "signature": sig,
            "n_TATA": int((g["tata_call"] == "TATA").sum()),
            "n_noTATA": int((g["tata_call"] == "no_TATA").sum()),
            "clades": {status: clade_counts(g[g["tata_call"] == status])
                       for status in ("TATA", "no_TATA")},
            "vals": {key: {
                "TATA": g.loc[g["tata_call"] == "TATA", key].dropna().values,
                "no_TATA": g.loc[g["tata_call"] == "no_TATA", key].dropna().values,
            } for key, _p, _l in CONDITIONS},
        })

    plot_grammar_panels(rows, CONDITIONS, tested_all, pres,
                        figdir / "tile6_tata_by_grammar_activity")
    plot_forest(tested_all, CONDITIONS, figdir / "tile6_tata_effect_forest")
    plot_marginal(d2, CONDITIONS, overall, figdir / "tile6_tata_marginal_activity")
    plot_effect_summary(overall, CONDITIONS, figdir / "tile6_tata_effect_summary")
    plot_lineage_split(d2, CONDITIONS, pick_lineage_split_grammar(d2),
                       figdir / "tile6_tata_lineage_split")

    # ---- console summary ---------------------------------------------------
    print("\n=== TATA vs TATA-less, per condition ===")
    for _, r in overall.iterrows():
        print(f"\n{r['condition']}")
        print(f"  marginal          : TATA {r['marginal_median_TATA']:+.3f} (n={int(r['marginal_n_TATA'])}) "
              f"vs no_TATA {r['marginal_median_noTATA']:+.3f} (n={int(r['marginal_n_noTATA'])})  "
              f"Δmed={r['marginal_delta_median']:+.3f}  p={r['marginal_p_mwu']:.3g}")
        print(f"  stratified        : van Elteren z={r['vanElteren_z']:+.2f} p={r['vanElteren_p']:.3g} "
              f"({int(r['vanElteren_n_strata'])} grammars)")
        print(f"  grammar-adj       : β={r['ols_grammar_beta']:+.3f} ± {r['ols_grammar_se']:.3f}  p={r['ols_grammar_p']:.3g}")
        print(f"  grammar+clade-adj : β={r['ols_grammar_clade_beta']:+.3f} ± {r['ols_grammar_clade_se']:.3f}  p={r['ols_grammar_clade_p']:.3g}")
        print(f"  grammar-adj, excl. CRF01 lineage : β={r['nonCRF01_ols_beta']:+.3f} ± {r['nonCRF01_ols_se']:.3f}  "
              f"p={r['nonCRF01_ols_p']:.3g}  (n={int(r['nonCRF01_ols_n'])}, "
              f"{int(r['nonCRF01_n_noTATA'])} TATA-less)")

    print("\n=== per-grammar tests ===")
    show = by_gram.loc[by_gram["tested"],
                       ["subset", "condition", "signature", "n_TATA", "n_noTATA",
                        "median_TATA", "median_noTATA", "delta_median", "p_mwu",
                        "q_mwu", "rank_biserial", "frac_noTATA_crf01"]]
    with pd.option_context("display.width", 250, "display.max_rows", 400):
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
