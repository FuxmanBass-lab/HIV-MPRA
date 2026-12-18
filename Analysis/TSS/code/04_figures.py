#!/usr/bin/env python3

"""
This script is made by Claude Science and reviewed by Kousuke Mouri (12/16/2026)
"""

"""
Figures of the 5'-end analysis, one set per counting rule (all reads, UMI-only).

1. fig_tss_map_<rule>         5' ends along the HIV-1 U3 core-promoter tile (REJO:9, HXB2 coordinates; grey band:
                              HXB2 451-457) and the HIV-2 U3 tile (ROD:188; grey band: ROD 9495-9499), each with
                              a zoom on the main 5' ends. Red triangles and red letters mark the start of every GGG.
2. fig_plasmid_5p_map_<rule>  5' ends along the plasmid (tested oligo 1944-2143, constant region 2144-2343) with
                              the vector features and the annotated minimal-promoter +1 (2273).

Every title names the counting rule: all_reads or umi_only (see 03_tile_tables.py).
The figures are drawn from the tables in results/ only; no raw data are needed.

Inputs (results/): tss_positions_hiv_tiles.csv, tile_position_map.csv, tile_reference_sequences.tsv, plasmid_5p_profile.csv
Outputs (results/figures/): fig_tss_map_<rule>.png/.pdf, fig_plasmid_5p_map_<rule>.png/.pdf
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

MODULE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = MODULE_ROOT / "results"

# Title of the figures for every counting rule, and what is counted
RULE_TITLE = {
    "all_reads": "All reads (no duplicate removal)",
    "umi_only": "Duplicates removed, UMI-only rule (same UMI at the same position counted once)",
}
RULE_UNIT = {"all_reads": "5\u2032 ends", "umi_only": "5\u2032-end UMIs"}

BAR_COLOR, MARK_COLOR, BAND_COLOR = "#3b6ea5", "#c0392b", "#d9d9d9"

# The two tiles of the TSS-map figure: (tile, panel title, reference name, window of the native start)
TILES = [("HIV-1:REJO:9:+_modified", "HIV-1 U3 tile", "HXB2", (451, 457)),
         ("HIV-2:ROD:188:+", "HIV-2 U3 tile", "ROD", (9495, 9499))]

# Features of the plasmid map: (first coordinate, last coordinate, label, colour)
PLASMID_FEATURES = [(1944, 2143, "tested oligo", "#cfe0f1"), (2144, 2158, "adapter", "#bdbdbd"),
                    (2159, 2238, "vector linker", "#e6e6e6"), (2239, 2249, "minP TATA", "#f2c98a"),
                    (2299, 2342, "GFP (to RT primer)", "#d6ead3")]
MINP_PLUS_1 = 2273


def set_style():
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 300, "figure.dpi": 100, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def short_number(value, _position=None):
    """1500 -> '1.5k', 2000000 -> '2M' (for the axis labels)"""
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    if value >= 1e3:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


def add_panel_letter(ax, letter):
    ax.text(-0.2, 1.14, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def ggg_starts(sequence):
    """0-based start of every GGG in the sequence"""
    return [i for i in range(len(sequence) - 2) if sequence[i:i + 3] == "GGG"]


def save(fig, path_without_extension):
    for extension in ("png", "pdf"):
        fig.savefig(f"{path_without_extension}.{extension}", bbox_inches="tight")
    plt.close(fig)


# =============================================================================================
# Figure 1: 5' ends along a tile
# =============================================================================================
def draw_tile_overview(ax, counts, coordinates, ggg_coordinates, window, title, reference_name, show_legend):
    """Bar plot of the 5' ends per genome coordinate of the whole tile."""
    x = np.array([c for c in coordinates if pd.notna(c)], dtype=int)
    y = np.array([counts.get(pos, 0) for pos, c in enumerate(coordinates) if pd.notna(c)], dtype=int)

    ax.axvspan(window[0] - 0.5, window[1] + 0.5, color=BAND_COLOR, alpha=0.6, zorder=0)
    ax.bar(x, y, width=1.0, color=BAR_COLOR, linewidth=0)
    # red triangles above the axis at the start of every GGG (y = 1.05 in axes units)
    ax.scatter(ggg_coordinates, [1.05] * len(ggg_coordinates), transform=ax.get_xaxis_transform(), marker="v", s=14,
               color=MARK_COLOR, clip_on=False, zorder=3, label="start of a GGG")
    ax.set_ylim(0, max(y.max(), 1) * 1.05)
    ax.set_xlim(x.min() - 2, x.max() + 2)
    ax.set_title(title, loc="left", pad=14)
    ax.set_ylabel("5\u2032 ends per position")
    ax.set_xlabel(f"{reference_name} coordinate (nt)")
    ax.yaxis.set_major_formatter(FuncFormatter(short_number))
    if show_legend:
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.95))


def draw_tile_zoom(ax, counts, coordinates, sequence, ggg_coordinates, window):
    """Zoom on the 8 positions on either side of the dominant 5' end; the x labels are the template bases."""
    dominant = int(counts.idxmax())
    positions = [i for i in range(dominant - 8, dominant + 9) if 0 <= i < len(sequence) and pd.notna(coordinates[i])]
    x = [int(coordinates[i]) for i in positions]
    y = [int(counts.get(i, 0)) for i in positions]

    ax.axvspan(window[0] - 0.5, window[1] + 0.5, color=BAND_COLOR, alpha=0.6, zorder=0)
    ax.bar(x, y, width=0.9, color=BAR_COLOR, linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels([sequence[i] for i in positions])
    for label, coordinate in zip(ax.get_xticklabels(), x):
        if coordinate in ggg_coordinates:
            label.set_color(MARK_COLOR)
    ax.set_xlabel("template base (red: start of a GGG)")
    ax.set_xlim(min(x) - 0.7, max(x) + 0.7)
    ax.yaxis.set_major_formatter(FuncFormatter(short_number))
    ax.set_title("Zoom on the main 5\u2032 ends", loc="left", pad=14)
    ax.margins(y=0.08)


def tss_map_figure(positions, tile_map, sequences, rule, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), gridspec_kw=dict(width_ratios=[2.4, 1.5], hspace=0.85, wspace=0.3))
    for row, (tile, panel_title, reference_name, window) in enumerate(TILES):
        counts = positions[positions.tile == tile].set_index("oligo_pos")[rule]
        coordinates = tile_map[tile_map.tile == tile].set_index("pos").coordinate
        sequence = sequences[tile]
        ggg_positions = ggg_starts(sequence)
        ggg_coordinates = [int(coordinates[i]) for i in ggg_positions if pd.notna(coordinates[i])]

        # headline: share of the tile's 5' ends inside the window of the native start
        total = int(counts.sum())
        in_window = sum(int(counts.get(pos, 0)) for pos in range(len(sequence))
                        if pd.notna(coordinates[pos]) and window[0] <= coordinates[pos] <= window[1])
        title = panel_title
        if total:
            title = (f"{panel_title}: {100 * in_window / total:.1f}% of {total:,} {RULE_UNIT[rule]}\n"
                     f"in {reference_name} {window[0]}\u2013{window[1]}")

        draw_tile_overview(axes[row, 0], counts, coordinates, ggg_coordinates, window, title, reference_name,
                           show_legend=(row == 0))
        draw_tile_zoom(axes[row, 1], counts, coordinates, sequence, set(ggg_coordinates), window)

    for ax, letter in zip(axes.flat, "abcd"):
        add_panel_letter(ax, letter)
    fig.suptitle(RULE_TITLE[rule], x=0.01, ha="left", fontsize=8, y=1.06)
    save(fig, path)


# =============================================================================================
# Figure 2: 5' ends along the plasmid
# =============================================================================================
def plasmid_map_figure(profile, rule, path):
    """profile: Series plasmid coordinate -> 5' ends (tested oligo 1944-2143, constant region 2144-2343)"""
    counts = profile[rule]
    total = int(counts.sum())
    share_in_oligo = counts.loc[1944:2143].sum() / total * 100
    share_near_minp = counts.loc[MINP_PLUS_1 - 10:MINP_PLUS_1 + 10].sum() / total * 100

    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    for first, last, _label, colour in PLASMID_FEATURES:
        ax.axvspan(first - 0.5, last + 0.5, color=colour, alpha=0.9, zorder=0, linewidth=0)
    ax.bar(counts.index, counts.values, width=1.0, color=BAR_COLOR, linewidth=0, zorder=2)
    ax.axvline(MINP_PLUS_1, color=MARK_COLOR, lw=0.8, ls=(0, (3, 2)), zorder=3)

    y_max = counts.max() * 1.18
    ax.set_ylim(0, y_max)
    ax.set_xlim(1940, 2347)
    for first, last, label, _colour in PLASMID_FEATURES:
        ax.text((first + last) / 2, y_max * 0.985, label, ha="center", va="top", fontsize=6)
    ax.text(MINP_PLUS_1 + 3, y_max * 0.80, "annotated minP +1", color=MARK_COLOR, fontsize=6, ha="left", va="center")

    ax.set_xlabel("plasmid coordinate (nt)")
    ax.set_ylabel("5\u2032 ends per position")
    ax.yaxis.set_major_formatter(FuncFormatter(short_number))
    ax.set_title(f"{share_in_oligo:.1f}% of {total:,} placed {RULE_UNIT[rule]} start inside the tested oligo;\n"
                 f"{share_near_minp:.1f}% lie within \u00b110 nt of the minimal-promoter +1", loc="left", pad=6)
    fig.suptitle(RULE_TITLE[rule], x=0.01, ha="left", fontsize=8, y=1.08)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser(description="Figures of the 5'-end analysis.")
    ap.add_argument("--results-dir", default=str(RESULTS_DIR))
    ap.add_argument("--outdir", default=None, help="default: <results-dir>/figures")
    ap.add_argument("--rules", nargs="+", default=["all_reads", "umi_only"], choices=list(RULE_TITLE))
    args = ap.parse_args()

    results = Path(args.results_dir)
    outdir = Path(args.outdir) if args.outdir else results / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    set_style()

    positions = pd.read_csv(results / "tss_positions_hiv_tiles.csv")
    tile_map = pd.read_csv(results / "tile_position_map.csv")
    sequences = pd.read_csv(results / "tile_reference_sequences.tsv", sep="\t").set_index("tile").sequence.to_dict()
    plasmid_profile = pd.read_csv(results / "plasmid_5p_profile.csv", index_col="plasmid")

    for rule in args.rules:
        tss_map_figure(positions, tile_map, sequences, rule, outdir / f"fig_tss_map_{rule}")
        plasmid_map_figure(plasmid_profile, rule, outdir / f"fig_plasmid_5p_map_{rule}")
        print("figures for", rule)


if __name__ == "__main__":
    main()
