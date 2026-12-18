#!/usr/bin/env python3
"""
This script is made by Claude Science and reviewed by Kousuke Mouri (12/16/2026)
"""

"""
Tables of the 5'-end analysis, for both counting rules.

Counting rules (columns of tss_oligo_<replicate>.tsv.gz from 01_map_5p_ends.py):

    all_reads     n        every placed read
    umi_only      n_umi    reads with the same replicate, oligo, position and UMI counted once (PCR duplicates removed)

Where the numbers come from
---------------------------
5' ends   per oligo, from 01 (summed over the 5' replicates)
Denominators per oligo (the oligo is identified by its collapsed string):
    tso3p    transcripts counted in the 3' libraries made from the same RNA (02, oligo_counts_*.tsv)
    jurkat   MPRA RNA counts, sum of the Jurkat replicates (02, count_by_oligo.tsv.gz)
"Background" is the number of 5' ends per 10,000 transcripts over all negative-control oligos that
have at least 2000 transcripts in the denominator. Fold enrichment = rate of a tile / background.

Everything is computed over the whole library, but the tables written to results/ only contain
the HIV tiles of data/tiles.tsv, the HIV saturation-mutagenesis families and library-wide totals.

Inputs
------
--library-fasta, --attributes (OL53.attributes: ID, project, sat_ref_parent, ...)
--mapping-dir   folder with tss_oligo_*.tsv.gz, tss_vector_*.tsv, summary_5p_*.txt (from 01)
                and oligo_counts_*.tsv, count_by_oligo.tsv.gz (from 02)
results/tile_position_map.csv (from 00), data/tiles.tsv

Outputs (results/)
------------------
tile_initiation_rates_by_rule.csv   per tile and rule: 5' ends in the tile, rate per 10,000 transcripts,
                                    fold over background, dominant position
tss_positions_hiv_tiles.csv         5' ends per tile position under both rules, with genome coordinate
vector_5p_ends.csv                  5' ends per position of the constant vector region
vector_5p_budget_by_rule.csv        placed 5' ends per feature of the plasmid
plasmid_5p_profile.csv              5' ends per plasmid coordinate 1944-2343, per rule
ggg_control_by_rule.csv             5' ends at GGG starts within the HIV saturation-mutagenesis tiles
mapping_summary_by_replicate.csv    reads, TSO-positive reads and placed reads per replicate
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_ROOT / "data"
RESULTS_DIR = MODULE_ROOT / "results"

# counting rule -> column of the mapping tables
RULES = {"all_reads": "n", "umi_only": "n_umi"}

# The constant vector region starts at plasmid coordinate 2144 (the oligo ends at 2143).
CONST_START = 2144
# Features of the plasmid for the 5'-end budget: (name, first coordinate, last coordinate).
# The tested oligo has no fixed coordinates here (None) because oligos differ in length.
PLASMID_FEATURES = [
    ("tested oligo", None, None),
    ("oligo 3\u2032 adapter", 2144, 2158),
    ("vector linker", 2159, 2238),
    ("minP TATA box", 2239, 2249),
    ("minP TATA->+1", 2250, 2272),
    ("annotated minP +1 \u00b110 nt", 2263, 2283),
    ("minP +1 -> GFP ATG", 2273, 2298),
    ("GFP CDS to RT primer", 2299, 2342),
    ("RT primer onward", 2343, 2360),
]
MIN_TRANSCRIPTS_FOR_BACKGROUND = 2000


# =============================================================================================
# Small helpers
# =============================================================================================
def expand(collapsed_name):
    """'(A;B;C)' -> ['A', 'B', 'C'];  'A' -> ['A']"""
    name = collapsed_name.strip()
    if name.startswith("(") and name.endswith(")"):
        name = name[1:-1]
    return name.split(";")


def read_fasta(path):
    """FASTA -> dict name -> upper-case sequence (in file order)."""
    sequences, current = {}, None
    for line in open(path):
        line = line.rstrip()
        if line.startswith(">"):
            current = line[1:].split()[0]
            sequences[current] = []
        elif current is not None:
            sequences[current].append(line.strip())
    return {name: "".join(parts).upper() for name, parts in sequences.items()}


def ggg_starts(sequence):
    """0-based start of every GGG in the sequence."""
    return [i for i in range(len(sequence) - 2) if sequence[i:i + 3] == "GGG"]


# =============================================================================================
# Loading
# =============================================================================================
def load_mapping(mapping_dir):
    """Read the per-replicate tables of 01 and 02. Returns tss, vector, tso3p_counts, summary."""
    mapping_dir = Path(mapping_dir)
    tss_tables, vector_tables, summary_rows = [], [], []
    for path in sorted(glob.glob(str(mapping_dir / "tss_oligo_*.tsv.gz"))):
        replicate = Path(path).name[len("tss_oligo_"):-len(".tsv.gz")]

        tss = pd.read_csv(path, sep="\t")
        tss["rep"] = replicate
        tss_tables.append(tss)

        vector = pd.read_csv(mapping_dir / f"tss_vector_{replicate}.tsv", sep="\t")
        vector["rep"] = replicate
        vector_tables.append(vector)

        summary_file = mapping_dir / f"summary_5p_{replicate}.txt"
        if summary_file.exists():
            values = dict(line.rstrip("\n").split("\t", 1) for line in open(summary_file) if "\t" in line)
            summary_rows.append(dict(
                replicate=replicate, reads=int(values["reads"]), tso_positive=int(values["tso_signature"]),
                placed_oligo=int(values["oligo_mapped"]), placed_vector=int(values["vector_mapped"]),
                oligo_umi=int(values["oligo_umi"]), vector_umi=int(values["vector_umi"])))
    if not tss_tables:
        raise SystemExit(f"no tss_oligo_*.tsv.gz in {mapping_dir}")

    tso3p_counts = {}   # replicate -> Series oligo -> transcripts
    for path in sorted(glob.glob(str(mapping_dir / "oligo_counts_*.tsv"))):
        replicate = Path(path).name[len("oligo_counts_"):-len(".tsv")]
        tso3p_counts[replicate] = pd.read_csv(path, sep="\t").set_index("oligo")["count"]

    return pd.concat(tss_tables), pd.concat(vector_tables), tso3p_counts, pd.DataFrame(summary_rows)


# =============================================================================================
# One table with every oligo of the library
# =============================================================================================
def classify_oligo(collapsed_name, attributes):
    """
    What kind of oligo is this? Returns (scope, family):
      satmut      member of a saturation-mutagenesis family; family = the reference tile (sat_ref_parent)
      isolate     natural isolate of a tile; family = the reference tile
      ctrl_neg    negative control
      ctrl_other  anything else
    A collapsed string stands for several IDs; satmut wins over isolate wins over controls.
    """
    rows = attributes.loc[expand(collapsed_name)]
    projects = set(rows.project)
    satmut = rows[rows.project == "viral_satmut"]
    if len(satmut):
        return "satmut", sorted(set(satmut.sat_ref_parent))[0]
    isolate = rows[rows.project == "viral_isolate"]
    if len(isolate):
        return "isolate", sorted(set(isolate.sat_ref_parent))[0]
    if all(p.startswith("ctrl_neg") for p in projects):
        return "ctrl_neg", ",".join(sorted(projects))
    return "ctrl_other", ",".join(sorted(projects))


def build_oligo_table(oligo_names, attributes, tso3p_counts, mpra_counts, rna_prefix):
    """One row per collapsed oligo string: transcripts in the denominators, scope and family."""
    oligos = pd.DataFrame(index=oligo_names)

    # transcripts of the 3' libraries (all replicates added)
    tso3p = pd.Series(0, index=oligos.index)
    for counts in tso3p_counts.values():
        tso3p = tso3p + counts.reindex(oligos.index).fillna(0)
    oligos["tso3p"] = tso3p.astype(int)

    # MPRA RNA counts of the Jurkat replicates (all columns that start with the prefix, e.g. "Jurkat_")
    rna_columns = [c for c in mpra_counts.columns if c.startswith(rna_prefix)]
    oligos["jurkat"] = mpra_counts[rna_columns].sum(axis=1).reindex(oligos.index).fillna(0).astype(int)

    # kind of oligo
    classes = [classify_oligo(name, attributes) for name in oligo_names]
    oligos["scope"] = [c[0] for c in classes]
    oligos["family"] = [c[1] for c in classes]
    return oligos


# =============================================================================================
# Per counting rule
# =============================================================================================
def ends_per_oligo(oligos, tss, column):
    """5' ends of every oligo of the library, replicates added."""
    return tss.groupby("oligo")[column].sum().reindex(oligos.index).fillna(0).astype(int)


def background_rates(oligos, ends):
    """5' ends per 10,000 transcripts over the negative-control oligos with enough transcripts."""
    negative = oligos[(oligos.scope == "ctrl_neg")
                      & (oligos.tso3p >= MIN_TRANSCRIPTS_FOR_BACKGROUND)
                      & (oligos.jurkat >= MIN_TRANSCRIPTS_FOR_BACKGROUND)]
    neg_ends = ends.reindex(negative.index).sum()
    return dict(n_oligos=len(negative),
                TSO3p=neg_ends / negative.tso3p.sum() * 1e4 if negative.tso3p.sum() else np.nan,
                Jurkat=neg_ends / negative.jurkat.sum() * 1e4)


def ends_per_tile_position(oligos, tss, column):
    """5' ends per (tile, oligo position), added over all saturation-mutagenesis variants of the tile."""
    table = tss.merge(oligos[["scope", "family"]], left_on="oligo", right_index=True)
    table = table[table.scope == "satmut"]
    return table.groupby(["family", "pos"])[column].sum().rename("c").reset_index()


def make_tile_table(oligos, ends, tile_profile, tiles, elements, tile_map, background):
    """One row per tile: 5' ends, rates per 10,000 transcripts, fold over background, dominant position."""
    rows = []
    for tile in tiles:
        variants = oligos[(oligos.scope == "satmut") & (oligos.family == tile)]
        tile_ends = int(ends.reindex(variants.index).sum())
        tso3p = variants.tso3p.sum()
        jurkat = variants.jurkat.sum()

        # dominant position and the share of 5' ends within +-2 nt of it
        per_position = tile_profile[tile_profile.family == tile].set_index("pos")["c"]
        per_position = per_position[per_position > 0]
        dominant = int(per_position.idxmax())
        near = per_position[(per_position.index >= dominant - 2) & (per_position.index <= dominant + 2)].sum()
        genome_coordinate = tile_map[(tile_map.tile == tile) & (tile_map.pos == dominant)].coordinate.iloc[0]

        rate_tso3p = tile_ends / tso3p * 1e4 if tso3p else np.nan
        rate_jurkat = tile_ends / jurkat * 1e4
        rows.append(dict(
            tile=tile, element=elements.get(tile, ""), in_tile_5p=tile_ends,
            transcripts_TSO3p=int(tso3p), transcripts_Jurkat=int(jurkat),
            per10k_TSO3p=round(rate_tso3p, 1), per10k_Jurkat=round(rate_jurkat, 1),
            x_bg_TSO3p=round(rate_tso3p / background["TSO3p"], 2),
            x_bg_Jurkat=round(rate_jurkat / background["Jurkat"], 2),
            dominant_oligo_pos=dominant,
            dominant_genome_coordinate=(int(genome_coordinate) if pd.notna(genome_coordinate) else None),
            frac_within_2nt=round(near / tile_ends, 3) if tile_ends else np.nan))
    return pd.DataFrame(rows)


def make_ggg_control(families, reference_sequences, tile_profile):
    """
    Do 5' ends sit at GGG starts more often than expected? For every tile:
    enrichment = (share of the tile's 5' ends that are at a GGG start) / (share of tile positions that start a GGG).
    """
    rows = []
    for family in families:
        sequence = reference_sequences[family]
        starts = ggg_starts(sequence)
        if not starts:
            continue
        per_position = tile_profile[tile_profile.family == family].set_index("pos")["c"]
        total = per_position.sum()
        at_ggg = int(sum(per_position.get(i, 0) for i in starts))
        enrichment = (at_ggg / total) / (len(starts) / len(sequence)) if total > 0 else np.nan
        rows.append((family, len(starts), len(sequence), int(total), at_ggg, enrichment))
    return pd.DataFrame(rows, columns=["tile", "n_ggg_sites", "tile_length", "ends", "ends_at_ggg", "enrichment"])


def make_plasmid_budget(oligo_ends, vector, column):
    """Where on the plasmid do the placed 5' ends lie? One row per feature of PLASMID_FEATURES."""
    per_position = vector.groupby("const_pos")[column].sum()
    per_plasmid_coordinate = pd.Series(per_position.values, index=CONST_START + per_position.index)
    n_oligo = int(oligo_ends.sum())
    n_placed = n_oligo + int(per_plasmid_coordinate.sum())
    rows = []
    for feature, first, last in PLASMID_FEATURES:
        if first is None:
            n = n_oligo
        else:
            n = int(per_plasmid_coordinate[(per_plasmid_coordinate.index >= first) & (per_plasmid_coordinate.index <= last)].sum())
        rows.append((feature, n, round(n / n_placed * 100, 2), n_placed))
    return pd.DataFrame(rows, columns=["feature", "ends_5p", "pct_placed", "placed_total"])


def make_plasmid_profile(oligos, tss, vector, column):
    """
    5' ends per plasmid coordinate 1944-2343. The oligo ends at 2143, so position p of an oligo of
    length L has the coordinate 2144 - (L - p); the constant region starts at 2144.
    """
    oligo_ends = tss.copy()
    oligo_ends["length"] = oligo_ends.oligo.map(oligos["length"])
    oligo_ends["plasmid"] = CONST_START - (oligo_ends.length - oligo_ends.pos)
    in_oligo = oligo_ends.groupby("plasmid")[column].sum()

    vector_ends = vector.copy()
    vector_ends["plasmid"] = CONST_START + vector_ends.const_pos
    in_vector = vector_ends.groupby("plasmid")[column].sum()

    both = pd.concat([in_oligo, in_vector]).groupby(level=0).sum()
    return both.reindex(range(1944, 2344), fill_value=0)



# =============================================================================================
# Steps of main()
# =============================================================================================
def tables_for_rule(rule, column, oligos, tss, vector, tiles, elements, tile_map, hiv_families, reference_sequences):
    """All per-rule tables: tile rates, plasmid budget, GGG control, and the 5' ends per tile position."""
    ends = ends_per_oligo(oligos, tss, column)
    background = background_rates(oligos, ends)
    tile_profile = ends_per_tile_position(oligos, tss, column)

    rates = make_tile_table(oligos, ends, tile_profile, tiles, elements, tile_map, background)
    rates["rule"] = rule
    rates["bg_TSO3p_per10k"] = round(background["TSO3p"], 2)
    rates["bg_Jurkat_per10k"] = round(background["Jurkat"], 2)
    rates["n_negctrl_bg"] = background["n_oligos"]

    budget = make_plasmid_budget(ends, vector, column)
    budget["rule"] = rule

    ggg = make_ggg_control(hiv_families, reference_sequences, tile_profile)
    ggg["rule"] = rule

    return dict(rates=rates, budget=budget, ggg=ggg, tile_profile=tile_profile)


def make_position_table(tile_profiles, tiles, tile_map):
    """5' ends per tile position, one column per rule, with the genome coordinate of the position."""
    per_rule = {rule: profile.set_index(["family", "pos"])["c"] for rule, profile in tile_profiles.items()}
    positions = pd.concat(per_rule, axis=1).fillna(0).astype(int).reset_index()
    positions = positions[positions.family.isin(tiles)].rename(columns={"family": "tile", "pos": "oligo_pos"})
    coordinates = tile_map.rename(columns={"pos": "oligo_pos", "coordinate": "genome_coordinate"})
    coordinates = coordinates[["tile", "oligo_pos", "genome_coordinate", "reference", "strand"]]
    return positions.merge(coordinates, on=["tile", "oligo_pos"], how="left").sort_values(["tile", "oligo_pos"])


def main():
    ap = argparse.ArgumentParser(description="Tables of the 5'-end analysis for every counting rule.")
    ap.add_argument("--library-fasta", required=True)
    ap.add_argument("--attributes", required=True)
    ap.add_argument("--mapping-dir", default=str(MODULE_ROOT / "work" / "mapping"))
    ap.add_argument("--count-by-oligo", default=None, help="default: <mapping-dir>/count_by_oligo.tsv.gz")
    ap.add_argument("--tile-map", default=str(RESULTS_DIR / "tile_position_map.csv"))
    ap.add_argument("--tiles", default=str(DATA_DIR / "tiles.tsv"))
    ap.add_argument("--rna-prefix", default="Jurkat_", help="column prefix of the RNA replicates in the count table")
    ap.add_argument("--outdir", default=str(RESULTS_DIR))
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. read everything ------------------------------------------------------------------
    library = read_fasta(args.library_fasta)
    oligo_names = list(library)
    attributes = pd.read_csv(args.attributes, sep="\t", dtype=str).drop_duplicates("ID").set_index("ID")
    tss, vector, tso3p_counts, mapping_summary = load_mapping(args.mapping_dir)
    if not tso3p_counts:
        print("WARNING: no oligo_counts_*.tsv found; TSO-3' denominators are 0 and per-transcript rates will be NaN")
    mpra_counts = pd.read_csv(args.count_by_oligo or Path(args.mapping_dir) / "count_by_oligo.tsv.gz",
                              sep="\t").set_index("oligo")
    tiles_table = pd.read_csv(args.tiles, sep="\t")
    tiles = tiles_table.tile.tolist()
    elements = dict(zip(tiles_table.tile, tiles_table.element))
    tile_map = pd.read_csv(args.tile_map)

    # ---- 2. one table with all oligos of the library ----------------------------------------
    oligos = build_oligo_table(oligo_names, attributes, tso3p_counts, mpra_counts, args.rna_prefix)
    oligos["length"] = pd.Series({name: len(seq) for name, seq in library.items()})

    # the reference sequence (":m0" oligo) of every saturation-mutagenesis family
    families = sorted(oligos[oligos.scope == "satmut"].family.unique())
    reference_sequences = {}
    for family in families:
        matches = [name for name in oligo_names if f"{family}:m0" in expand(name)]
        assert len(matches) == 1, (family, len(matches))
        reference_sequences[family] = library[matches[0]]
    hiv_families = [f for f in families if f.startswith("HIV-")]
    print(f"{len(oligo_names)} collapsed oligos; {len(families)} saturation-mutagenesis families ({len(hiv_families)} HIV)")

    # ---- 3. the tables of every counting rule -----------------------------------------------
    per_rule = {rule: tables_for_rule(rule, column, oligos, tss, vector, tiles, elements, tile_map,
                                      hiv_families, reference_sequences)
                for rule, column in RULES.items()}

    # ---- 4. write ----------------------------------------------------------------------------
    rates = pd.concat([t["rates"] for t in per_rule.values()])
    rates.insert(0, "rule", rates.pop("rule"))
    rates.to_csv(out / "tile_initiation_rates_by_rule.csv", index=False)

    pd.concat([t["budget"] for t in per_rule.values()])[["rule", "feature", "ends_5p", "pct_placed", "placed_total"]] \
        .to_csv(out / "vector_5p_budget_by_rule.csv", index=False)
    pd.concat([t["ggg"] for t in per_rule.values()])[["rule", "tile", "n_ggg_sites", "tile_length", "ends", "ends_at_ggg", "enrichment"]] \
        .to_csv(out / "ggg_control_by_rule.csv", index=False)

    tile_profiles = {rule: t["tile_profile"] for rule, t in per_rule.items()}
    make_position_table(tile_profiles, tiles, tile_map).to_csv(out / "tss_positions_hiv_tiles.csv", index=False)

    # 5' ends in the constant vector region, one column per rule
    vector_ends = vector.groupby("const_pos")[list(RULES.values())].sum().reset_index()
    vector_ends["plasmid"] = CONST_START + vector_ends.const_pos
    vector_ends.rename(columns={column: rule for rule, column in RULES.items()}).to_csv(out / "vector_5p_ends.csv", index=False)

    plasmid_profile = pd.DataFrame({rule: make_plasmid_profile(oligos, tss, vector, column) for rule, column in RULES.items()})
    plasmid_profile.index.name = "plasmid"
    plasmid_profile.to_csv(out / "plasmid_5p_profile.csv")

    mapping_summary.to_csv(out / "mapping_summary_by_replicate.csv", index=False)

    print(rates[rates.tile == "HIV-1:REJO:9:+_modified"].to_string(index=False))
    print("wrote tables to", out)


if __name__ == "__main__":
    main()
