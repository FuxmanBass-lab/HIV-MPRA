#!/usr/bin/env python3
"""
This script is made by Claude Science and reviewed by Kousuke Mouri (12/16/2026)
"""

"""
Pooled 5'-end statistic of the HIV-1 U3 (REJO:9) core-promoter variant panel.

Question: of the pooled 5' ends of the U3 core-promoter variants that have an identifiable R-region
start, what fraction lies in the window of the native start? The count is made under both
counting rules (all reads, UMI-only); the manuscript uses the UMI-only rule and window C.

Variants
--------
Natural isolates  `HIV-1:REJO:9:+_Modified_<accession>` and, for comparison, the engineered
saturation-mutagenesis variants of the reference tile `HIV-1:REJO:9:+_modified:*`.
The 5' ends are counted per distinct sequence (identical isolates share one oligo, so ends cannot
be assigned to single isolates); every distinct sequence is used once.

Identifiable R-region start
---------------------------
In every variant, find the best ungapped match (at most 4 mismatches) of the first 19 nt of R,
GGGTCTCTCTGGTTAGACC (HXB2 454-472; oligo positions 97-115 of the reference tile). j is the
position of the first base of that match. Variants without such a match are not counted.

Windows (oligo position relative to j)
--------------------------------------
A  j-5 .. j+2   (HXB2 449-456 in the reference tile)
B  j-4 .. j+3   (-5..+2 around the annotated +1 = HXB2 455, i.e. HXB2 450-457)
C  j-3 .. j+3   (HXB2 451-457 in the reference tile; the window of the tile-level statement)

Counting rules: all_reads (n) and umi_only (n_umi).

Inputs
------
--library-fasta, --attributes, --mapping-dir (tss_oligo_*.tsv.gz from 01_map_5p_ends.py)

Outputs (results/isolate_panel/)
--------------------------------
isolate_panel_summary.csv       per rule x population x replicate x window: N, pooled 5' ends, ends in window, percent
isolate_panel_per_sequence.csv  one row per distinct sequence: start j, mismatches, 5' ends per rule (all, and in window A)
isolate_panel_relprofile.csv    5' ends by position relative to j (the data behind a start-site profile)
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = MODULE_ROOT / "results"

MOTIF = "GGGTCTCTCTGGTTAGACC"
MAX_MISMATCHES = 4

RULES = {"all_reads": "n", "umi_only": "n_umi"}

# window name -> (first, last) position relative to j
WINDOWS = {"A: j-5..j+2": (-5, 2),
           "B: j-4..j+3 (annotated +1 -5..+2)": (-4, 3),
           "C: j-3..j+3 (HXB2 451-457)": (-3, 3)}
WINDOW_A = (-5, 2)

# population name -> function(variant) -> True if the variant belongs to the population
POPULATIONS = {
    "natural isolates": lambda v: v["n_isolate_IDs"] > 0,
    "engineered variants of the reference tile": lambda v: v["n_satmut_IDs"] > 0,
    "natural isolates + engineered variants": lambda v: True,
}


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


def best_motif_match(sequence, motif):
    """(mismatches, start) of the best ungapped match of the motif; the leftmost one if there are ties."""
    best_mismatches, best_start = 99, None
    for start in range(len(sequence) - len(motif) + 1):
        mismatches = sum(a != b for a, b in zip(sequence[start:start + len(motif)], motif))
        if mismatches < best_mismatches:
            best_mismatches, best_start = mismatches, start
    return best_mismatches, best_start


def collect_variants(library, attributes, isolate_prefix, engineered_prefix, motif, max_mismatches):
    """
    One entry per distinct sequence (collapsed library string) that belongs to the panel.
    Entry = dict(name, seq, n_isolate_IDs, n_satmut_IDs, example_ID, mismatches, start_j, locatable).
    """
    oligo_of_id = {oligo_id: name for name in library for oligo_id in expand(name)}
    isolate_ids = attributes.loc[attributes.ID.str.startswith(isolate_prefix), "ID"].tolist()
    engineered_ids = attributes.loc[attributes.ID.str.startswith(engineered_prefix), "ID"].tolist()
    print(f"{len(isolate_ids)} natural-isolate IDs, {len(engineered_ids)} engineered IDs")

    variants = {}
    for kind, ids in (("n_isolate_IDs", isolate_ids), ("n_satmut_IDs", engineered_ids)):
        for oligo_id in ids:
            name = oligo_of_id[oligo_id]
            if name not in variants:
                variants[name] = dict(name=name, seq=library[name], n_isolate_IDs=0, n_satmut_IDs=0, example_ID=oligo_id)
            variants[name][kind] += 1

    for variant in variants.values():
        variant["mismatches"], variant["start_j"] = best_motif_match(variant["seq"], motif)
        variant["locatable"] = variant["mismatches"] <= max_mismatches
    return variants, len(isolate_ids), len(engineered_ids)


def load_tss(mapping_dir, names):
    """5' ends of the given oligos from all replicates, one table."""
    tables = []
    for path in sorted(glob.glob(str(Path(mapping_dir) / "tss_oligo_*.tsv.gz"))):
        table = pd.read_csv(path, sep="\t")
        table["rep"] = Path(path).name[len("tss_oligo_"):-len(".tsv.gz")]
        tables.append(table)
    tss = pd.concat(tables)
    return tss[tss.oligo.isin(names)].copy()


def make_summary(tss, located):
    """Pooled 5' ends in every window, per rule x population x replicate (and pooled over replicates)."""
    replicates = sorted(tss.rep.unique())
    rows = []
    for rule, column in RULES.items():
        for population, belongs in POPULATIONS.items():
            names = {n for n, v in located.items() if belongs(v)}
            ends_of_population = tss[tss.oligo.isin(names)]
            n_isolate_ids = sum(located[n]["n_isolate_IDs"] for n in names)
            n_engineered_ids = sum(located[n]["n_satmut_IDs"] for n in names)
            for replicate in ["pooled"] + replicates:
                ends = ends_of_population if replicate == "pooled" else ends_of_population[ends_of_population.rep == replicate]
                per_relative_position = ends.groupby("rel")[column].sum()
                total = int(per_relative_position.sum())
                n_sequences_with_ends = int((ends.groupby("oligo")[column].sum() > 0).sum())
                for window_name, (first, last) in WINDOWS.items():
                    in_window = int(per_relative_position[(per_relative_position.index >= first)
                                                          & (per_relative_position.index <= last)].sum())
                    rows.append(dict(rule=rule, population=population, replicate=replicate, window=window_name,
                                     N_isolate_IDs=n_isolate_ids, N_engineered_IDs=n_engineered_ids,
                                     distinct_sequences=len(names), sequences_with_5p_end=n_sequences_with_ends,
                                     pooled_5p_ends=total, in_window=in_window,
                                     pct_in_window=round(100 * in_window / total, 2) if total else np.nan))
    return pd.DataFrame(rows)


def make_per_sequence_table(variants, tss):
    """One row per distinct sequence with its start j and its 5' ends (all, and inside window A) per rule."""
    rows = []
    for v in variants.values():
        row = {k: val for k, val in v.items() if k != "seq"}
        row["length"] = len(v["seq"])
        rows.append(row)
    table = pd.DataFrame(rows)
    in_window_a = tss[(tss.rel >= WINDOW_A[0]) & (tss.rel <= WINDOW_A[1])]
    for rule, column in RULES.items():
        table[f"ends_{rule}"] = table.name.map(tss.groupby("oligo")[column].sum()).fillna(0).astype(int)
        table[f"inwinA_{rule}"] = table.name.map(in_window_a.groupby("oligo")[column].sum()).fillna(0).astype(int)
    # collapsed strings can be very long; example_ID is a stable key
    table["name"] = table.name.str.slice(0, 60)
    return table


def make_relative_profile(tss, located):
    """5' ends by position relative to j, per population and rule."""
    rows = []
    for population, belongs in POPULATIONS.items():
        names = {n for n, v in located.items() if belongs(v)}
        ends = tss[tss.oligo.isin(names)]
        for rule, column in RULES.items():
            for relative_position, count in ends.groupby("rel")[column].sum().items():
                rows.append(dict(population=population, rule=rule, rel_to_j=int(relative_position), count=int(count)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="5'-end statistic of the HIV-1 U3 core-promoter variant panel.")
    ap.add_argument("--library-fasta", required=True)
    ap.add_argument("--attributes", required=True)
    ap.add_argument("--mapping-dir", default=str(MODULE_ROOT / "work" / "mapping"))
    ap.add_argument("--isolate-prefix", default="HIV-1:REJO:9:+_Modified_")
    ap.add_argument("--engineered-prefix", default="HIV-1:REJO:9:+_modified:")
    ap.add_argument("--motif", default=MOTIF)
    ap.add_argument("--max-mismatches", type=int, default=MAX_MISMATCHES)
    ap.add_argument("--outdir", default=str(RESULTS_DIR / "isolate_panel"))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. the variants of the panel and the start j of the R region in each of them
    library = read_fasta(args.library_fasta)
    attributes = pd.read_csv(args.attributes, sep="\t", dtype=str).drop_duplicates("ID")
    variants, n_isolate_ids, n_engineered_ids = collect_variants(
        library, attributes, args.isolate_prefix, args.engineered_prefix, args.motif, args.max_mismatches)
    located = {name: v for name, v in variants.items() if v["locatable"]}
    n_isolates_located = sum(v["n_isolate_IDs"] for v in located.values())
    n_engineered_located = sum(v["n_satmut_IDs"] for v in located.values())
    print(f"identifiable start: natural isolates {n_isolates_located}/{n_isolate_ids}, "
          f"engineered {n_engineered_located}/{n_engineered_ids}; {len(located)} distinct sequences")

    # 2. their 5' ends, with the position relative to j
    tss = load_tss(args.mapping_dir, set(located))
    tss["rel"] = tss.pos - tss.oligo.map(lambda name: located[name]["start_j"])

    # 3. tables
    summary = make_summary(tss, located)
    summary.to_csv(outdir / "isolate_panel_summary.csv", index=False)
    make_per_sequence_table(variants, tss).to_csv(outdir / "isolate_panel_per_sequence.csv", index=False)
    make_relative_profile(tss, located).to_csv(outdir / "isolate_panel_relprofile.csv", index=False)

    key = summary[(summary.replicate == "pooled") & (summary.population == "natural isolates")]
    print(key[["rule", "window", "N_isolate_IDs", "sequences_with_5p_end", "pooled_5p_ends", "in_window", "pct_in_window"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
