#!/usr/bin/env python3
"""
This script is made by Claude Science and reviewed by Kousuke Mouri (12/16/2026)
"""

"""
Give every position of each tile a coordinate on the viral genome.

Each tile in data/tiles.tsv is an element of up to 200 nt of HIV-1 (REJO / CH058 isolates, numbered on
HXB2, K03455.1) or HIV-2 (ROD, M15390.1). The sequence of the tile is the library oligo whose ID is
`<tile>:m0` (the unmutated member of its saturation-mutagenesis family).

The tile is aligned locally to the genome (antisense tiles are reverse-complemented first) and each
position of the oligo gets the 1-based genome coordinate it is aligned to. Positions that are not
aligned (the oligo differs from the genome there) get no coordinate (empty in the table).

Positions of the oligo are 0-based from the 5' end of the oligo in the direction of the tested
transcript. For antisense tiles position 0 is therefore the HIGHEST genome coordinate.

Inputs
------
--library-fasta    collapsed oligo library (headers may be "(A;B;..)" for identical oligos)
data/tiles.tsv     tile, element, reference, coordinate_system, strand
data/reference/<accession>.fasta

Outputs
-------
results/tile_position_map.csv         tile, pos, coordinate, base, reference, strand
results/tile_reference_sequences.tsv  tile, length, sequence (the `:m0` oligo of each tile)

Alignment: local, match +2, mismatch -3, gap open -6, gap extend -2 (Biopython PairwiseAligner).
"""

import argparse
from pathlib import Path

import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.Seq import Seq

MODULE_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_ROOT / "data"
RESULTS_DIR = MODULE_ROOT / "results"


def expand(collapsed_name):
    """'(A;B;C)' -> ['A', 'B', 'C'];  'A' -> ['A']"""
    name = collapsed_name.strip()
    if name.startswith("(") and name.endswith(")"):
        name = name[1:-1]
    return name.split(";")


def read_fasta(path):
    """FASTA -> dict name -> upper-case sequence."""
    sequences, current = {}, None
    for line in open(path):
        line = line.rstrip()
        if line.startswith(">"):
            current = line[1:].split()[0]
            sequences[current] = []
        elif current is not None:
            sequences[current].append(line.strip())
    return {name: "".join(parts).upper() for name, parts in sequences.items()}


def make_aligner():
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2
    aligner.mismatch_score = -3
    aligner.open_gap_score = -6
    aligner.extend_gap_score = -2
    return aligner


def genome_coordinates(aligner, tile_sequence, genome, antisense):
    """
    Genome coordinate (1-based) of every position of the tile, or None where the tile is not aligned.
    Only the best local alignment is used.
    """
    length = len(tile_sequence)
    query = str(Seq(tile_sequence).reverse_complement()) if antisense else tile_sequence
    best = aligner.align(query, genome)[0]

    coordinates = [None] * length
    query_blocks, genome_blocks = best.aligned      # aligned stretches without gaps
    for (query_start, query_end), (genome_start, _genome_end) in zip(query_blocks, genome_blocks):
        for k in range(query_end - query_start):
            query_index = query_start + k
            # for an antisense tile the reverse-complemented query runs backwards through the oligo
            position = (length - 1 - query_index) if antisense else query_index
            coordinates[position] = genome_start + k + 1
    return coordinates


def main():
    ap = argparse.ArgumentParser(description="Genome coordinates of the tile positions.")
    ap.add_argument("--library-fasta", required=True)
    ap.add_argument("--tiles", default=str(DATA_DIR / "tiles.tsv"))
    ap.add_argument("--reference-dir", default=str(DATA_DIR / "reference"))
    ap.add_argument("--out", default=str(RESULTS_DIR / "tile_position_map.csv"))
    ap.add_argument("--out-seq", default=str(RESULTS_DIR / "tile_reference_sequences.tsv"))
    args = ap.parse_args()

    library = read_fasta(args.library_fasta)
    tiles = pd.read_csv(args.tiles, sep="\t")
    genomes = {}
    for accession in tiles.reference.unique():
        genomes[accession] = "".join(read_fasta(Path(args.reference_dir) / f"{accession}.fasta").values())
    aligner = make_aligner()

    position_rows, sequence_rows = [], []
    for tile in tiles.itertuples():
        # the oligo `<tile>:m0` (it may be listed inside a collapsed name)
        matches = [name for name in library if f"{tile.tile}:m0" in expand(name)]
        if len(matches) != 1:
            raise SystemExit(f"{tile.tile}: expected one library entry containing {tile.tile}:m0, found {len(matches)}")
        sequence = library[matches[0]]
        sequence_rows.append((tile.tile, len(sequence), sequence))

        coordinates = genome_coordinates(aligner, sequence, genomes[tile.reference], antisense=(tile.strand == "-"))
        for position, coordinate in enumerate(coordinates):
            position_rows.append((tile.tile, position, coordinate, sequence[position], tile.coordinate_system, tile.strand))

    position_map = pd.DataFrame(position_rows, columns=["tile", "pos", "coordinate", "base", "reference", "strand"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    position_map.to_csv(args.out, index=False)
    pd.DataFrame(sequence_rows, columns=["tile", "length", "sequence"]).to_csv(args.out_seq, sep="\t", index=False)

    print(position_map.groupby("tile").coordinate.agg(lambda x: int(x.notna().sum())).to_string())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
