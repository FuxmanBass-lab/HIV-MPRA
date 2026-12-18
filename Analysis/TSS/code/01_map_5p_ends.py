#!/usr/bin/env python3
"""
This script is made by Claude Science and reviewed by Kousuke Mouri (12/16/2026)
"""


"""
Map the 5' ends of reporter transcripts in the template-switching (TSO) 5' libraries.

Read 2 of a 5' library looks like this:

    [5-nt UMI][G-run][start of the transcript, copied from the oligo or the vector ...]

The TSO ends in ...TTCCGATCT + NNNNN (the UMI) + GGG, so every genuine template-switched read has
G's right after the UMI. If the transcript itself starts with G's they join the G-run, therefore the
5' end is always called at the first base after the G-run that is not a G.

What this script does with every read
-------------------------------------
1. Keep the read only if it has the TSO signature: read[5] and read[6] (0-based; the UMI is
   read[0:5]) are both G. The G-run is extended to the right as far as it goes.
2. Everything after the G-run is the "downstream" sequence. Find it in the library by looking up
   25-mers of the downstream sequence in a dictionary of all 25-mers of all oligos (and of the
   constant vector region behind the oligo). Try the 25-mers that start at downstream[0], [3],
   [6], ... [45]; the first one that is found decides where the read belongs.
3. The 5' end is the position of downstream[0] in the oligo (0-based, counted from the 5' end of the
   oligo) or in the constant vector region (`const_pos`; plasmid coordinate = 2144 + const_pos in
   pGL4.23:MPRAv3:gfp). A 25-mer that occurs in several oligos is assigned to the oligo listed first
   in the library.
4. Check the first 12 bases of the downstream sequence against the library at that position
   (at most 2 mismatches), otherwise drop the read.

Counting
--------
Two counts are written for every (oligo, position):

    n              all reads
    n_umi          distinct UMIs: reads with the same UMI at the same position are PCR duplicates
                   and are counted once (UMI-only rule)

Counts are made separately for every replicate.

Inputs
------
--library-fasta    collapsed oligo library (headers may be "(A;B;C)" for identical oligos)
--fastq NAME=PATH  Read 2 FASTQ.gz of one 5' replicate; repeat for every replicate

Outputs (in --outdir, default <module>/work/mapping)
----------------------------------------------------
tss_oligo_<NAME>.tsv.gz   oligo, pos, n, n_umi
tss_vector_<NAME>.tsv     const_pos, n, n_umi
summary_5p_<NAME>.txt     read counts and a histogram of the G-run length

Example
-------
python 01_map_5p_ends.py --library-fasta OL53_collapsed.fa \\
    --fastq rep1=rep1_R2.fastq.gz --fastq rep2=rep2_R2.fastq.gz --fastq rep3=rep3_R2.fastq.gz

The script runs in a single process (about 3 min and < 1 GB of memory for the 25 M reads of three 5' libraries).
"""

import argparse
import gzip
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]

# ---- read structure -------------------------------------------------------------------------
UMI_LENGTH = 5          # the first 5 bases of the read
MIN_READ_LENGTH = 45    # shorter reads are ignored

# ---- how a read is placed in the library --------------------------------------------------------
ANCHOR_LENGTH = 25      # length of the k-mer that is looked up in the library
ANCHOR_STEP = 3         # try the anchors starting at downstream[0], [3], [6], ...
ANCHOR_START_LIMIT = 46 # ... but only anchors that start before downstream[46]
CHECK_LENGTH = 12       # the first 12 downstream bases must agree with the library ...
MAX_MISMATCHES = 2      # ... with at most 2 mismatches

VECTOR = -1             # "oligo number" that stands for the constant vector region

# Constant vector sequence behind the oligo in pGL4.23:MPRAv3:gfp (plasmid coordinates 2144-2358):
# 15-bp oligo adapter, vector linker, minimal promoter (TATA box at const_pos 95-105), GFP start at
# const_pos 155, RT primer site from const_pos 199.
CONST = ("CACTGCGGCTCCTGCGATCTAACTGGCCGGTACCTGAGCTCGCTAGCCTCGAGGATATCAAGATCTGGCCTCGGCGGCC"
         "AAGCTTAGACACTAGAGGGTATATAATGGAAGCTCGACTTCCAGCTTGGCAATCCGGTACTGTTGGTAAAGCCACC"
         "ATGGTGAGCAAGGGCGAGGAGCTGTTCACCGGGGTGGTGCCCATCCTGGTCGAGCTGGAC")
# These two positions of CONST differ between the plasmids of the library (random bases).
VARIABLE_POSITIONS = (28, 33)

BASES = set("ACGT")


# =============================================================================================
# Library
# =============================================================================================
def read_fasta(path):
    """Return the names and the sequences of a FASTA file as two lists (same order)."""
    names, sequences = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            names.append(line[1:].split()[0])
            sequences.append("")
        else:
            sequences[-1] += line
    return names, sequences


def only_acgt(sequence):
    return set(sequence) <= BASES


def build_oligo_index(oligo_sequences):
    """
    Dictionary  25-mer -> (oligo number, position of the 25-mer in the oligo).

    Every 25-mer that starts inside an oligo is stored, also the ones that run over the 3' end of the
    oligo into the constant region (that is why the first 25 bases of CONST are appended).
    If a 25-mer occurs several times, the first oligo in the library (and the first position in it) wins.
    """
    index = {}
    for oligo_number, sequence in enumerate(oligo_sequences):
        extended = sequence + CONST[:ANCHOR_LENGTH]
        for position in range(len(sequence)):
            kmer = extended[position:position + ANCHOR_LENGTH]
            if kmer not in index and only_acgt(kmer):
                index[kmer] = (oligo_number, position)
    return index


def build_vector_index():
    """
    Dictionary  25-mer -> position in CONST, for reads that start in the constant region
    (the 5' end is then not inside the tested oligo). The two variable positions of CONST are
    written out with all 4 x 4 base combinations.
    """
    index = {}
    first, second = VARIABLE_POSITIONS
    for base_1 in "ACGT":
        for base_2 in "ACGT":
            variant = CONST[:first] + base_1 + CONST[first + 1:second] + base_2 + CONST[second + 1:]
            for position in range(len(variant) - ANCHOR_LENGTH + 1):
                kmer = variant[position:position + ANCHOR_LENGTH]
                if kmer not in index:
                    index[kmer] = position
    return index


# =============================================================================================
# One read
# =============================================================================================
def read_sequences(fastq_path, max_reads=None):
    """Yield the sequence of every read (2nd line of each 4-line FASTQ record)."""
    opener = gzip.open if str(fastq_path).endswith(".gz") else open
    n_yielded = 0
    with opener(fastq_path, "rt") as fastq:
        for line_number, line in enumerate(fastq):
            if line_number % 4 == 1:
                yield line.rstrip("\n")
                n_yielded += 1
                if max_reads is not None and n_yielded >= max_reads:
                    return


def split_tso_read(read):
    """
    Return (UMI, index where the downstream sequence starts) or None if the read has no TSO signature.
    The downstream sequence starts at the first base after the G-run that is not a G.
    """
    if len(read) < MIN_READ_LENGTH:
        return None
    if read[UMI_LENGTH] != "G" or read[UMI_LENGTH + 1] != "G":
        return None
    start = UMI_LENGTH + 2
    while start < len(read) and read[start] == "G":
        start += 1
    return read[:UMI_LENGTH], start


def place_read(downstream, oligo_sequences, oligo_index, vector_index):
    """
    Find where the downstream sequence starts in the library.
    Returns (oligo number or VECTOR, position of downstream[0]) or None if the read cannot be placed.
    """
    if len(downstream) < ANCHOR_LENGTH + 2:
        return None

    # 1. Anchor: find the first 25-mer of the downstream sequence that is in the library.
    last_start = min(len(downstream) - ANCHOR_LENGTH, ANCHOR_START_LIMIT)
    for offset in range(0, last_start, ANCHOR_STEP):
        anchor = downstream[offset:offset + ANCHOR_LENGTH]
        if anchor in oligo_index:
            target, anchor_position = oligo_index[anchor]
            reference = oligo_sequences[target] + CONST
            break
        if anchor in vector_index:
            target, anchor_position = VECTOR, vector_index[anchor]
            reference = CONST
            break
    else:
        return None  # no anchor found

    # 2. Position of downstream[0]: the anchor started `offset` bases further downstream.
    position = anchor_position - offset
    if position < 0:
        return None

    # 3. The first bases of the downstream sequence must agree with the library at that position.
    expected = reference[position:position + CHECK_LENGTH]
    if len(expected) < CHECK_LENGTH:
        return None
    mismatches = sum(1 for a, b in zip(downstream[:CHECK_LENGTH], expected) if a != b)
    if mismatches > MAX_MISMATCHES:
        return None
    return target, position


# =============================================================================================
# Counting
# =============================================================================================
# The 5' end of a read is identified by  end = (target, position)  where target is the oligo number
# (or VECTOR for the constant region) and position is the 0-based position of the 5' end in it.
def map_replicate(fastq_path, oligo_sequences, oligo_index, vector_index, max_reads):
    """
    Map all reads of one FASTQ.
    Returns  n_reads_at {end: number of reads},  umis_at {end: set of the UMIs seen at that end}  and the read statistics.
    """
    n_reads_at = {}
    umis_at = {}
    n_reads = n_tso = 0
    g_run_lengths = {}                      # length of the G-run -> number of reads

    for read in read_sequences(fastq_path, max_reads):
        n_reads += 1
        if n_reads % 1_000_000 == 0:
            print(f"  {n_reads:,} reads", flush=True)

        tso = split_tso_read(read)
        if tso is None:
            continue
        umi, start = tso
        n_tso += 1
        g_run_length = start - UMI_LENGTH
        g_run_lengths[g_run_length] = g_run_lengths.get(g_run_length, 0) + 1

        placed = place_read(read[start:], oligo_sequences, oligo_index, vector_index)
        if placed is None:
            continue
        end = placed                        # (target, position)
        n_reads_at[end] = n_reads_at.get(end, 0) + 1
        umis_at.setdefault(end, set()).add(umi)

    return n_reads_at, umis_at, n_reads, n_tso, g_run_lengths


# =============================================================================================
# Output
# =============================================================================================
def write_tables(name, n_reads_at, umis_at, oligo_names, n_reads, n_tso, g_run_lengths, outdir):
    oligo_ends = sorted(end for end in n_reads_at if end[0] != VECTOR)
    vector_ends = sorted(end for end in n_reads_at if end[0] == VECTOR)

    with gzip.open(outdir / f"tss_oligo_{name}.tsv.gz", "wt") as f:
        f.write("oligo\tpos\tn\tn_umi\n")
        for end in oligo_ends:
            oligo_number, position = end
            f.write(f"{oligo_names[oligo_number]}\t{position}\t{n_reads_at[end]}\t{len(umis_at[end])}\n")

    with open(outdir / f"tss_vector_{name}.tsv", "w") as f:
        f.write("const_pos\tn\tn_umi\n")
        for end in vector_ends:
            f.write(f"{end[1]}\t{n_reads_at[end]}\t{len(umis_at[end])}\n")

    g_run_histogram = ",".join(f"{length}:{n}" for length, n in sorted(g_run_lengths.items())[:12])
    with open(outdir / f"summary_5p_{name}.txt", "w") as f:
        f.write(f"sample\t{name}\nreads\t{n_reads}\ntso_signature\t{n_tso}\n")
        f.write(f"oligo_mapped\t{sum(n_reads_at[end] for end in oligo_ends)}\n")
        f.write(f"vector_mapped\t{sum(n_reads_at[end] for end in vector_ends)}\n")
        f.write(f"oligo_umi\t{sum(len(umis_at[end]) for end in oligo_ends)}\n")
        f.write(f"vector_umi\t{sum(len(umis_at[end]) for end in vector_ends)}\n")
        f.write(f"grun_hist\t{g_run_histogram}\n")


def main():
    ap = argparse.ArgumentParser(description="Map the 5' ends of TSO reads to the oligo library.")
    ap.add_argument("--library-fasta", required=True, help="collapsed oligo library (FASTA)")
    ap.add_argument("--fastq", action="append", required=True, metavar="NAME=PATH",
                    help="Read 2 FASTQ(.gz) of one 5' replicate; repeat for every replicate")
    ap.add_argument("--outdir", default=str(MODULE_ROOT / "work" / "mapping"))
    ap.add_argument("--max-reads", type=int, default=None, help="only use the first N reads of each FASTQ (for tests)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fastq_files = dict(item.split("=", 1) for item in args.fastq)

    oligo_names, oligo_sequences = read_fasta(args.library_fasta)
    print(f"library: {len(oligo_sequences)} oligos", flush=True)
    oligo_index = build_oligo_index(oligo_sequences)
    vector_index = build_vector_index()
    print(f"index: {len(oligo_index)} oligo 25-mers, {len(vector_index)} vector 25-mers", flush=True)

    for name, fastq_path in fastq_files.items():
        print(f"mapping {name}: {fastq_path}", flush=True)
        n_reads_at, umis_at, n_reads, n_tso, g_run_lengths = map_replicate(
            fastq_path, oligo_sequences, oligo_index, vector_index, args.max_reads)
        write_tables(name, n_reads_at, umis_at, oligo_names, n_reads, n_tso, g_run_lengths, outdir)
        print(f"  {name}: {n_reads:,} reads, {n_tso:,} with TSO signature, {sum(n_reads_at.values()):,} placed", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
