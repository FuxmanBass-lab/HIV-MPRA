#!/usr/bin/env python3
"""
This script is made by Claude Science and reviewed by Kousuke Mouri (12/16/2026)
"""


"""
Per-oligo transcript counts, used as denominators of the 5'-end analysis.

Two tables are made. Both are keyed by the collapsed oligo string (the headers of the collapsed
library FASTA, including "(A;B;...)" for identical oligos).

1. oligo_counts_<NAME>.tsv  -- barcode counts of the 3' libraries that were prepared from the same
   RNA as the 5' (TSO) libraries. The first 20 bases of Read 1 are the barcode. Each barcode is
   looked up in the barcode dictionary (MPRAmatch output: barcode -> oligo) and its reads are added
   to that oligo. This is the "TSO 3' denominator".
2. count_by_oligo.tsv.gz    -- the MPRA count table of the manuscript (OL53.count: one row per
   barcode, one column per sample), summed over the barcodes of each oligo. Used for the
   Jurkat RNA and plasmid DNA denominators.

Inputs
------
--dictionary         barcode dictionary, tab-separated: column 1 = 20-nt barcode, column 2 = oligo string
--fastq NAME=PATH    Read 1 FASTQ.gz of one 3' replicate; repeat for every replicate
--count-file         MPRAcount table (tab-separated: Barcode, Oligo, Error, CIGAR, cs, Aln_Start:Stop,
                     then one column per sample)

Outputs (in --outdir, default <module>/work/mapping)
----------------------------------------------------
oligo_counts_<NAME>.tsv, summary_3p_<NAME>.txt, count_by_oligo.tsv.gz, count_by_oligo.summary.txt

Example
-------
python 02_count_3p_barcodes.py --dictionary OL53.barcode.parsed \\
    --fastq rep1=3p_rep1_R1.fastq.gz --fastq rep2=3p_rep2_R1.fastq.gz --fastq rep3=3p_rep3_R1.fastq.gz \\
    --count-file OL53.count

The script runs in a single process. The barcode dictionary is read only once, line by line, and
only the barcodes that were seen in the FASTQ files are kept in memory.
"""

import argparse
import collections
import gzip
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]

BARCODE_LENGTH = 20
BASES = set("ACGT")
SAMPLE_COLUMNS_START = 6   # in the MPRAcount table the sample columns start after 6 annotation columns


def read_barcodes(fastq_path, max_reads=None):
    """
    Count the barcodes (first 20 bases of Read 1) of a FASTQ file.
    Returns (Counter barcode -> number of reads, total number of reads).
    Reads that are shorter than 20 bases or have a base other than A, C, G, T in the barcode are not counted.
    """
    opener = gzip.open if str(fastq_path).endswith(".gz") else open
    barcode_counts = collections.Counter()
    n_reads = 0
    with opener(fastq_path, "rt") as fastq:
        for line_number, line in enumerate(fastq):
            if line_number % 4 != 1:      # the sequence is the 2nd line of every FASTQ record
                continue
            n_reads += 1
            read = line.rstrip("\n")
            barcode = read[:BARCODE_LENGTH]
            if len(barcode) == BARCODE_LENGTH and set(barcode) <= BASES:
                barcode_counts[barcode] += 1
            if max_reads is not None and n_reads >= max_reads:
                break
    return barcode_counts, n_reads


def look_up_barcodes(dictionary_path, wanted_barcodes):
    """
    Read the barcode dictionary once and return {barcode: oligo} for the wanted barcodes.
    If a barcode is listed several times, the first line wins.
    """
    oligo_of_barcode = {}
    with open(dictionary_path) as dictionary:
        for line in dictionary:
            barcode, oligo = line.split("\t", 2)[:2]
            if barcode in wanted_barcodes and barcode not in oligo_of_barcode:
                oligo_of_barcode[barcode] = oligo
    return oligo_of_barcode


def count_replicates(fastq_files, dictionary_path, outdir, max_reads):
    """Steps 1 and 2: barcodes of every 3' FASTQ -> reads per oligo."""
    # 1. count the barcodes of every replicate
    barcode_counts, n_reads = {}, {}
    for name, fastq_path in fastq_files.items():
        barcode_counts[name], n_reads[name] = read_barcodes(fastq_path, max_reads)
        print(f"{name}: {n_reads[name]:,} reads, {len(barcode_counts[name]):,} distinct barcodes", flush=True)

    # 2. look up all barcodes in the dictionary (one pass over the dictionary)
    wanted = set()
    for counts in barcode_counts.values():
        wanted.update(counts)
    oligo_of_barcode = look_up_barcodes(dictionary_path, wanted)
    print(f"barcode dictionary read: {len(oligo_of_barcode):,} of {len(wanted):,} barcodes found", flush=True)

    # 3. add the reads of every barcode to its oligo
    for name, counts in barcode_counts.items():
        reads_of_oligo = collections.Counter()
        for barcode, n in counts.items():
            if barcode in oligo_of_barcode:
                reads_of_oligo[oligo_of_barcode[barcode]] += n
        with open(outdir / f"oligo_counts_{name}.tsv", "w") as f:
            f.write("oligo\tcount\n")
            for oligo in sorted(reads_of_oligo):
                f.write(f"{oligo}\t{reads_of_oligo[oligo]}\n")
        with open(outdir / f"summary_3p_{name}.txt", "w") as f:
            f.write(f"sample\t{name}\nreads\t{n_reads[name]}\n")
            f.write(f"reads_with_valid_barcode\t{sum(counts.values())}\ndistinct\t{len(counts)}\n")
            f.write(f"assigned_reads\t{sum(reads_of_oligo.values())}\ntotal_reads_bc\t{sum(counts.values())}\n")


def aggregate_count_file(count_file, outdir):
    """Sum the barcode-level MPRA count table over the barcodes of every oligo string."""
    totals = {}            # oligo string -> list with one total per sample
    n_barcodes = {}        # oligo string -> number of barcodes
    n_lines = n_malformed = 0
    with open(count_file) as f:
        header = f.readline().rstrip("\n").split("\t")
        samples = header[SAMPLE_COLUMNS_START:]
        for line in f:
            n_lines += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) != SAMPLE_COLUMNS_START + len(samples):
                n_malformed += 1
                continue
            try:
                counts = [int(x) for x in fields[SAMPLE_COLUMNS_START:]]
            except ValueError:
                n_malformed += 1
                continue
            oligo = fields[1]
            if oligo not in totals:
                totals[oligo] = counts
                n_barcodes[oligo] = 1
            else:
                totals[oligo] = [a + b for a, b in zip(totals[oligo], counts)]
                n_barcodes[oligo] += 1

    with gzip.open(outdir / "count_by_oligo.tsv.gz", "wt") as f:
        f.write("oligo\tn_barcodes\t" + "\t".join(samples) + "\n")
        for oligo in sorted(totals):
            f.write(f"{oligo}\t{n_barcodes[oligo]}\t" + "\t".join(map(str, totals[oligo])) + "\n")

    sample_totals = [sum(t[i] for t in totals.values()) for i in range(len(samples))]
    with open(outdir / "count_by_oligo.summary.txt", "w") as f:
        f.write(f"lines\t{n_lines}\nmalformed\t{n_malformed}\ndistinct_oligo_strings\t{len(totals)}\n")
        f.write("sample_totals\t" + ",".join(f"{s}:{t}" for s, t in zip(samples, sample_totals)) + "\n")
    return n_lines, n_malformed, len(totals)


def main():
    ap = argparse.ArgumentParser(description="Per-oligo transcript counts (3' libraries and MPRA counts).")
    ap.add_argument("--dictionary", help="barcode dictionary (barcode<TAB>oligo)")
    ap.add_argument("--fastq", action="append", metavar="NAME=PATH", help="Read 1 FASTQ(.gz) of one 3' replicate; repeat")
    ap.add_argument("--count-file", help="MPRAcount table to sum per oligo")
    ap.add_argument("--outdir", default=str(MODULE_ROOT / "work" / "mapping"))
    ap.add_argument("--max-reads", type=int, default=None, help="only use the first N reads of each FASTQ (for tests)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.fastq:
        if not args.dictionary:
            ap.error("--fastq needs --dictionary")
        fastq_files = dict(item.split("=", 1) for item in args.fastq)
        count_replicates(fastq_files, args.dictionary, outdir, args.max_reads)
    if args.count_file:
        n_lines, n_malformed, n_oligos = aggregate_count_file(args.count_file, outdir)
        print(f"count file: {n_lines:,} lines, {n_malformed} malformed, {n_oligos:,} oligo strings", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
