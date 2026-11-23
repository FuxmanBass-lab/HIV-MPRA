#!/usr/bin/env python3
"""
Call the core-promoter TATA box in every Tile 6 isolate.

Tile 6 spans the HIV-1 LTR enhancer/core promoter: the NFKB/REL sites, the
SP/KLF sites, and — at the 3' end — the TATA box. `06_tile6_motif_grammar.py`
already bins the NFKB/SP sites into a per-isolate grammar; this script adds the
one element that grammar does not cover, so activity can be compared between
TATA-containing and TATA-less tiles *within* each grammar (see
`13_tile6_tata_grammar_activity.py`).

Why not FIMO
------------
The TF panel scanned in `02_motif_scans.py` has no TBP motif, and a genome-wide
PWM scan is the wrong instrument here: the HIV TATA box is a single, positionally
fixed element, so the question is not "is there a TATA-like word somewhere in the
tile" (there are AT-rich decoys around bp 55–80) but "what does *this* isolate
carry at *the* TATA position". Tiles are cut in each isolate's own coordinates,
so indels shift that position by a few bp between isolates — hence the alignment.

Method
------
1. Reference axis. `data/ref_seqs_all.tsv` gives the tile 6 reference
   (`Target_sequence`, 191 bp), which ends at `...GCTGCATATAA` — i.e. exactly at
   the TATA box, with no downstream context to anchor an alignment. The tile 9
   reference overlaps its 3' end, so the two are stitched into an **extended
   reference** whose first 191 bp are byte-identical to the tile 6 reference.
   Positions 0–190 therefore mean the same thing here as in
   `*.hits.aligned.tsv` and in the tile 6 grammar bins.
2. Each isolate's tile sequence is aligned to the extended reference
   (Needleman–Wunsch, free end gaps — tiles overhang the reference at both ends).
3. The bases aligned to reference window [180, 196) — `GCTGCATATAAGCAGC` — are
   extracted. The call is made on that window rather than on a fixed offset so a
   1 bp indel in the flanks cannot shift the element out of frame.
4. Calls:
     TATA        the window contains the canonical element `TATAA`
     no_TATA     the window is covered but the element is absent/disrupted
     not_covered the tile does not reach the element (3' truncation)
     ambiguous   the window aligns poorly, so the element cannot be scored
   `not_covered` is distinguished from a genuine deletion by asking whether the
   isolate has aligned bases on *both* sides of the core: a real deletion is
   called `no_TATA`, a tile that simply stops short is `not_covered`. A handful
   of isolates carry a duplicated enhancer and their tile ends inside it; the
   global alignment still has to place their 3' end somewhere and lands it on the
   TATA positions, so a window that matches the reference poorly is called
   `ambiguous`. Only `TATA` and `no_TATA` enter the activity comparison.
5. Each window is also scored with the JASPAR TBP PWM (`MA0108.3`, 7 bp) under
   the same fixed HIV background used by `02_motif_scans.py`, giving a continuous
   read-out alongside the binary call.

Output
------
`tile6_tata_calls.tsv`, one row per isolate:

    isolate, tile_id, tile_len, window, core, tata_call, tata_seq, tbp_score,
    window_cov, window_identity, aln_identity, ref_span_start, ref_span_end,
    low_identity

Usage
-----
python 12_tile6_tata_calls.py
python 12_tile6_tata_calls.py \
  --sequences ../data/sequences.tsv \
  --outdir    ../results/isolates/motif_grammar
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Default paths below are anchored to the module root (the parent of code/), so
# this script produces identical results from any working directory. Paths given
# explicitly on the command line are still resolved against the current
# directory.
_MODULE_ROOT = Path(__file__).resolve().parents[1]

# Same genome-wide HIV background as 02_motif_scans.py — base composition in HIV
# is far from uniform and the JASPAR default would inflate AT-rich matches.
FIXED_BG = {"A": 0.362054, "C": 0.176903, "G": 0.239302, "T": 0.221741}

# Reference window holding the TATA box and its immediate context.
# On the tile 6 reference axis: [180, 196) == GCTGCATATAAGCAGC
TATA_WINDOW = (180, 196)
# Core element positions on the same axis: [186, 191) == TATAA
TATA_CORE = (186, 191)
# The canonical HIV-1 TATA element.
TATA_ELEMENT = "TATAA"

TBP_MOTIF = "MA0108.3"


# --------------------------------------------------------------------------- #
# reference construction
# --------------------------------------------------------------------------- #
def parse_tile_number(tile_id: str) -> int | None:
    m = re.search(r":(\d+):", str(tile_id))
    return int(m.group(1)) if m else None


def build_extended_reference(ref_path: Path, overlap: int = 75) -> str:
    """Tile 6 reference extended 3' with the overlapping tile 9 reference.

    The tile 6 reference stops at the TATA box, leaving the element flush against
    the axis edge with nothing downstream to anchor an alignment. The tile 9
    reference starts upstream of it and continues past it, so the last `overlap`
    bases of the tile 6 reference locate the join. Positions 0..190 of the result
    are identical to the tile 6 reference, keeping this axis interchangeable with
    the one used by `05_tile6_motif_pos_aligned.py`.
    """
    ref = pd.read_csv(ref_path, sep="\t")
    if not {"tile_id", "Target_sequence"}.issubset(ref.columns):
        raise ValueError(f"{ref_path} must have columns tile_id and Target_sequence")
    ref = ref.assign(tile_num=ref["tile_id"].map(parse_tile_number))

    def target_for(tile_num: int) -> str:
        sub = ref.loc[ref["tile_num"] == tile_num, "Target_sequence"].dropna()
        if sub.empty:
            raise ValueError(f"No reference (Target_sequence) rows for tile {tile_num}")
        vals = sub.unique()
        if len(vals) > 1:
            raise ValueError(f"Tile {tile_num} has {len(vals)} distinct reference sequences")
        return str(vals[0]).upper()

    ref6 = target_for(6)
    ref9 = target_for(9)

    anchor = ref6[-overlap:]
    j = ref9.find(anchor)
    if j < 0:
        raise ValueError(
            "Could not join the tile 6 and tile 9 references: the last "
            f"{overlap} bp of tile 6 do not occur in the tile 9 reference"
        )
    ext = ref6 + ref9[j + overlap:]

    lo, hi = TATA_WINDOW
    if len(ext) < hi:
        raise ValueError(f"Extended reference is only {len(ext)} bp, need >= {hi}")
    if ext[TATA_CORE[0]:TATA_CORE[1]] != TATA_ELEMENT:
        raise ValueError(
            f"Expected {TATA_ELEMENT} at reference {TATA_CORE}, "
            f"found {ext[TATA_CORE[0]:TATA_CORE[1]]!r} — reference axis has shifted"
        )
    return ext


# --------------------------------------------------------------------------- #
# alignment
# --------------------------------------------------------------------------- #
def _make_aligner():
    """Global aligner with free end gaps.

    Tiles are cut in each isolate's own coordinates, so they overhang the
    reference at one or both ends; penalising those terminal gaps would drag the
    interior alignment out of register. Affine gaps keep single indels from being
    spread across the window.
    """
    from Bio import Align  # imported here so --help works without biopython

    aln = Align.PairwiseAligner()
    aln.mode = "global"
    aln.match_score = 2
    aln.mismatch_score = -1
    aln.open_gap_score = -5
    aln.extend_gap_score = -1
    # Biopython renamed these in 1.85; set whichever pair this build accepts.
    for attr, value in (("end_gap_score", 0.0),):
        try:
            setattr(aln, attr, value)
        except (AttributeError, ValueError):
            pass
    return aln


def align_to_reference(aligner, ref: str, qry: str) -> dict:
    """Align one tile to the reference and index the result by reference position.

    Returns, per reference position, the query bases aligned there (a query
    insertion is appended to the preceding position), the span of reference
    positions the query covers at all, and the overall identity as a sanity check.
    """
    alignment = aligner.align(ref, qry)[0]
    ref_aln, qry_aln = str(alignment[0]), str(alignment[1])

    per_pos: dict[int, str] = {}
    r_idx = 0
    span_lo: int | None = None
    span_hi: int | None = None
    matches = 0
    aligned_cols = 0

    for rc, qc in zip(ref_aln, qry_aln):
        ref_base = rc != "-"
        qry_base = qc != "-"
        if ref_base and qry_base:
            aligned_cols += 1
            if rc == qc:
                matches += 1
            if span_lo is None:
                span_lo = r_idx
            span_hi = r_idx
        if ref_base:
            if qry_base:
                per_pos[r_idx] = qc
            r_idx += 1
        elif qry_base and r_idx > 0:
            # query insertion — attach to the preceding reference position
            per_pos[r_idx - 1] = per_pos.get(r_idx - 1, "") + qc

    return {
        "per_pos": per_pos,
        "span_lo": span_lo,
        "span_hi": span_hi,
        "identity": matches / aligned_cols if aligned_cols else float("nan"),
    }


def window_seq(info: dict, lo: int, hi: int) -> str:
    """Query bases aligned to reference [lo, hi), insertions included."""
    return "".join(info["per_pos"].get(i, "") for i in range(lo, hi))


def window_cov(info: dict, lo: int, hi: int) -> int:
    """How many reference positions in [lo, hi) received a query base."""
    return sum(1 for i in range(lo, hi) if info["per_pos"].get(i))


def window_identity(info: dict, ref: str, lo: int, hi: int) -> float:
    """Identity to the reference across the covered positions of [lo, hi).

    A few isolates carry a duplicated enhancer and their tile stops short of the
    core promoter; a global alignment still has to place their 3' end somewhere,
    and it lands on the TATA positions. Local identity catches that — a real
    TATA-less tile still matches its flanks, a misplaced one does not.
    """
    cov = [i for i in range(lo, hi) if info["per_pos"].get(i)]
    if not cov:
        return float("nan")
    return sum(1 for i in cov if info["per_pos"][i][0] == ref[i]) / len(cov)


# --------------------------------------------------------------------------- #
# TATA call
# --------------------------------------------------------------------------- #
def call_tata(info: dict, ref: str, min_window_identity: float,
              min_core_cov: int) -> tuple[str, str]:
    """(call, observed element) for one aligned tile.

    A window containing the canonical element is TATA. Otherwise the tile either
    stops short of the element — `not_covered`, uninformative — or it reaches it
    and the element is disrupted, which is a real no_TATA. A window whose flanks
    do not match the reference is `ambiguous`: the alignment cannot be trusted to
    have found the element at all, so it is neither evidence for nor against one.
    """
    window = window_seq(info, *TATA_WINDOW)
    core_lo, core_hi = TATA_CORE

    if TATA_ELEMENT in window:
        return "TATA", TATA_ELEMENT

    span_lo, span_hi = info["span_lo"], info["span_hi"]
    reaches = (
        span_lo is not None
        and span_hi is not None
        and span_lo <= core_lo
        and span_hi >= core_hi - 1
    )
    if not reaches:
        return "not_covered", ""

    if window_identity(info, ref, *TATA_WINDOW) < min_window_identity:
        return "ambiguous", window

    # Calling a tile TATA-less means asserting the element is there and broken,
    # so the element positions themselves have to be present to read.
    core = window_seq(info, core_lo, core_hi)
    if window_cov(info, core_lo, core_hi) < min_core_cov:
        return "ambiguous", core

    return "no_TATA", core if core else "deleted"


# --------------------------------------------------------------------------- #
# TBP PWM
# --------------------------------------------------------------------------- #
def load_meme_motif(meme_path: Path, motif_id: str) -> np.ndarray:
    """Read one letter-probability matrix (A, C, G, T columns) from a MEME file."""
    lines = Path(meme_path).read_text().splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("MOTIF") and motif_id in ln:
            j = i + 1
            while j < len(lines) and not lines[j].lstrip().startswith("letter-probability"):
                j += 1
            if j >= len(lines):
                break
            header = lines[j]
            m = re.search(r"w=\s*(\d+)", header)
            if not m:
                raise ValueError(f"Could not read width for motif {motif_id}")
            width = int(m.group(1))
            rows = []
            for k in range(j + 1, j + 1 + width):
                rows.append([float(x) for x in lines[k].split()])
            return np.asarray(rows, dtype=float)
    raise ValueError(f"Motif {motif_id} not found in {meme_path}")


def log_odds(pwm: np.ndarray, pseudo: float = 1e-3) -> np.ndarray:
    bg = np.array([FIXED_BG["A"], FIXED_BG["C"], FIXED_BG["G"], FIXED_BG["T"]])
    p = (pwm + pseudo) / (pwm + pseudo).sum(axis=1, keepdims=True)
    return np.log2(p / bg)


def element_pwm_score(seq: str, lo_pwm: np.ndarray) -> float:
    """Log-odds of the TBP PWM placed on the element, plus strand (NaN if short).

    Deliberately *not* a best-match-anywhere scan. MA0108.3's consensus is
    TATAAAA while HIV's element is TATAAG, so a free scan of the surrounding
    window slides the motif one frame off the real TATA box and — because the
    TATAA→TAAAA variant reads CATAAAA in that shifted frame — scores the
    disrupted element *higher* than the canonical one. Anchoring the motif at
    the element's first base (reference position `TATA_CORE[0]`) compares like
    with like. If an insertion makes the extracted element longer than the
    matrix, the best in-frame placement within it is used.

    `lo_pwm` is trimmed by the caller to the width of the element being scored:
    many tiles stop at reference position 190, so only the 5 core bases are
    available for them and the matrix is truncated to its first 5 columns.
    """
    idx = {"A": 0, "C": 1, "G": 2, "T": 3}
    w = lo_pwm.shape[0]
    seq = str(seq).upper()
    if len(seq) < w:
        return float("nan")
    best = -math.inf
    for s in range(len(seq) - w + 1):
        sub = seq[s:s + w]
        if any(b not in idx for b in sub):
            continue
        best = max(best, sum(lo_pwm[k, idx[b]] for k, b in enumerate(sub)))
    return float(best) if best > -math.inf else float("nan")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Call the core-promoter TATA box in every Tile 6 isolate"
    )
    ap.add_argument("--sequences", default=str(_MODULE_ROOT / "data/sequences.tsv"),
                    help="Isolate tile sequences (tile_id, tile_sequence)")
    ap.add_argument("--ref-seqs", default=str(_MODULE_ROOT / "data/ref_seqs_all.tsv"),
                    help="Per-tile reference sequences, used to build the reference axis")
    ap.add_argument("--meme", default=str(_MODULE_ROOT / "data/jaspar2024_human_core.meme"),
                    help="JASPAR MEME file providing the TBP PWM")
    ap.add_argument("--tbp-motif", default=TBP_MOTIF,
                    help=f"TBP motif id to score the window with (default: {TBP_MOTIF})")
    ap.add_argument("--outdir", default=str(_MODULE_ROOT / "results/isolates/motif_grammar"),
                    help="Where to write tile6_tata_calls.tsv")
    ap.add_argument("--min-identity", type=float, default=0.60,
                    help="Flag isolates whose whole-tile alignment identity falls below this (default: 0.60)")
    ap.add_argument("--min-window-identity", type=float, default=0.50,
                    help="Below this identity across the TATA window, call the isolate "
                         "ambiguous rather than TATA-less (default: 0.50)")
    ap.add_argument("--min-core-cov", type=int, default=4,
                    help="Element positions that must carry a base before an isolate can "
                         "be called TATA-less (default: 4 of 5)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ext_ref = build_extended_reference(Path(args.ref_seqs))
    lo, hi = TATA_WINDOW
    print(f"Extended tile 6 reference: {len(ext_ref)} bp")
    print(f"TATA window [{lo},{hi}) = {ext_ref[lo:hi]}  (core {ext_ref[TATA_CORE[0]:TATA_CORE[1]]})")

    seqs = pd.read_csv(args.sequences, sep="\t")
    if not {"tile_id", "tile_sequence"}.issubset(seqs.columns):
        raise ValueError(f"{args.sequences} must have columns tile_id and tile_sequence")
    seqs = seqs.assign(tile_num=seqs["tile_id"].map(parse_tile_number))
    t6 = seqs[seqs["tile_num"] == 6].copy()
    t6["isolate"] = t6["tile_id"].astype(str).str.split("_").str[-1]
    t6 = t6.drop_duplicates("isolate")
    print(f"Tile 6 isolates: {len(t6)}")

    aligner = _make_aligner()
    # Trim the TBP matrix to the 5 core positions (its consensus starts TATAA):
    # most tiles stop at reference 190, so only the core is available for them.
    core_w = TATA_CORE[1] - TATA_CORE[0]
    lo_pwm = log_odds(load_meme_motif(Path(args.meme), args.tbp_motif))[:core_w]

    rows = []
    for _, r in t6.iterrows():
        qry = str(r["tile_sequence"]).upper()
        info = align_to_reference(aligner, ext_ref, qry)
        window = window_seq(info, lo, hi)
        call, observed = call_tata(info, ext_ref, args.min_window_identity,
                                   args.min_core_cov)
        # Score the element in its own frame: matrix start at TATA_CORE[0].
        core = window_seq(info, *TATA_CORE)
        rows.append({
            "isolate": r["isolate"],
            "tile_id": r["tile_id"],
            "tile_len": len(qry),
            "window": window,
            "core": core,
            "tata_call": call,
            "tata_seq": observed,
            "tbp_score": element_pwm_score(core, lo_pwm),
            "window_cov": window_cov(info, lo, hi),
            "window_identity": window_identity(info, ext_ref, lo, hi),
            "aln_identity": info["identity"],
            "ref_span_start": info["span_lo"],
            "ref_span_end": info["span_hi"],
        })

    out = pd.DataFrame(rows)
    out["low_identity"] = out["aln_identity"] < args.min_identity

    out_path = outdir / "tile6_tata_calls.tsv"
    out.to_csv(out_path, sep="\t", index=False)

    print("\nTATA calls:")
    print(out["tata_call"].value_counts().to_string())
    print("\nElement observed in no_TATA isolates:")
    print(out.loc[out["tata_call"] == "no_TATA", "core"].value_counts().head(10).to_string())
    print(f"\nMedian TBP score — TATA: {out.loc[out.tata_call == 'TATA', 'tbp_score'].median():.2f}"
          f" | no_TATA: {out.loc[out.tata_call == 'no_TATA', 'tbp_score'].median():.2f}")
    n_low = int(out["low_identity"].sum())
    if n_low:
        print(f"[warn] {n_low} isolate(s) aligned below identity {args.min_identity}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
