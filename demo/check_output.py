#!/usr/bin/env python3
"""Check demo output against demo/expected_output/.

Run by demo/run_demo.sh; can also be run on its own after the demo:

    python demo/check_output.py

Tables are compared cell by cell. Text cells must match exactly; numeric cells
must agree to within a relative tolerance of 1e-6, which absorbs the last-digit
differences that come from different BLAS builds or CPUs. Every file is
checked before the script reports, so one failure does not hide the others.

Exit status is 0 if everything matches and 1 otherwise.

Uses only the Python standard library, so it runs even in an environment where
the analysis dependencies are missing.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

RTOL = 1e-6
ATOL = 1e-9


def read_tsv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    if not rows:
        return [], []
    return rows[0], rows[1:]


def cells_match(got: str, exp: str) -> bool:
    if got == exp:
        return True
    try:
        g, e = float(got), float(exp)
    except ValueError:
        return False
    if g != g and e != e:  # both NaN
        return True
    return abs(g - e) <= max(ATOL, RTOL * abs(e))


def compare_table(got_path: Path, exp_path: Path, label: str,
                  key_col: str | None = None) -> list[str]:
    """Compare two TSVs. Returns a list of problem descriptions (empty = OK)."""
    if not got_path.exists():
        return [f"{label}: output file missing ({got_path})"]
    if not exp_path.exists():
        return [f"{label}: expected file missing ({exp_path})"]

    got_hdr, got_rows = read_tsv(got_path)
    exp_hdr, exp_rows = read_tsv(exp_path)

    if got_hdr != exp_hdr:
        only_exp = [c for c in exp_hdr if c not in got_hdr]
        only_got = [c for c in got_hdr if c not in exp_hdr]
        return [f"{label}: columns differ "
                f"(missing: {only_exp or 'none'}; unexpected: {only_got or 'none'})"]
    if len(got_rows) != len(exp_rows):
        return [f"{label}: {len(got_rows)} rows, expected {len(exp_rows)}"]

    # Align on a key column when one is given, so row order cannot cause a
    # spurious failure.
    if key_col and key_col in exp_hdr:
        k = exp_hdr.index(key_col)
        got_rows = sorted(got_rows, key=lambda r: r[k])
        exp_rows = sorted(exp_rows, key=lambda r: r[k])

    problems: list[str] = []
    for i, (g_row, e_row) in enumerate(zip(got_rows, exp_rows), start=2):
        for col, g, e in zip(exp_hdr, g_row, e_row):
            if not cells_match(g, e):
                problems.append(
                    f"{label}: line {i}, column '{col}': got {g!r}, expected {e!r}")
                if len(problems) >= 5:
                    problems.append(f"{label}: ... further differences not listed")
                    return problems
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo-dir", default=str(Path(__file__).resolve().parent),
                    help="The demo/ directory (default: this script's directory).")
    args = ap.parse_args()

    demo = Path(args.demo_dir).resolve()
    out, exp = demo / "output", demo / "expected_output"

    if not out.exists():
        print(f"  [FAIL] no output directory at {out} — run demo/run_demo.sh first")
        return 1

    satmut_stats = sorted((out / "SatMut" / "results" / "satmut_stats").glob("*.tsv"))
    satmut_got = satmut_stats[0] if satmut_stats else out / "SatMut__missing.tsv"

    checks = [
        (satmut_got, exp / "satmut_tile6_stats.tsv",
         "SatMut per-variant statistics", "mut_ID"),
        (out / "motifs" / "tile6_tata_calls.tsv", exp / "tile6_tata_calls.tsv",
         "Tile 6 TATA calls", "tile_id"),
        (out / "entropy" / "gag_demo.sld.tsv", exp / "entropy_sld.tsv",
         "Codon entropy per position", "hxb2_codon_start"),
        (out / "entropy" / "gag_demo.sld.window_test.summary.tsv",
         exp / "entropy_window_test.summary.tsv",
         "Circular-shift window test", "metric"),
    ]

    # Figures: checked for existence only. Rendered images are not compared,
    # because identical numbers can produce byte-different files across
    # matplotlib and freetype versions.
    figures = [
        (out / "SatMut" / "results" / "logos_effect" / "HIV-1_REJO_6_+__Jurkat.png",
         "SatMut effect logo"),
        (out / "entropy" / "gag_demo.sld.window_test.summary_plot.violin.pdf",
         "Entropy window-test violin plot"),
        (out / "entropy" / "gag_demo.sld.entropy_decomposition.noSLD.pdf",
         "Entropy decomposition plot"),
    ]

    problems: list[str] = []
    for got, expected, label, key in checks:
        found = compare_table(got, expected, label, key)
        print(f"  [{'FAIL' if found else ' OK '}] {label}")
        problems.extend(found)

    for path, label in figures:
        ok = path.exists() and path.stat().st_size > 0
        print(f"  [{' OK ' if ok else 'FAIL'}] {label} written")
        if not ok:
            problems.append(f"{label}: not written ({path})")

    if problems:
        print("\nMismatches:")
        for p in problems:
            print(f"  - {p}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
