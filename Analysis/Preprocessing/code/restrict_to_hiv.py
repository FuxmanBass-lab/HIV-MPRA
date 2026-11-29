#!/usr/bin/env python3
"""Restrict the distributed MPRA tables to HIV oligos plus library controls.

The MPRA library (OL53) was a shared, multi-virus design. The tables published
with this repository are restricted to HIV-1/HIV-2 oligos and the library-wide
positive/negative controls; rows belonging to other viruses in the same library
(papillomavirus, herpesvirus, polyomavirus, adenovirus, HTLV) are the subject of
separate studies. This script is the exact transformation that was applied, kept
here so the exclusion is auditable and repeatable.

Because every statistic in these analyses is computed per tile (empirical-Bayes
priors and Storey q-values are grouped by `__base`, and the Motifs analyses
select tiles by HIV-prefixed ID), removing non-HIV rows does not change any
reported HIV result. This was verified by running SatMut steps 0-3 on both the
full and the restricted tables and confirming the HIV rows are identical.

Keep rule, per data row:
  * the ID's first ':'-field is HIV-1 / HIV_1 / HIV-2 / HIV_2, OR
  * the row is a library control (`project` column is negCtrl/posCtrl, or the
    ID's second ':'-field is negCtrl/posCtrl).

Controls are labelled only in files carrying a `project` column; since all the
121,598-row tables share one ID universe, the control set is resolved once from
those files and applied to every table.

Usage:
    python Preprocessing/code/restrict_to_hiv.py            # dry run — reports, changes nothing
    python Preprocessing/code/restrict_to_hiv.py --apply    # rewrite in place

Originals are moved to a sibling `_unfiltered/` directory (gitignored), never
deleted.
"""
import argparse
import shutil
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[2]  # the Analysis/ directory
HIV = {"HIV-1", "HIV_1", "HIV-2", "HIV_2"}
CTRL = {"negctrl", "posctrl"}

# (path or glob relative to Analysis/, name of the column holding the ID)
TARGETS = [
    ("SatMut/data/metadata/id_seq_map.tsv", "SatMut_ID"),
    ("SatMut/data/raw/*.tsv", "ID"),
    ("Motifs/data/activity/*.tsv", "ID"),
    ("Motifs/data/clades.tsv", "tile_id"),
    ("Motifs/data/sequences.tsv", "tile_id"),
    ("Motifs/data/ref_seqs_all.tsv", "tile_id"),
    ("Motifs/data/patients/patients_accession_map.tsv", "tile_id"),
]


def build_control_ids():
    """Resolve the library control IDs from the files that label them."""
    ids = set()
    for path in sorted((ANALYSIS / "SatMut/data/raw").glob("*.tsv")):
        with open(path) as fh:
            header = fh.readline().rstrip("\n").split("\t")
            if "project" not in header or "ID" not in header:
                continue
            ic, pc = header.index("ID"), header.index("project")
            for line in fh:
                cols = line.rstrip("\n").split("\t")
                if max(ic, pc) < len(cols) and cols[pc].strip().lower() in CTRL:
                    ids.add(cols[ic])
    return ids


def keep(idval, project, control_ids):
    if project is not None and project.strip().lower() in CTRL:
        return True
    if idval in control_ids:
        return True
    parts = idval.split(":")
    if parts and parts[0] in HIV:
        return True
    if len(parts) > 1 and parts[1].strip().lower() in CTRL:
        return True
    return False


def process(path, id_col, control_ids, apply_changes):
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
        if id_col not in header:
            return None
        ic = header.index(id_col)
        pc = header.index("project") if "project" in header else None

        kept, n_in, dropped = [], 0, {}
        for line in fh:
            if not line.strip():
                continue
            n_in += 1
            cols = line.rstrip("\n").split("\t")
            if ic >= len(cols):
                continue
            project = cols[pc] if pc is not None and pc < len(cols) else None
            if keep(cols[ic], project, control_ids):
                kept.append(line)
            else:
                prefix = cols[ic].split(":")[0]
                dropped[prefix] = dropped.get(prefix, 0) + 1

    if apply_changes and len(kept) != n_in:
        backup = path.parent / "_unfiltered"
        backup.mkdir(exist_ok=True)
        shutil.move(str(path), str(backup / path.name))
        with open(path, "w") as out:
            out.write("\t".join(header) + "\n")
            out.writelines(kept)
    return n_in, len(kept), dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true",
                    help="Rewrite files in place (default: dry run)")
    args = ap.parse_args()

    control_ids = build_control_ids()
    if not control_ids:
        print("warning: no control IDs resolved — is SatMut/data/raw/ populated?",
              file=sys.stderr)

    print(f"{'APPLY' if args.apply else 'DRY RUN'} — keeping HIV-1/HIV-2 + "
          f"{len(control_ids):,} library controls\n")
    total_in = total_out = 0
    for pattern, id_col in TARGETS:
        target = ANALYSIS / pattern
        paths = (sorted(target.parent.glob(target.name)) if "*" in pattern
                 else ([target] if target.exists() else []))
        for path in paths:
            result = process(path, id_col, control_ids, args.apply)
            rel = path.relative_to(ANALYSIS)
            if result is None:
                print(f"  {rel}\n      SKIP: no {id_col!r} column")
                continue
            n_in, n_out, dropped = result
            total_in += n_in
            total_out += n_out
            pct = (100.0 * n_out / n_in) if n_in else 100.0
            print(f"  {rel}{'' if n_out != n_in else '   (unchanged)'}")
            print(f"      {n_in:>8,} -> {n_out:>8,} rows kept ({pct:.1f}%)")
            if dropped:
                top = ", ".join(f"{k}:{v:,}" for k, v in
                                sorted(dropped.items(), key=lambda kv: -kv[1])[:7])
                print(f"      dropped: {top}")

    pct = (100.0 * total_out / total_in) if total_in else 100.0
    print(f"\nTOTAL {total_in:,} -> {total_out:,} rows kept ({pct:.1f}%)")
    if not args.apply:
        print("\nNothing was modified. Re-run with --apply to write changes.")


if __name__ == "__main__":
    main()
