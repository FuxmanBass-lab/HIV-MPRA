#!/usr/bin/env bash
# =============================================================================
# Build the single zip file required for submission.
#
#   bash make_submission_zip.sh
#
# Why this exists: MPRA-predictor/ is a git submodule. `git archive`, `zip -r`
# on a fresh clone, and GitHub's "Download ZIP" all leave that directory empty,
# so a hand-made archive ships a repository with CREST missing. This script
# fetches the submodule's own files and places them in the archive.
#
# What goes in: exactly the files git tracks, for the superproject and for the
# submodule. Ignored content — manuscript/, demo/output/, Analysis/TSS/work/,
# conda environments, caches — is therefore excluded by construction rather
# than by a list that can fall out of date.
#
# Options:
#   --from-worktree   Package the working tree (tracked files plus untracked
#                     files that are not ignored) instead of HEAD. Use this to
#                     test before committing.
#   --allow-dirty     Package HEAD even though the working tree has changes.
#                     Those changes are NOT included; HEAD is.
#   --output PATH     Where to write the zip (default: dist/<name>.zip).
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

SOURCE="HEAD"
ALLOW_DIRTY=0
OUTPUT=""

while [ $# -gt 0 ]; do
  case "$1" in
    --from-worktree) SOURCE="worktree"; shift ;;
    --allow-dirty)   ALLOW_DIRTY=1; shift ;;
    --output)        OUTPUT="$2"; shift 2 ;;
    -h|--help)       sed -n '2,25p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

# --- preflight ---------------------------------------------------------------
if [ ! -f MPRA-predictor/pyproject.toml ]; then
  cat >&2 <<'EOF'
ERROR: MPRA-predictor/ is empty — the submodule is not checked out.

  git submodule update --init

Without it the archive would ship without CREST, which is the exact failure
this script exists to prevent.
EOF
  exit 1
fi

if [ "$SOURCE" = "HEAD" ] && [ -n "$(git status --porcelain)" ]; then
  if [ "$ALLOW_DIRTY" -eq 0 ]; then
    cat >&2 <<'EOF'
ERROR: the working tree has uncommitted changes.

This script packages committed state (HEAD), so those changes would be left
out of the archive silently. Choose one:

  git add -A && git commit      package what you have
  --from-worktree               package the working tree as it is now
  --allow-dirty                 package HEAD anyway, excluding the changes

Uncommitted:
EOF
    git status --short >&2
    exit 1
  fi
  echo "WARNING: working tree is dirty; packaging HEAD, which excludes those changes." >&2
fi

SUBMODULE_SHA="$(git -C MPRA-predictor rev-parse HEAD)"
SUBMODULE_URL="$(git config --file .gitmodules submodule.MPRA-predictor.url || echo 'unknown')"

if [ "$SOURCE" = "HEAD" ]; then
  VERSION="$(git describe --always --dirty 2>/dev/null || git rev-parse --short HEAD)"
else
  VERSION="worktree-$(date +%Y%m%d)"
fi
NAME="HIV-MPRA-${VERSION}"
[ -n "$OUTPUT" ] || OUTPUT="dist/${NAME}.zip"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
DEST="$STAGE/$NAME"
mkdir -p "$DEST"

echo "Building $OUTPUT"
echo "  source      : $SOURCE"
echo "  submodule   : $SUBMODULE_SHA"
echo

# --- superproject ------------------------------------------------------------
echo "Collecting repository files..."
if [ "$SOURCE" = "HEAD" ]; then
  git archive --format=tar HEAD | tar -x -C "$DEST"
else
  # Tracked files plus untracked ones that are not ignored: what `git add -A`
  # would commit. -z/-0 so that spaces in names survive.
  set -o pipefail
  git ls-files -z --cached --others --exclude-standard \
    | tar --null --files-from=- -cf - \
    | tar -x -C "$DEST"
fi

# The submodule leaves behind an empty directory (HEAD) or a gitlink file.
rm -rf "$DEST/MPRA-predictor"
mkdir -p "$DEST/MPRA-predictor"

# --- submodule ---------------------------------------------------------------
echo "Collecting MPRA-predictor (submodule) files..."
git -C MPRA-predictor archive --format=tar HEAD | tar -x -C "$DEST/MPRA-predictor"

# A zip carries no git metadata, so record which commit this copy is.
cat > "$DEST/MPRA-predictor/SUBMODULE_VERSION.txt" <<EOF
This directory is a git submodule in the HIV-MPRA repository. In this archive
its files have been included directly, because a zip cannot carry a submodule.

  source: $SUBMODULE_URL
  commit: $SUBMODULE_SHA

To obtain it as a submodule instead:

  git clone --recursive $(git config --get remote.origin.url 2>/dev/null || echo '<repository URL>')
EOF

# --- verify ------------------------------------------------------------------
echo "Verifying..."
FAIL=0
check() { # path, description
  if [ -e "$DEST/$1" ]; then
    echo "  [ OK ] $2"
  else
    echo "  [FAIL] $2 — missing $1"; FAIL=1
  fi
}
refuse() { # path, description
  if [ -e "$DEST/$1" ]; then
    echo "  [FAIL] $2 — $1 must not be in the archive"; FAIL=1
  else
    echo "  [ OK ] $2"
  fi
}

check README.md                        "top-level README"
check LICENSE                          "license"
check MPRA-predictor/pyproject.toml    "CREST source present"
check MPRA-predictor/mpra_predictor    "CREST package present"
check MPRA-pipeline/README.md          "pipeline present"
check Analysis/README.md               "analyses present"
check demo/run_demo.sh                 "demo present"
check demo/data                        "demo dataset present"
refuse manuscript                      "manuscript excluded"
refuse demo/output                     "demo output excluded"

PRED_FILES="$(find "$DEST/MPRA-predictor" -type f | wc -l)"
if [ "$PRED_FILES" -lt 5 ]; then
  echo "  [FAIL] MPRA-predictor holds only $PRED_FILES file(s)"; FAIL=1
else
  echo "  [ OK ] MPRA-predictor holds $PRED_FILES files"
fi

if [ "$FAIL" -ne 0 ]; then
  echo >&2
  echo "Archive not written: the checks above failed." >&2
  exit 1
fi

# --- write -------------------------------------------------------------------
mkdir -p "$(dirname "$OUTPUT")"
rm -f "$OUTPUT"
OUT_ABS="$(cd "$(dirname "$OUTPUT")" && pwd)/$(basename "$OUTPUT")"
( cd "$STAGE" && zip -r -q "$OUT_ABS" "$NAME" )

echo
echo "=============================================================="
echo "Wrote $OUTPUT"
echo "  $(unzip -l "$OUT_ABS" | tail -1 | awk '{print $2}') files, $(du -h "$OUT_ABS" | cut -f1) compressed"
echo "  top-level directory: $NAME/"
echo "=============================================================="
