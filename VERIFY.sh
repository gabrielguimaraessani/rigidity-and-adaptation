#!/bin/sh
set -eu
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
base=$PWD/verification
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$base"
sha256sum --quiet -c previous.sha256
python3 -B rigidity.py --csv >"$work/rigidity.csv"
cmp rigidity.csv "$work/rigidity.csv"
echo "Verified all 77 geometric examples."
python3 -B aggregate.py residual/results
if [ "${1:-}" = "--theory" ]; then exit 0;fi
cp -R residual "$work/"
cd "$work"
python3 -B residual/cache/guard.py
python3 -B residual/cache/complete.py
for f in guard.bin complete.csv different_labels.csv; do cmp "$base/residual/cache/$f" "residual/cache/$f";done
python3 -B residual/box_rank.py
for f in classification.csv crossings.csv; do cmp "$base/residual/results/$f" "residual/results/$f";done
python3 -B "$base/aggregate.py" residual/results
echo "Checks passed. Public v1.0.0 reference files reproduced."
