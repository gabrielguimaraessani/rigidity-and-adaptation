#!/bin/sh
set -eu
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp main.tex costs.pdf "$work"
(
 cd "$work"
 for pass in 1 2; do
  pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex >log.txt || { tail -40 log.txt;exit 1; }
 done
 if grep -E "Overfull|undefined references|Citation .* undefined" main.log; then exit 1;fi
)
cp "$work/main.pdf" main.pdf
