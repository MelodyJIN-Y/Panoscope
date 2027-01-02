#!/bin/sh
# One zip that a biologist can install from: the program, the demo study and, when given, the practice data.
#   sh scripts/make_bundle.sh <out folder> [<folder made by evals/simulated_study>]
set -eu
root=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$1"; out=$(cd "$1" && pwd); sim=${2:+$(cd "$2" && pwd)}
b="$out/Panoscope"
[ ! -e "$b" ] && [ ! -e "$b.zip" ] || { echo "$b or its zip exists already. Move it away first." >&2; exit 1; }
mkdir -p "$b/data/studies" "$b/program"
cd "$root"
python=.venv/bin/python; [ -x "$python" ] || python=python3
"$python" -m pip wheel -q --no-deps -w "$b/program" .
# What they open is at the top and named for it. The installer writes "Open Panoscope" beside it.
cp scripts/bundle/install.command "$b/Install on Mac.command"; cp scripts/bundle/install.bat "$b/Install on Windows.bat"
cp scripts/bundle/start.command scripts/bundle/start.bat "$b/program/"; chmod +x "$b"/*.command
"$python" -m panoscope.ui.guide "$b/START HERE.html"
# Only what git holds: no store, note or decision of whoever makes this.
git archive HEAD data/studies/xenium_hbreast_sample1 | tar -x -C "$b"
if [ -n "$sim" ]; then
  mkdir -p "$b/practice/results"; cp -R "$sim/merged" "$b/practice/raw"; cp "$sim/truth.json" "$b/practice/answers.json"
  cp "$sim"/results/*.csv "$b/practice/results/"; rm -f "$b/practice/results/domain_of_cell.csv"     # an input, not a result
fi
(cd "$out" && zip -qry Panoscope.zip Panoscope)
du -h "$b.zip"
