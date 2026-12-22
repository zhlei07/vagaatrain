#!/bin/bash
# One coordinator, two honest nodes and three dishonest ones, all on this machine.
# Usage: scripts/demo.sh <output directory> [extra coordinator options]
set -eu
cd "$(dirname "$0")/.."
out=$1; shift; mkdir -p "$out"
py=.venv/bin/python; export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
$py -m vagaatrain.cli serve --home "$out/coordinator" "$@" > "$out/coordinator.log" 2>&1 & main=$!
until [ -s "$out/coordinator/link.txt" ]; do kill -0 $main; sleep 1; done
link=$(cat "$out/coordinator/link.txt")
for n in 1 2; do $py -m vagaatrain.cli join "$link" --home "$out/honest$n" --idle-after 0 > "$out/honest$n.log" 2>&1 & done
for m in poison stale chunks; do $py scripts/cheat_node.py $m "$link" --home "$out/$m" > "$out/$m.log" 2>&1 & done
wait $main
