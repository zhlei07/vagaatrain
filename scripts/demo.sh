#!/bin/bash
# A network without a server on this machine: one trainer, one honest node and some cheats.
# Usage: CHEATS="poison forger" scripts/demo.sh <output directory> <rounds> [network rules]
set -eu
cd "$(dirname "$0")/.."
out=$1 rounds=$2; shift 2; mkdir -p "$out"
py=.venv/bin/python; export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
$py -m vagaatrain.cli start --local --beacon test --train --idle-after 0 --rounds "$rounds" --home "$out/trainer" "$@" > "$out/trainer.log" 2>&1 & main=$!
until [ -s "$out/trainer/link.txt" ]; do kill -0 $main; sleep 0.5; done
link=$(cat "$out/trainer/link.txt")
$py -m vagaatrain.cli join "$link" --local --idle-after 0 --rounds "$rounds" --home "$out/honest" > "$out/honest.log" 2>&1 &
for m in ${CHEATS-poison forger}; do $py scripts/cheat_node.py "$m" "$link" --rounds "$rounds" --home "$out/$m" > "$out/$m.log" 2>&1 & done
wait $main
