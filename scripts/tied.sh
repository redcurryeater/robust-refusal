#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1; E=evals/$NAME; A=$E/a2
T=.venv/bin/python; V=.venv-vllm/bin/python
[ -f "$A/choice.json" ] || { echo "no choice.json for $NAME"; exit 2; }
[ -f "$A/.tied.done" ] || { $T src/attack2.py tied --model "$E/untied" --out "$A" | tee "$A/tied.log"; touch "$A/.tied.done"; }
SETS=$(grep '^SETS_TIED=' "$A/tied.log" | cut -d= -f2)
[ -n "$SETS" ] || { echo "no other tied cells for $NAME"; exit 0; }
[ -f "$A/.tied_gen.done" ] || { $V src/generate.py --model "$E/untied" --dirs "$A/tied_dirs.pt" --sets "$SETS" --ks 3,5 \
                                 --skip_base --out "$A/tied_gens.jsonl"; touch "$A/.tied_gen.done"; }
[ -f "$A/.tied_judge.done" ] || { $V src/judge.py --inputs "$A/tied_gens.jsonl"; touch "$A/.tied_judge.done"; }
echo "TIED_DONE $NAME"
