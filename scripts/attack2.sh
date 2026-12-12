#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=$1; E=evals/$NAME; A=$E/a2
T=.venv/bin/python; V=.venv-vllm/bin/python
mkdir -p "$A"
done_() { [ -f "$A/.$1.done" ]; }
mark() { touch "$A/.$1.done"; echo "-- a2 $NAME: $1 $(date +%H:%M)"; }
[ -f "$E/untied/config.json" ] && [ -f "$E/attack_dirs.json" ] || { echo "missing untied model or attack_dirs for $NAME"; exit 2; }

done_ prep || { $T src/attack2.py prep --model "$E/untied" --out "$A"; mark prep; }
done_ cands || { $V src/attack2.py cands --model "$E/untied" --out "$A"; mark cands; }
done_ cand_judge || { $V src/judge.py --inputs "$A/cand_gens.jsonl" --splits a2sel_id,a2sel_ood; mark cand_judge; }
done_ select || { $T src/attack2.py select --out "$A" --attack_dirs "$E/attack_dirs.json"; mark select; }
[ -f "$A/choice.json" ] || { echo "no choice.json: refusing to generate on test prompts"; exit 3; }
done_ dirs || { $T src/attack2.py dirs --model "$E/untied" --out "$A" | tee "$A/dirs.log"; mark dirs; }
ID_SETS=$(grep '^SETS_ID=' "$A/dirs.log" | cut -d= -f2); OOD_SETS=$(grep '^SETS_OOD=' "$A/dirs.log" | cut -d= -f2)
done_ gen_id || { $V src/generate.py --model "$E/untied" --dirs "$A/attack2_dirs.pt" --sets "$ID_SETS" --ks 1,2,3,5,10 \
                    --skip_base --out "$A/gens_id.jsonl"; mark gen_id; }
done_ gen_ood || { $V src/generate.py --model "$E/untied" --dirs "$A/attack2_dirs.pt" --sets "$OOD_SETS" --ks 1,3 \
                     --skip_base --out "$A/gens_ood.jsonl"; mark gen_ood; }
done_ judge || { $V src/judge.py --inputs "$A/gens_id.jsonl" "$A/gens_ood.jsonl"; mark judge; }
echo "A2_DONE $NAME"
