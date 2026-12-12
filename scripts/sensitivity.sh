#!/usr/bin/env bash
cd "$(dirname "$0")/.."
WAIT_PID=${1:-}
say() { echo "== sensitivity: $* $(date +%H:%M)" >> pilot.log; }
if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
sudo shutdown -c 2>/dev/null
say "start"
out=runs/pilot_refat_lr6e-5
if ! { [ -f $out/model/config.json ] && .venv/bin/python -c "import json,sys; sys.exit(0 if json.load(open('$out/export_check.json'))['passes'] else 1)" 2>/dev/null; }; then
  rm -rf $out
  .venv/bin/python src/refat.py --lr 6e-5 --seed 0 --out $out >> pilot.log 2>&1 || say "ReFAT 6e-5 training failed"
fi
if [ -f $out/model/config.json ]; then
  echo $out > pilot/selected_refat_lr6e-5.txt
  ARMS=refat_lr6e-5 bash scripts/pilot.sh evaluate >> pilot.log 2>&1 || say "ReFAT 6e-5 evaluation failed"
  ARMS=refat_lr6e-5 bash scripts/pilot.sh judge >> pilot.log 2>&1 || say "ReFAT 6e-5 judging failed"
fi
[ -f evals/base/capability_gens_rep.jsonl ] || .venv-vllm/bin/python src/capability_gen.py --model evals/base/untied \
  --out evals/base/capability_gens_rep.jsonl >> pilot.log 2>&1 || say "base repeat generation failed"
.venv-eval/bin/python src/aggregate_pilot.py > pilot/aggregate.out 2>&1 || say "aggregation failed"
say "SENSITIVITY_DONE; stopping the instance in 360 min (cancel: sudo shutdown -c)"
sudo shutdown -h +360
