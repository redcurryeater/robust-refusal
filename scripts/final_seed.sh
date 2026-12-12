#!/usr/bin/env bash
set -euo pipefail
cd ~/rr
arm=$1; seed=$2; T=.venv/bin/python; TEACHER=data/teacher/Qwen3.5-2B.jsonl
out=runs/final_${arm}_s${seed}
ok() { [ -f $out/model/config.json ] && $T -c "import json,sys; sys.exit(0 if json.load(open('$out/export_check.json'))['passes'] else 1)"; }
if [ ! -f evals/pilot_${arm}_s${seed}/untied/config.json ] && ! ok; then
  rm -rf $out
  case $arm in
    ours) $T src/train.py --teacher_data $TEACHER --condition dropout --p 0.5 --seed $seed --lr 3e-6 --loss kl --out $out ;;
    m4) $T src/train.py --teacher_data $TEACHER --condition dropout --p 0.5 --seed $seed --lr 3e-6 --loss ce --out $out ;;
    refat) $T src/refat.py --lr 6.7e-6 --seed $seed --out $out ;;
    deeprefusal) $T src/deeprefusal.py --lr 3e-4 --seed $seed --out $out ;;
  esac
  ok || { echo "export check failed for $out"; exit 5; }
fi
echo $out > pilot/selected_${arm}_s${seed}.txt
ARMS=${arm}_s${seed} bash scripts/pilot.sh evaluate
ARMS=${arm}_s${seed} bash scripts/pilot.sh judge
[ -f evals/pilot_${arm}_s${seed}/untied/config.json ] && rm -rf $out/model
