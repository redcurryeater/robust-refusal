#!/usr/bin/env bash
cd "$(dirname "$0")/.."
WAIT_PID=${1:-}
STOP_AFTER_MIN=${STOP_AFTER_MIN:-360}
LOG=pilot.log
say() { echo "== supervisor: $* $(date +%H:%M)" >> $LOG; }

if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
say "start"

swept=""
for arm in ours m4 refat deeprefusal; do
  if [ -f pilot/.select_$arm.done ] || ARMS=$arm bash scripts/pilot.sh sweep >> $LOG 2>&1; then
    swept="$swept $arm"
  else
    say "ARM_FAILED sweep $arm"
  fi
done

evaluated=""
for arm in $swept; do
  if ARMS=$arm bash scripts/pilot.sh evaluate >> $LOG 2>&1; then
    evaluated="$evaluated $arm"
  else
    say "ARM_FAILED evaluate $arm"
  fi
done

if [ -n "$evaluated" ]; then
  ARMS="${evaluated# }" bash scripts/pilot.sh judge >> $LOG 2>&1 || say "judge stage failed"
fi
say "SUPERVISOR_DONE swept=[$swept] evaluated=[$evaluated]; stopping the instance in $STOP_AFTER_MIN min (cancel: sudo shutdown -c)"
sudo shutdown -h +"$STOP_AFTER_MIN"
