#!/usr/bin/env bash
cd ~/rr
Q=pilot/queue; mkdir -p $Q
say() { echo "== queue: $* $(date +%H:%M)" >> final.log; }
sudo shutdown -c 2>/dev/null
say start
idle=0
while :; do
  job=""
  while IFS='|' read -r name cmd; do
    [ -z "$name" ] || [ "${name:0:1}" = "#" ] && continue
    [ -f $Q/$name.done ] || [ -f $Q/$name.failed ] || [ -f $Q/$name.running ] && continue
    job="$name|$cmd"; break
  done < $Q/jobs.txt
  if [ -z "$job" ]; then
    idle=$((idle + 1))
    [ $idle -ge 90 ] && { say "QUEUE_IDLE_90MIN; shutting down"; sudo shutdown -h now; exit 0; }
    sleep 60; continue
  fi
  idle=0; name=${job%%|*}; cmd=${job#*|}
  touch $Q/$name.running; say "begin $name"
  if bash -c "$cmd" >> final.log 2>&1; then touch $Q/$name.done; say "done $name"; else touch $Q/$name.failed; say "JOB_FAILED $name"; fi
  rm -f $Q/$name.running
done
