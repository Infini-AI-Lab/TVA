#!/bin/bash
# serial gate runner: gate the claims listed in gate_queue.txt one at a time (append names to the file to queue more)
cd "$(dirname "$0")"
touch gate_queue.txt gate_done.txt
while true; do
  k=$(comm -23 <(tr ' ' '\n' < gate_queue.txt | grep -v '^$' | sort -u) <(sort -u gate_done.txt) | head -1)
  [ -z "$k" ] && { sleep 60; continue; }
  while pgrep -f "python gate.py" >/dev/null; do sleep 30; done
  timeout 30000 ~/fpv/tva/.venv/bin/python gate.py "$k" >> gate_runs.log 2>&1
  echo "$k" >> gate_done.txt
done
