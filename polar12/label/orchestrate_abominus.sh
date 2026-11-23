#!/usr/bin/env bash
# Autonomous loop: pick a ~3.5h batch of never-attempted jobs, run it on
# bruticus, wait for it to finish, copy results back, clean scratch, repeat.
set -u
cd "$(dirname "$0")"
SOCK=~/.ssh/sockets/abominus
HOST=x

check_other_activity() {
  # Flag any non-ORCA, non-desktop process owned by cafierom that's using
  # meaningful CPU -- most likely a python job the user started by hand.
  # Two samples a few seconds apart so a brief spike doesn't false-positive.
  ssh -o ControlPath="$SOCK" "$HOST" '
    for i in 1 2; do
      ps -eo pid,pcpu,pmem,etime,comm --no-headers
      sleep 3
    done
  ' < /dev/null | awk '{print $1}' | sort | uniq -c | awk '$1>=2{print $2}' > /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/persistent_pids_abom.txt
  ssh -o ControlPath="$SOCK" "$HOST" 'ps -eo pid,pcpu,pmem,etime,comm,args --no-headers' < /dev/null \
    | grep -viE 'orca_6_1_1|mpirun|firefox|gnome-|Xorg|pulseaudio|pipewire|systemd|claude|sshd?$|localsearch|snap|Isolated Web Co|gvfs|dbus|at-spi|ibus|xdg-|tracker|evolution|update-notifier|\bps\b|\bawk\b|\bgrep\b|\bsort\b|\buniq\b' \
    | awk -v pidfile=/tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/persistent_pids_abom.txt '
      BEGIN { while ((getline line < pidfile) > 0) keep[line]=1 }
      { if ($1 in keep && $2+0 > 15.0) print }
    '
}

while true; do
  RUNNING=$(ssh -o ControlPath="$SOCK" "$HOST" 'ps -ef | grep -iE "orca_6_1_1/orca " | grep -v grep' < /dev/null)
  if [ -n "$RUNNING" ]; then
    echo "bruticus busy (our own batch still running), waiting..."
    sleep 300
    continue
  fi

  OTHER=$(check_other_activity)
  if [ -n "$OTHER" ]; then
    echo "bruticus busy (other user activity detected, not ours):"
    echo "$OTHER"
    sleep 300
    continue
  fi

  python3 pick_batch.py 0.5 abominus > /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt 2> /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.info
  if [ ! -s /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt ]; then
    echo "pool exhausted -- nothing left to batch on bruticus"
    break
  fi
  cat /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.info
  echo "launching batch: $(cat /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt | tr '\n' ' ')"

  rm -rf /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/stage_abom
  mkdir -p /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/stage_abom
  while read -r s; do
    mkdir -p /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/stage_abom/$s
    cp "orca/$s/$s.xyz" /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/stage_abom/$s/
    sed "s/%pal nprocs 14 end/%pal nprocs 8 end/" "orca/$s/$s.inp" > /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/stage_abom/$s/$s.inp
  done < /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt

  scp -o ControlPath="$SOCK" /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt "$HOST:~/polar12/label/jobs.txt" < /dev/null
  ssh -o ControlPath="$SOCK" "$HOST" 'rm -rf ~/polar12/label/orca; mkdir -p ~/polar12/label/orca; rm -f ~/polar12/label/run_log.txt' < /dev/null
  scp -o ControlPath="$SOCK" -r /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/stage_abom/* "$HOST:~/polar12/label/orca/" < /dev/null

  ssh -o ControlPath="$SOCK" "$HOST" '
  cd ~/polar12/label
  nohup bash -c "
  export PATH=\"/home/cafierom/software/orca_6_1_1:/home/cafierom/anaconda3/envs/orca-mpi/bin:\$PATH\"
  export LD_LIBRARY_PATH=\"/home/cafierom/software/orca_6_1_1:/home/cafierom/anaconda3/envs/orca-mpi/lib:\${LD_LIBRARY_PATH:-}\"
  export ORCA=\"/home/cafierom/software/orca_6_1_1/orca\"
  bash /home/cafierom/polar12/run_scan_seq.sh /home/cafierom/polar12/label
  " < /dev/null > driver_stdout.log 2>&1 &
  disown
  ' < /dev/null

  TOTAL=$(wc -l < /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt)
  echo "batch launched ($TOTAL jobs), waiting for completion..."

  # Verify the driver actually started: run_log.txt must appear within 2 min.
  STARTED=0
  for i in $(seq 1 8); do
    sleep 15
    if ssh -o ControlPath="$SOCK" "$HOST" 'test -s ~/polar12/label/run_log.txt' < /dev/null; then
      STARTED=1; break
    fi
  done
  if [ "$STARTED" -ne 1 ]; then
    echo "ERROR: driver never started (no run_log.txt). Driver stdout:"
    ssh -o ControlPath="$SOCK" "$HOST" 'tail -5 ~/polar12/label/driver_stdout.log' < /dev/null
    python3 - <<RELEASE
import json, os
cf = "claims.json"
c = json.load(open(cf)) if os.path.exists(cf) else {}
for s in [l.strip() for l in open("/tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt") if l.strip()]:
    c.pop(s, None)
json.dump(c, open(cf, "w"), indent=1)
RELEASE
    echo "claims released; retrying in 5 min"
    sleep 300
    continue
  fi

  STALL=0
  LAST_DONE=-1
  while true; do
    sleep 300
    CUR_DONE=$(ssh -o ControlPath="$SOCK" "$HOST" 'grep -c DONE ~/polar12/label/run_log.txt 2>/dev/null' < /dev/null)
    CUR_DONE=${CUR_DONE:-0}
    if [ "$CUR_DONE" -ge "$TOTAL" ]; then
      echo "batch finished ($CUR_DONE/$TOTAL)"
      break
    fi
    # stall guard: no progress AND no orca process = something died
    if [ "$CUR_DONE" -eq "$LAST_DONE" ]; then
      ALIVE=$(ssh -o ControlPath="$SOCK" "$HOST" 'ps -ef | grep -iE "orca_6_1_1/orca " | grep -v grep' < /dev/null)
      if [ -z "$ALIVE" ]; then
        STALL=$((STALL+1))
        if [ "$STALL" -ge 2 ]; then
          echo "ERROR: batch stalled at $CUR_DONE/$TOTAL with no orca running -- abandoning batch"
          break
        fi
      else
        STALL=0
      fi
    else
      STALL=0
    fi
    LAST_DONE=$CUR_DONE
  done

  echo "copying back and cleaning scratch"
  COPIED=0
  while read -r s; do
    HAS_ENERGY=$(ssh -o ControlPath="$SOCK" "$HOST" "grep -l 'FINAL SINGLE POINT ENERGY' ~/polar12/label/orca/$s/$s.out 2>/dev/null" < /dev/null)
    if [ -n "$HAS_ENERGY" ]; then
      mkdir -p "orca/$s"
      scp -q -o ControlPath="$SOCK" "$HOST:~/polar12/label/orca/$s/$s.out" "$HOST:~/polar12/label/orca/$s/$s.engrad" "$HOST:~/polar12/label/orca/$s/$s.property.txt" "orca/$s/" < /dev/null 2>/dev/null
      COPIED=$((COPIED+1))
    else
      echo "WARNING: $s has no FINAL SINGLE POINT ENERGY, not copying"
    fi
  done < /tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt

  # record the newly-obtained real timings into extra_times.json
  python3 - <<PYEOF
import json, re
extra = json.load(open("extra_times.json"))
remote_log = """$(ssh -o ControlPath="$SOCK" "$HOST" 'cat ~/polar12/label/run_log.txt' < /dev/null)"""
for line in remote_log.splitlines():
    m = re.search(r"DONE \d+/\d+ (\S+) rc=(\d+) wall=(\d+)s", line)
    if m and int(m.group(2)) == 0:
        extra[m.group(1)] = int(m.group(3))
json.dump(extra, open("extra_times.json", "w"), indent=1)
PYEOF

  ssh -o ControlPath="$SOCK" "$HOST" 'cd ~/polar12/label/orca && for d in */; do rm -f "$d"*.gbw "$d"*.densities "$d"*.densitiesinfo "$d"*.bibtex; done' < /dev/null

    # release claims for this batch now that results are copied back
  python3 - <<PYEOF
import json, os
cf = "claims.json"
claims = json.load(open(cf)) if os.path.exists(cf) else {}
for s in [l.strip() for l in open("/tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_abom.txt") if l.strip()]:
    claims.pop(s, None)
json.dump(claims, open(cf, "w"), indent=1)
PYEOF

  echo "batch complete: ${COPIED}/${TOTAL} copied back"
done
