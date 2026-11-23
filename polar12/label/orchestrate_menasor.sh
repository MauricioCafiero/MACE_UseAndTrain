#!/usr/bin/env bash
# Claim-aware local loop for Menasor. Unlike the remote orchestrators this
# runs ORCA directly on this machine (no ssh). It only ever picks stems that
# are unclaimed and not already complete, so it can never duplicate work that
# bruticus or abominus has in flight. When nothing is unclaimed it waits and
# re-checks rather than exiting, so it automatically picks up any job whose
# claim gets released (e.g. a remote batch that failed).
set -u
cd "$(dirname "$0")"
NB=/tmp/claude-1000/-home-cafierom-orca-calcs/47f27f5c-ee72-48b0-b380-7198be3b05f5/scratchpad/next_batch_menasor

release_claims() {
  python3 - <<PYEOF
import json, os
cf = "claims.json"
c = json.load(open(cf)) if os.path.exists(cf) else {}
for s in [l.strip() for l in open("${NB}.txt") if l.strip()]:
    c.pop(s, None)
json.dump(c, open(cf, "w"), indent=1)
PYEOF
}

while true; do
  python3 pick_batch.py 0.5 menasor > "${NB}.txt" 2> "${NB}.info"
  if [ ! -s "${NB}.txt" ]; then
    echo "menasor: no unclaimed work available -- waiting 10 min then re-checking"
    sleep 600
    continue
  fi
  cat "${NB}.info"
  echo "menasor: running $(tr '\n' ' ' < ${NB}.txt)"

  while read -r STEM; do
    [ -z "$STEM" ] && continue
    if grep -q "FINAL SINGLE POINT ENERGY" "orca/$STEM/$STEM.out" 2>/dev/null; then
      echo "menasor: SKIP $STEM (already done)"
      continue
    fi
    T0=$(date +%s)
    (
      cd "orca/$STEM" || exit 1
      export PATH="$HOME/software/orca_6_1_1:/usr/bin:$PATH"
      export LD_LIBRARY_PATH="$HOME/software/orca_6_1_1:${LD_LIBRARY_PATH:-}"
      export OMPI_MCA_hwloc_base_use_hwthreads_as_cpus=1
      export OMPI_MCA_rmaps_base_oversubscribe=1
      export OMPI_MCA_btl_vader_single_copy_mechanism=none
      "$HOME/software/orca_6_1_1/orca" "$STEM.inp" > "$STEM.out" 2> "$STEM.err" < /dev/null
    )
    echo "menasor: DONE $STEM rc=$? wall=$(( $(date +%s) - T0 ))s"
  done < "${NB}.txt"

  release_claims
  echo "menasor: batch complete"
done
