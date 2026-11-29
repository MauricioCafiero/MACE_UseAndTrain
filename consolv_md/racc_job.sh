#!/bin/bash -l
# ConSolv + PLUMED WT-MetaD (run_consolv_metad.py) on one racc GPU (gpuscavenger).
# Same shape as polar12/cluster/train_job.sh.
#
# $WORK mirrors the local layout: consolv_md/run_consolv_metad.py, inputs/<xyz>,
# MLISP/{scripts,third_party,upstream,runs/<model>/{config.toml,params.pkl}}.
# Env from the submission: PY (env python), WORK, NAME, MODE=smoke|run, XYZ, SOLVENT (name=index),
# STEPS (smoke default 2000), DT (fs, default 1.0), EXTRA (more driver flags, e.g. the model).
# Resumable: if runs/<NAME>/md.traj exists the driver is called with --restart (preemption/timeout).
set -u
export PYTHONNOUSERSITE=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export PLUMED_KERNEL=$(dirname "$(dirname "$PY")")/lib/libplumedKernel.so
export MLISP=$WORK/MLISP  # staged copy (locally the driver finds ../../MLISP)
export CUDA_CACHE_PATH=$WORK/.nv_cache  # CUDA kernel cache on scratch, not ~/.nv (home quota)
cd "$WORK" || exit 1
R=runs/$NAME
mkdir -p "$R"
echo "=== $NAME ($MODE) on $(hostname) $(date) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || exit 1

[ "$MODE" = smoke ] && STEPS=${STEPS:-2000}
RESTART=
[ -f "$R/md.traj" ] && RESTART=--restart
$PY consolv_md/run_consolv_metad.py "$XYZ" --solvent "$SOLVENT" --steps "$STEPS" --dt "${DT:-1.0}" \
  --out "$R" $RESTART ${EXTRA:-}
RC=$?
echo "=== exit $RC: $(date) ==="
exit $RC
