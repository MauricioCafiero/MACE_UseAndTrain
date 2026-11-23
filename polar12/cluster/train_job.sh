#!/bin/bash -l
# polar12 fine-tune (POLAR-1-s, 6 A weights mapped exactly onto 12 A message passing)
# on one GPU, Young (young-ng Slurm) or racc. Same run_train12.py / checks as polar12/smoke.sh.
#
# $WORK mirrors the repo layout: polar12/{polar12_modules,run_train12,build_init}.py,
# polar12/polar1s_r12buf.model, polar12/cluster/data/*.xyz, data/omol25_spice20k_c_valid.xyz;
# stock POLAR-1-s in ~/.cache/mace/MACEPOLAR1SModel (build_init.py's reference).
# Env from the submission: PY (env python), WORK, NAME, MODE=smoke|train, EPOCHS, NPT,
# POLAR12_FREEZE=1 (train only the 12 A branch; foundation weights frozen),
# TRAIN_DIR (alternative split, e.g. polar12/cluster/data_comtout for the comt-held-out run).
# Resumable: --restart_latest picks up the last checkpoint after a preemption/timeout.
set -u
export PYTHONNOUSERSITE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$WORK" || exit 1
D=polar12/cluster/data
R=runs/$NAME
mkdir -p "$R"
echo "=== $NAME ($MODE) on $(hostname) $(date) freeze=${POLAR12_FREEZE:-0} ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || exit 1
# GPU memory trace (peak = max of column 2), every 10 s
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader -l 10 > "$R/gpu_mem.csv" &
SMI=$!

if [ "$MODE" = smoke ]; then
  TR=$D/smoke_train.xyz VA=$D/smoke_valid.xyz PT=$D/smoke_replay.xyz NPT=${NPT:-32} EPOCHS=1
  export POLAR12_DUMP_INIT=$R/init.model
else
  # TRAIN_DIR (default $D): where train/valid.xyz live, e.g. polar12/cluster/data_comtout; replay stays in $D
  TR=${TRAIN_DIR:-$D}/train.xyz VA=${TRAIN_DIR:-$D}/valid.xyz PT=$D/replay.xyz NPT=${NPT:-2000} EPOCHS=${EPOCHS:-20}
fi

$PY polar12/run_train12.py \
  --name="$NAME" --model=PolarMACE \
  --foundation_model=polar12/polar1s_r12buf.model --foundation_head=Default \
  --train_file="$TR" --valid_file="$VA" --pt_train_file="$PT" \
  --num_samples_pt="$NPT" --E0s=foundation \
  --device=cuda --num_workers=0 --default_dtype=float32 --save_cpu \
  --max_num_epochs="$EPOCHS" --batch_size=4 --valid_batch_size=4 --eval_interval=1 \
  --lr=1e-4 --energy_weight=100 --forces_weight=100 \
  --restart_latest \
  --work_dir="$R" --model_dir="$R" --log_dir="$R/logs" --checkpoints_dir="$R/chk" --results_dir="$R/results"
RC=$?
kill $SMI 2>/dev/null
echo "=== train exit $RC: $(date); peak GPU MiB: $(awk -F', ' '{gsub(/ MiB/,"",$2); if ($2>m) m=$2} END {print m}' "$R/gpu_mem.csv") ==="
[ $RC -eq 0 ] || { echo "!!! $NAME FAILED"; exit $RC; }

if [ "$MODE" = smoke ]; then
  # the model as built must be POLAR-1-s (float32 rounding), and the save must keep the extension
  $PY polar12/build_init.py s 4 "$R/init.model"
  $PY - "$R/$NAME.model" <<'EOF'
import sys, torch
sys.path.insert(0, "polar12")
import polar12_modules
m = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
assert type(m).__name__ == "PolarMACE", type(m)
assert "pt_head" in m.heads, m.heads
assert all(type(b).__name__ == "LongRangeNLInteraction" for b in m.interactions)
w = [float(b.conv_tp_weights_long.net[-1].weight.abs().max()) for b in m.interactions]
print(f"saved model OK: heads={m.heads} r_max={float(m.r_max)} new-branch |W_last|max={w}")
EOF
fi
echo "=== done $(date) ==="
