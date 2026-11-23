#!/bin/zsh
# CPU smoke of run_train12.py on POLAR-1-s: 8 train / 4 valid / 16 replay frames
# (20-40 atoms, from the centred spice20k OMol25 frames), 1 epoch, batch 2, 2 threads.
# Proves: the hook builds, the built model equals POLAR-1-s, training steps and saving work.
caffeinate -w $$ &
cd /Users/cafierom/python_mac/mace
PY=/Users/cafierom/python_mac/cafquant/.venv/bin/python
export KMP_DUPLICATE_LIB_OK=TRUE TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
S=polar12/smoke
mkdir -p $S
[[ -f polar12/polar1s_r12buf.model ]] || $PY polar12/build_init.py s 2

$PY -I - <<'EOF'
from ase.io import read, write
d = "/Users/cafierom/python_mac/mace/data/omol25_spice20k_c_"
tr = [a for a in read(d + "train.xyz", index=":") if 20 <= len(a) <= 40]
va = [a for a in read(d + "valid.xyz", index=":") if 20 <= len(a) <= 40]
s = "/Users/cafierom/python_mac/mace/polar12/smoke/"
write(s + "train.xyz", tr[:8]); write(s + "valid.xyz", va[:4]); write(s + "replay.xyz", tr[100:116])
print("smoke data:", len(tr[:8]), len(va[:4]), len(tr[100:116]))
EOF

echo "=== run_train12 smoke start: $(date) ==="
POLAR12_DUMP_INIT=$S/init.model /usr/bin/time -l $PY polar12/run_train12.py \
  --name=smoke --model=PolarMACE \
  --foundation_model=polar12/polar1s_r12buf.model --foundation_head=Default \
  --train_file=$S/train.xyz --valid_file=$S/valid.xyz --pt_train_file=$S/replay.xyz \
  --num_samples_pt=16 --E0s=foundation \
  --device=cpu --num_workers=0 --default_dtype=float32 --save_cpu \
  --max_num_epochs=1 --batch_size=2 --valid_batch_size=2 --eval_interval=1 \
  --energy_weight=10 --forces_weight=10 \
  --work_dir=$S --model_dir=$S --log_dir=$S/logs --checkpoints_dir=$S --results_dir=$S
echo "=== train exit $?: $(date) ==="

$PY polar12/build_init.py s 4 $S/init.model

# cafquant's post-fine-tune checks (polar_finetune.md) + the extension survived the save
$PY - <<'EOF'
import sys, torch
sys.path.insert(0, "/Users/cafierom/python_mac/mace/polar12")
import polar12_modules
m = torch.load("/Users/cafierom/python_mac/mace/polar12/smoke/smoke.model", map_location="cpu", weights_only=False)
assert type(m).__name__ == "PolarMACE", type(m)
assert "pt_head" in m.heads, m.heads
assert hasattr(m, "fukui_source_map") and hasattr(m, "coulomb_energy")
assert all(type(b).__name__ == "LongRangeNLInteraction" for b in m.interactions)
w = [float(b.conv_tp_weights_long.net[-1].weight.abs().max()) for b in m.interactions]
print(f"saved model OK: heads={m.heads} r_max={float(m.r_max)} new-branch |W_last|max={w}")
EOF
echo "=== smoke done: $(date) ==="
