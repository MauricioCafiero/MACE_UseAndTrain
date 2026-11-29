#!/bin/bash
# One-time build of $W/envs/consolv on the racc login node (no GPU needed).
# micromamba, conda-forge only (login-node conda stalls; see ../fep/README.md):
# python 3.11 + PLUMED 2.10 kernel and wrapper, then MLISP's lock with CUDA jax 0.4.30
# (as MLISP/scripts/modal_train.py) and the vendored chemtrain/chemutils.
# Run detached: cd $W/consolv; nohup bash consolv_md/racc_build_env.sh > build_env.log 2>&1 < /dev/null &
set -eu
W=/scratch5/gaussian/io927423
C=$W/consolv
E=$W/envs/consolv
export MAMBA_ROOT_PREFIX=$W/mamba PYTHONNOUSERSITE=1 PIP_CACHE_DIR=$W/pipcache
echo "=== start $(date)"
$W/bin/micromamba create -y -p $E -c conda-forge --override-channels python=3.11 plumed=2.10 py-plumed git
grep -vE '^(jax==|jaxlib==|dataclasses==)' $C/MLISP/requirements.lock.txt > $C/lock_cuda.txt
PATH=$E/bin:$PATH $E/bin/python -m pip install -r $C/lock_cuda.txt "jax[cuda12]==0.4.30" "jaxlib==0.4.30"
$E/bin/python -m pip install --no-deps -e $C/MLISP/third_party/chemtrain -e $C/MLISP/third_party/chemutils
PLUMED_KERNEL=$E/lib/libplumedKernel.so $E/bin/python -c "
import jax, jax_md, haiku, chemtrain, plumed, ase
print('jax', jax.__version__, 'haiku', haiku.__version__, 'ase', ase.__version__)
p = plumed.Plumed(); print('plumed kernel ok')"
echo "=== ENV_DONE $(date)"
