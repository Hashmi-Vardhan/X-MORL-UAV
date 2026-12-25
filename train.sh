#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m xmorl.learn fit
for kind in xmorl uniform raw single ppo sac; do
  for seed in 11 29 47; do
    echo "$kind $seed"
  done
done | xargs -n 2 -P "${JOBS:-3}" sh -c 'python -m xmorl.learn "$1" --seed "$2"' _
