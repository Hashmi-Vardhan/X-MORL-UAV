#!/usr/bin/env bash
# Run from a clean checkout. Fitting overwrites the tracked model and run files.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "${1:-}" == "--retrain" ]]; then bash train.sh; fi
for suite in grid city storm; do python -m xmorl.evaluate "$suite"; done
python -m xmorl.physics
python -m xmorl.analysis
python -m xmorl.sensitivity
python -m xmorl.proof | tee results/proof.txt
python -m xmorl.replay
python -m xmorl.plots
python -m pytest -q
python -c "import typst; typst.compile('paper/X-MORL.typ',output='paper/X-MORL.pdf',root='.')"
