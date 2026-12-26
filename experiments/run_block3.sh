#!/usr/bin/env bash
# One command for the whole Block 3 experiment on BUSI:
#   1. builds dataset/busi/*.npy from Dataset_BUSI.zip / dataset/busi_raw if they are missing,
#   2. trains the MVP-CBM baseline and Res-CG v4 on 5 folds x 3 seeds (30 runs, ~7.5 h on one RTX 3090),
#   3. prints the comparison tables and writes them to experiments/results_block3.txt.
#
# Usage:  bash experiments/run_block3.sh [gpu]
# Optional environment variables:
#   FOLDS="0 1 2 3 4"  SEEDS="0 1 2"  VARIANTS="baseline rescg4"  PY=/path/to/python
#   EPOCHS=2  (quick smoke test only; the default is the paper's 100 epochs)
# Runs that already have checkpoint/busi/<name>/result.json are skipped, so the script can be
# stopped and started again; when everything is trained it only prints the tables.
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=${1:-0}
FOLDS=${FOLDS:-0 1 2 3 4}
SEEDS=${SEEDS:-0 1 2}
VARIANTS=${VARIANTS:-baseline rescg4}

# Python of the mvpcbm conda env (the system python lacks tensorboard / open_clip).
if [ -z "${PY:-}" ]; then
  if python -c "import tensorboard, open_clip" 2>/dev/null; then
    PY=python
  elif command -v conda >/dev/null && [ -x "$(conda info --base)/envs/mvpcbm/bin/python" ]; then
    PY="$(conda info --base)/envs/mvpcbm/bin/python"
  else
    echo "No python with tensorboard + open_clip found: activate the mvpcbm env or set PY=..."; exit 1
  fi
fi
echo "python: $PY | gpu: $GPU | folds: $FOLDS | seeds: $SEEDS | variants: $VARIANTS"

# 1. Data
if [ ! -f dataset/busi/dataList.npy ]; then
  if [ ! -d dataset/busi_raw/Dataset_BUSI_with_GT ]; then
    [ -f Dataset_BUSI.zip ] || { echo "Put Dataset_BUSI.zip in the repo root"; exit 1; }
    mkdir -p dataset/busi_raw && unzip -q Dataset_BUSI.zip -d dataset/busi_raw
  fi
  "$PY" dataset_utils/build_busi_npy.py --src dataset/busi_raw/Dataset_BUSI_with_GT --dst dataset/busi/ --size 256
fi

# 2. Training
mkdir -p experiments/logs
total=0; for f in $FOLDS; do for s in $SEEDS; do for v in $VARIANTS; do total=$((total+1)); done; done; done
n=0
for fold in $FOLDS; do
  for seed in $SEEDS; do
    for variant in $VARIANTS; do
      n=$((n+1))
      case $variant in
        baseline) extra="--save-light" ;;            # official MVP-CBM
        rescg)    extra="--rescg --save-light" ;;    # Block 3 v1
        rescg4)   extra="--rescg4 --save-light" ;;   # Block 3 v4 (final)
        *) echo "unknown variant $variant (use baseline, rescg, rescg4)"; exit 1 ;;
      esac
      if [ "$fold" = 2 ]; then name=${variant}_seed${seed}; else name=${variant}_f${fold}_seed${seed}; fi
      if [ -f checkpoint/busi/$name/result.json ]; then echo "[$n/$total] skip $name (done)"; continue; fi
      echo "[$n/$total] train $name  $(date '+%F %T')"
      if ! "$PY" train_mvpcbm.py -d busi --data-path ./dataset/busi/ --gpu "$GPU" \
             --seed "$seed" --flag "$fold" -u "$name" $extra ${EPOCHS:+-e $EPOCHS} > experiments/logs/$name.log 2>&1; then
        echo "FAILED $name, last lines of experiments/logs/$name.log:"; tail -20 experiments/logs/$name.log; exit 1
      fi
      grep -h "grad check" experiments/logs/$name.log || true
      "$PY" -c "import json; r=json.load(open('checkpoint/busi/$name/result.json')); print('    val BMAC %.2f | test BMAC %.2f ACC %.2f (epoch %d)' % (r['val_BMAC'], r['test_BMAC'], r['test_ACC'], r['epoch']))"
    done
  done
done

# 3. Results
others=$(for v in $VARIANTS; do if [ "$v" != baseline ]; then echo -n "$v "; fi; done)
"$PY" experiments/compare_5fold.py --folds $FOLDS --seeds $SEEDS --out experiments/results_block3.txt -- $others
