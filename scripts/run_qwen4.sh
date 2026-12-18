#!/usr/bin/env bash
# The whole Qwen4 pipeline on one GPU with >= 96 GB (an RTX PRO 6000 in the reported runs):
# install, tests, training data, router training, evaluation. From the repository root:
#
#     nohup bash scripts/run_qwen4.sh > runs/qwen4.log 2>&1 &
#
# Each phase prints "PHASE <name>" when it ends. Override with STEPS, SETTINGS, TASKS.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pip install -q -e ".[dev]"
pip install -q flash-linear-attention || echo "WARN: no flash-linear-attention (slow DeltaNet fallback)"
echo "PHASE install"

python -m pytest -q tests/test_kernels.py tests/test_qwen4.py
echo "PHASE tests"

[ -f data/qwen4/train.npz ] || python -m ark.qwen4.data --n_train 1200 --n_val 100 --out data/qwen4
echo "PHASE data"

[ -f runs/q4_router/router.pt ] || python -m ark.qwen4.train --data data/qwen4 --steps "${STEPS:-800}" --out runs/q4_router
echo "PHASE train"

python -m ark.qwen4.evaluate --router runs/q4_router/router.pt --out runs/q4_eval \
  --settings "${SETTINGS:-original,ark,ark_fp8}" --tasks "${TASKS:-check,ppl,niah,ruler,longbench,hotpot,agree,math,bench}"
echo "PHASE eval"
