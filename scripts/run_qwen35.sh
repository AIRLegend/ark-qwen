#!/usr/bin/env bash
# The whole Qwen3.5-0.8B pipeline on one 24 GB GPU (an RTX 4090 in the reported runs, about 6 GPU-hours):
# data, stage 1 (layer-wise attention transfer), stage 2 (end-to-end distillation), the router-only fine-tune
# that produced the released checkpoint, then the evaluations. From the repository root:
#
#     nohup bash scripts/run_qwen35.sh > runs/qwen35.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pip install -q -e ".[dev,eval]"
pip install -q flash-linear-attention || echo "WARN: no flash-linear-attention (slow DeltaNet fallback)"
python -m pytest -q tests/test_ark.py tests/test_cache.py
echo "PHASE install"

# 100M training + 2M validation tokens of FineWeb-Edu (validation first, disjoint).
[ -f data/full/train.bin ] || python -m ark.qwen35.prepare_data --train_tokens 1e8 --val_tokens 2e6 --out data/full
echo "PHASE data"

python -m ark.qwen35.train_stage1 --data data/full --seq_len 2048 --batch 4 --steps 12200 --out runs/stage1
python -m ark.qwen35.train_stage2 --init runs/stage1/ark.pt --data data/full --seq_len 2048 --batch 2 --grad_accum 2 \
  --steps 3000 --out runs/stage2
python -m ark.qwen35.train_router --init runs/stage2/ark.pt --data data/full --seq_len 2048 --batch 4 --steps 2000 \
  --out runs/router_ft  # trained at a 10% target; used at 30% below
echo "PHASE train"

# Matched-memory comparison with the baselines (StreamingLLM, random, SnapKV, ...) at 10% kept.
python -m ark.qwen35.evaluate --ark runs/stage2/ark.pt --data data/full --out runs/eval_stage2 \
  --lengths 2048,4096,8192,16384 --n_niah 25 --n_recall 300 --ppl_seqs 64
# The real compressed cache: long-context needles at keep 1 (= the original model) and keep 0.3, then memory/speed.
for keep in 1 0.3; do
  python -m ark.qwen35.evaluate --ark runs/router_ft/ark.pt --data data/full --out "runs/eval_cache_k$keep" \
    --keep "$keep" --min_budget 512 --variants cache --tasks niah --lengths 8192,16384,32768,65536 --n_niah 16 \
    --no_calibrate
done
python -m ark.qwen35.bench --ark runs/router_ft/ark.pt --keep 0.3 --lengths 8192,16384,32768,65536 --batches 1,8 \
  --n_decode 64 --out runs/bench_k30
echo "PHASE eval"
