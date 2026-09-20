#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$ROOT/../.venv/bin/python"; fi

"$PY" scripts/infer_univhh.py \
  --ckpt_dir checkpoints/IgBert_345_rerun/best_model \
  --palm_type IgBert \
  --seed 345 \
  --data_root clean/vhhhold_locked/data \
  --antigen_embedding_path clean/vhhhold_locked/data/NBbench-antigen-embeddings.pt \
  --output_dir outputs/infer_IgBert_345 \
  --per_device_eval_batch_size 64
