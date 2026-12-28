#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$ROOT/../.venv/bin/python"; fi

seed="${SEED:-345}"
for model in AntiBERTa2-CSSP ESM-2-650M ProtBert; do
  echo "UniVHH inference: ${model} seed=${seed}"
  "$PY" scripts/infer_univhh.py --palm_type "$model" --seed "$seed"
done
