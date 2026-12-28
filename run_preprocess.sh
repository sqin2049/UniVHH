#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$ROOT/../.venv/bin/python"; fi

if [ "$#" -eq 0 ]; then set -- AntiBERTa2-CSSP ESM-2-650M ProtBert; fi
for palm in "$@"; do
  echo "==== preprocess ${palm} ===="
  "$PY" scripts/preprocess_clean_vhhbert.py \
    --clean-root clean/vhhhold_locked \
    --output-root clean/vhhhold_locked/data \
    --antigen-embeddings data/NBbench-antigen-embeddings.pt \
    --palm-type "$palm" \
    --tasks \
    CDRInfilling Paratope SARS-CoV-2 VRClassification hIL6 \
    nanobody_type polyreaction vhh_affinity-score thermo-tm
done
echo DONE
