#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export SWANLAB_MODE=offline
export SWANLAB_PROJECT="${SWANLAB_PROJECT:-univhh-sqrt-bs64-locked}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$ROOT/../.venv/bin/python"; fi

SEEDS=(234 345 456)
models=('IgBert' 'AntiBERTa2-CSSP' 'ESM-2-650M' 'ProtBert' 'VHHBERT')
datasets=(
    'CDRInfilling' 'Paratope' 'SARS-CoV-2' 'VRClassification' 'hIL6'
    'nanobody_type' 'polyreaction' 'vhh_affinity-score' 'thermo-tm'
)

for seed in "${SEEDS[@]}"; do
  for model in "${models[@]}"; do
    echo "UniVHH: ${model} seed=${seed}"
    "$PY" -m torch.distributed.run --nproc_per_node="${NPROC_PER_NODE:-8}" --master_port "$((RANDOM % 10000 + 10000))" \
        scripts/train_univhh.py \
        --datasets "${datasets[@]}" \
        --palm_type "${model}" \
        --data_root clean/vhhhold_locked/data \
        --antigen_embedding_path clean/vhhhold_locked/data/NBbench-antigen-embeddings.pt \
        --output_dir "outputs_2/main/${SWANLAB_PROJECT}/${model}_${seed}_rerun" \
        --per_device_train_batch_size 64 \
        --per_device_eval_batch_size 64 \
        --num_train_epochs 40 \
        --seed "${seed}" \
        --learning_rate 5e-4 \
        --eval_delay 10 \
        --early_stopping_patience 10 \
        --use_lora true \
        --use_dora true
  done
done
