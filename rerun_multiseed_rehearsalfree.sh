#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct
DATA=/data/home/202412012250/data
INFLORA_LAYERS="backbone.base_model.model.model.language_model.layers.10.self_attn.q_proj backbone.base_model.model.model.language_model.layers.20.self_attn.q_proj"

for SEED in 123 2026; do
  echo "=== [seed=$SEED] naive domain (rehearsalfree table) ===" ; date
  python -u train.py --method naive --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed $SEED --run_tag _seed${SEED} > /data/home/202412012250/logs/rerun_naive_domain_seed${SEED}.log 2>&1

  echo "=== [seed=$SEED] ewc domain (rehearsalfree table) ===" ; date
  python -u train.py --method ewc --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed $SEED --run_tag _seed${SEED} > /data/home/202412012250/logs/rerun_ewc_domain_seed${SEED}.log 2>&1

  echo "=== [seed=$SEED] inflora domain (rehearsalfree table) ===" ; date
  python -u train.py --method inflora --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed $SEED --inflora_layers $INFLORA_LAYERS --run_tag _seed${SEED} > /data/home/202412012250/logs/rerun_inflora_domain_seed${SEED}.log 2>&1

  echo "=== [seed=$SEED] lgnsp rehearsal-free (no_replay) domain (rehearsalfree table) ===" ; date
  python -u train.py --method lgnsp --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed $SEED --anchor_strategy high_jacobian_norm --anchor_k 10 --no_replay --run_tag _rehearsalfree_seed${SEED} > /data/home/202412012250/logs/rerun_lgnsp_rehearsalfree_domain_seed${SEED}.log 2>&1
done

echo "=== ALL DONE (multiseed rehearsalfree table) ===" ; date
