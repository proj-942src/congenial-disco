#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct
DATA=/data/home/202412012250/data

for K in 1 2 5; do
  echo "=== [k=$K] full LGA (LG-NSP+LAS) domain ===" ; date
  python -u train.py --method lgnsp --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k $K --run_tag _k${K} > /data/home/202412012250/logs/rerun_lgnsp_k${K}_domain.log 2>&1

  echo "=== [k=$K] plain replay (no_nsp, random anchors) domain ===" ; date
  python -u train.py --method lgnsp --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy random --anchor_k $K --no_nsp --run_tag _pure_replay_k${K} > /data/home/202412012250/logs/rerun_pure_replay_k${K}_domain.log 2>&1
done

echo "=== ALL DONE (anchor_k sweep) ===" ; date
