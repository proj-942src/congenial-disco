#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct
DATA=/data/home/202412012250/data

echo "=== [1/2] plain replay (no_nsp, random anchors) domain_fine ===" ; date
python -u train.py --method lgnsp --protocol domain_fine --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy random --anchor_k 10 --no_nsp --run_tag _pure_replay > /data/home/202412012250/logs/rerun_pure_replay_domain_fine.log 2>&1

echo "=== [2/2] LG-NSP-only (projection kept, no anchor replay) domain_fine ===" ; date
python -u train.py --method lgnsp --protocol domain_fine --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k 10 --no_replay --run_tag _lgnsp_only > /data/home/202412012250/logs/rerun_lgnsp_only_domain_fine.log 2>&1

echo "=== ALL DONE (domain_fine remaining) ===" ; date
