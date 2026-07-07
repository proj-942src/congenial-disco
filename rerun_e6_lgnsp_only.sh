#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct
DATA=/data/home/202412012250/data

echo "=== [E6] LG-NSP-only (projection kept, no anchor replay) domain ===" ; date
python -u train.py --method lgnsp --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k 10 --no_replay --run_tag _lgnsp_only > /data/home/202412012250/logs/rerun_lgnsp_only_domain.log 2>&1

echo "=== ALL DONE (E6) ===" ; date
