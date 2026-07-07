#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct
DATA=/data/home/202412012250/data
INFLORA_LAYERS="backbone.base_model.model.model.language_model.layers.10.self_attn.q_proj backbone.base_model.model.model.language_model.layers.20.self_attn.q_proj"

echo "=== [1/3] naive domain (dual_head) ===" ; date
python -u train.py --method naive --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --dual_head --run_tag _dualhead --checkpoint_dir ./checkpoints_naive_domain_dualhead > /data/home/202412012250/logs/rerun_naive_domain_dualhead.log 2>&1

echo "=== [2/3] inflora domain (dual_head) ===" ; date
python -u train.py --method inflora --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --inflora_layers $INFLORA_LAYERS --dual_head --run_tag _dualhead --checkpoint_dir ./checkpoints_inflora_domain_dualhead > /data/home/202412012250/logs/rerun_inflora_domain_dualhead.log 2>&1

echo "=== [3/3] lgnsp (full LGA) domain (dual_head) ===" ; date
python -u train.py --method lgnsp --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k 10 --dual_head --run_tag _dualhead --checkpoint_dir ./checkpoints_lgnsp_domain_dualhead > /data/home/202412012250/logs/rerun_lgnsp_domain_dualhead.log 2>&1

echo "=== ALL DONE (dual_head domain comparison) ===" ; date
