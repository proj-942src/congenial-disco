#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct
DATA=/data/home/202412012250/data
INFLORA_LAYERS="backbone.base_model.model.model.language_model.layers.10.self_attn.q_proj backbone.base_model.model.model.language_model.layers.20.self_attn.q_proj"

echo "=== [1/4] naive resolution (complete ScreenSpot-Pro) ===" ; date
python -u train.py --method naive --protocol resolution --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --checkpoint_dir ./checkpoints_naive_resolution_v2 --run_tag _v2 > /data/home/202412012250/logs/rerun_naive_resolution_v2.log 2>&1

echo "=== [2/4] ewc resolution (complete ScreenSpot-Pro) ===" ; date
python -u train.py --method ewc --protocol resolution --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --checkpoint_dir ./checkpoints_ewc_resolution_v2 --run_tag _v2 > /data/home/202412012250/logs/rerun_ewc_resolution_v2.log 2>&1

echo "=== [3/4] inflora resolution (complete ScreenSpot-Pro) ===" ; date
python -u train.py --method inflora --protocol resolution --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --inflora_layers $INFLORA_LAYERS --checkpoint_dir ./checkpoints_inflora_resolution_v2 --run_tag _v2 > /data/home/202412012250/logs/rerun_inflora_resolution_v2.log 2>&1

echo "=== [4/4] lgnsp (full LGA) resolution (complete ScreenSpot-Pro) ===" ; date
python -u train.py --method lgnsp --protocol resolution --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k 10 --checkpoint_dir ./checkpoints_lgnsp_resolution_v2 --run_tag _v2 > /data/home/202412012250/logs/rerun_lgnsp_resolution_v2.log 2>&1

echo "=== ALL DONE (resolution complete-data rerun) ===" ; date
