#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct
DATA=/data/home/202412012250/data
INFLORA_LAYERS="backbone.base_model.model.model.language_model.layers.10.self_attn.q_proj backbone.base_model.model.model.language_model.layers.20.self_attn.q_proj"

echo "=== [1/10] naive domain ===" ; date
python -u train.py --method naive --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --checkpoint_dir ./checkpoints_naive_domain > /data/home/202412012250/logs/rerun_naive_domain.log 2>&1

echo "=== [2/10] ewc domain ===" ; date
python -u train.py --method ewc --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --checkpoint_dir ./checkpoints_ewc_domain > /data/home/202412012250/logs/rerun_ewc_domain.log 2>&1

echo "=== [3/10] inflora domain ===" ; date
python -u train.py --method inflora --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --inflora_layers $INFLORA_LAYERS --checkpoint_dir ./checkpoints_inflora_domain > /data/home/202412012250/logs/rerun_inflora_domain.log 2>&1

echo "=== [4/10] lgnsp (full LGA) domain ===" ; date
python -u train.py --method lgnsp --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k 10 --checkpoint_dir ./checkpoints_lgnsp_domain > /data/home/202412012250/logs/rerun_lgnsp_domain.log 2>&1

echo "=== [5/10] ablation1 no_nsp domain ===" ; date
python -u train.py --method lgnsp --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k 10 --no_nsp --run_tag _no_nsp > /data/home/202412012250/logs/rerun_no_nsp_domain.log 2>&1

echo "=== [6/10] ablation2 no_las domain ===" ; date
python -u train.py --method lgnsp --protocol domain --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy random --anchor_k 10 --run_tag _no_las > /data/home/202412012250/logs/rerun_no_las_domain.log 2>&1

echo "=== [7/10] naive resolution ===" ; date
python -u train.py --method naive --protocol resolution --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --checkpoint_dir ./checkpoints_naive_resolution > /data/home/202412012250/logs/rerun_naive_resolution.log 2>&1

echo "=== [8/10] ewc resolution ===" ; date
python -u train.py --method ewc --protocol resolution --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --checkpoint_dir ./checkpoints_ewc_resolution > /data/home/202412012250/logs/rerun_ewc_resolution.log 2>&1

echo "=== [9/10] inflora resolution ===" ; date
python -u train.py --method inflora --protocol resolution --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --inflora_layers $INFLORA_LAYERS --checkpoint_dir ./checkpoints_inflora_resolution > /data/home/202412012250/logs/rerun_inflora_resolution.log 2>&1

echo "=== [10/10] lgnsp (full LGA) resolution ===" ; date
python -u train.py --method lgnsp --protocol resolution --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k 10 --checkpoint_dir ./checkpoints_lgnsp_resolution > /data/home/202412012250/logs/rerun_lgnsp_resolution.log 2>&1

echo "=== ALL DONE ===" ; date
