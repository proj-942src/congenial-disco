#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=/data/home/202412012250/models/Qwen2.5-VL-7B-Instruct
DATA=/data/home/202412012250/data
INFLORA_LAYERS="backbone.base_model.model.model.language_model.layers.10.self_attn.q_proj backbone.base_model.model.model.language_model.layers.20.self_attn.q_proj"

# Wait for E6 (currently running) to finish before touching the single GPU.
echo "=== waiting for E6 to finish ===" ; date
while pgrep -f '[r]erun_e6_lgnsp_only' > /dev/null; do
  sleep 60
done
echo "=== E6 done, starting domain_fine (6-stage) sweep ===" ; date

echo "=== [1/4] naive domain_fine ===" ; date
python -u train.py --method naive --protocol domain_fine --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --checkpoint_dir ./checkpoints_naive_domain_fine > /data/home/202412012250/logs/rerun_naive_domain_fine.log 2>&1

echo "=== [2/4] ewc domain_fine ===" ; date
python -u train.py --method ewc --protocol domain_fine --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --checkpoint_dir ./checkpoints_ewc_domain_fine > /data/home/202412012250/logs/rerun_ewc_domain_fine.log 2>&1

echo "=== [3/4] inflora domain_fine ===" ; date
python -u train.py --method inflora --protocol domain_fine --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --inflora_layers $INFLORA_LAYERS --checkpoint_dir ./checkpoints_inflora_domain_fine > /data/home/202412012250/logs/rerun_inflora_domain_fine.log 2>&1

echo "=== [4/4] lgnsp (full LGA) domain_fine ===" ; date
python -u train.py --method lgnsp --protocol domain_fine --data_root $DATA --base_model $MODEL --epochs_per_task 3 --batch_size 2 --seed 42 --anchor_strategy high_jacobian_norm --anchor_k 10 --checkpoint_dir ./checkpoints_lgnsp_domain_fine > /data/home/202412012250/logs/rerun_lgnsp_domain_fine.log 2>&1

echo "=== ALL DONE (domain_fine sweep) ===" ; date
