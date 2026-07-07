#!/bin/bash
set -x
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate pytorch
cd /data/home/202412012250/lga_mvp
echo '=== waiting for domain_fine remaining (plain_replay + lgnsp_only) to finish ===' ; date
while pgrep -f '[r]erun_domain_fine_remaining' > /dev/null; do
  sleep 60
done
echo '=== training done, starting E5 domain_fine geometry analysis ===' ; date
python -u run_geometry_e5.py --protocol domain_fine --data_root /data/home/202412012250/data --base_model /data/home/202412012250/models/Qwen2.5-VL-7B-Instruct --checkpoint_dir ./checkpoints_ewc_domain_fine --ewc_results results_ewc_domain_fine.npz > /data/home/202412012250/logs/e5_domain_fine.log 2>&1
echo '=== ALL DONE (E5 domain_fine) ===' ; date
