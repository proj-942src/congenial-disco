#!/bin/bash
set -x
echo '=== waiting for E5 domain_fine geometry analysis to finish ===' ; date
while pgrep -f '[r]un_geometry_e5' > /dev/null; do
  sleep 30
done
echo '=== E5 done, starting remaining domain_fine training runs ===' ; date
bash /data/home/202412012250/lga_mvp/rerun_domain_fine_remaining.sh
