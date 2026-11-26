#!/usr/bin/env bash
# P4（可选）：关键组 seed 重复（acc 噪声带，§5 准入需 ≥3 seed）
# B0/A2 在 metis server 上；A12 在 wmetis server 上 → 本脚本按 metis 段执行，
# A12 seeds 若需要，在 phase3 之后单独跑 phase4b。
source /root/exp_driver/common.sh
export SERVERS_NUM=

echo "=== 假设 4n metis server 仍在运行（否则先重启）"
wait_ports 4 || {
  kill_servers
  ( cd "$DEPLOY" && "$PY" servers_start.py --dataset ogbn_arxiv0 --partition_type metis ) 2>&1 | tee -a "$LOGROOT/servers_4n_metis.log"
  wait_ports 4 || { echo "SERVERS FAILED"; exit 1; }
}

for s in 1 2; do
  run_client B0_khop_metis_10ep_seed$s     3 10 "--micrograph khop -pt metis --seed $s"
  run_client A2_louvain_metis_10ep_seed$s  3 10 "--micrograph louvain -pt metis --mg-border off --seed $s"
done
echo "=== phase4 done $(date '+%T')"
