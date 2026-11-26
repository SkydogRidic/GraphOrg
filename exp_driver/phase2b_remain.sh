#!/usr/bin/env bash
# P2b：P2 中断后的剩余运行（A2/X1 + 1G 档 B0/A2 + X2）
# 前提：4n metis server 仍在运行；若已掉线则自动重启
source /root/exp_driver/common.sh
export SERVERS_NUM=

wait_ports 4 || {
  kill_servers
  echo "=== restart 4-node metis servers $(date '+%T')"
  ( cd "$DEPLOY" && "$PY" servers_start.py --dataset ogbn_arxiv0 --partition_type metis ) 2>&1 | tee "$LOGROOT/servers_4n_metis_restart.log"
  wait_ports 4 || { echo "SERVERS FAILED to come up"; exit 1; }
}

run_client A2_louvain_metis_10ep       3 10 "--micrograph louvain -pt metis --mg-border off"
run_client X1_louvain_metis_jpoff_10ep 3 10 "--micrograph louvain -pt metis --mg-border off --jp off"

tc_limit 1gbit
run_client B0_khop_metis_10ep_1G       3 10 "--micrograph khop -pt metis"
run_client A2_louvain_metis_10ep_1G    3 10 "--micrograph louvain -pt metis --mg-border off"
tc_clear

run_client X2_louvain_metis_borderon_10ep 3 10 "--micrograph louvain -pt metis --mg-border on"

echo "=== phase2b done $(date '+%T')"
