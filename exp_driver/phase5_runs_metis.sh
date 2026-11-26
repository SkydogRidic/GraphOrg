#!/usr/bin/env bash
# P5a：proteins 4 节点 metis server → B0_p / A2_p（10ep，全部 border off）
source /root/exp_driver/common.sh
export SERVERS_NUM=
set_dataset ogbn_proteins0

kill_servers
echo "=== start 4-node metis servers (proteins) $(date '+%T')"
( cd "$DEPLOY" && "$PY" servers_start.py --dataset ogbn_proteins0 --partition_type metis ) 2>&1 | tee "$LOGROOT/servers_4n_proteins_metis.log"
wait_ports 4 || { echo "SERVERS FAILED to come up"; exit 1; }

run_client P_B0_khop_metis_10ep    3 10 "--micrograph khop -pt metis"
run_client P_A2_louvain_metis_10ep 3 10 "--micrograph louvain -pt metis --mg-border off"

echo "=== phase5a done $(date '+%T')"
