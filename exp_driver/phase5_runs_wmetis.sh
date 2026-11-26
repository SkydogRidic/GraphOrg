#!/usr/bin/env bash
# P5b：proteins 4 节点 wmetis server → A1_p / A12_p（10ep，全部 border off）
source /root/exp_driver/common.sh
export SERVERS_NUM=
set_dataset ogbn_proteins0

kill_servers
echo "=== start 4-node wmetis servers (proteins) $(date '+%T')"
( cd "$DEPLOY" && "$PY" servers_start.py --dataset ogbn_proteins0 --partition_type wmetis ) 2>&1 | tee "$LOGROOT/servers_4n_proteins_wmetis.log"
wait_ports 4 || { echo "SERVERS FAILED to come up"; exit 1; }

run_client P_A1_khop_wmetis_10ep     3 10 "--micrograph khop -pt wmetis"
run_client P_A12_louvain_wmetis_10ep 3 10 "--micrograph louvain -pt wmetis --mg-border off"

echo "=== phase5b done $(date '+%T')"
