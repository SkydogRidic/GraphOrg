#!/usr/bin/env bash
# P2：4 节点 metis server：E1/E2 校验(3ep) + B0/B0x/A2/X1(10ep) + 1G 档(B0/A2) + X2
source /root/exp_driver/common.sh
export SERVERS_NUM=

kill_servers
echo "=== start 4-node metis servers $(date '+%T')"
( cd "$DEPLOY" && "$PY" servers_start.py --dataset ogbn_arxiv0 --partition_type metis ) 2>&1 | tee "$LOGROOT/servers_4n_metis.log"
wait_ports 4 || { echo "SERVERS FAILED to come up"; exit 1; }

# —— 校验组（对齐 11-20 存档 E1/E2，3ep）——
run_client V1_ddp_4n_3ep    0 3  ""
run_client V2_jpgnn_4n_3ep  1 3  ""

# —— 矩阵组（10ep，不限速）——
run_client B0_khop_metis_10ep          3 10 "--micrograph khop -pt metis"
run_client B0x_khop_metis_jpoff_10ep   3 10 "--micrograph khop -pt metis --jp off"
run_client A2_louvain_metis_10ep       3 10 "--micrograph louvain -pt metis --mg-border off"
run_client X1_louvain_metis_jpoff_10ep 3 10 "--micrograph louvain -pt metis --mg-border off --jp off"

# —— 1Gbps 带宽档（主证据：带宽敏感性）——
tc_limit 1gbit
run_client B0_khop_metis_10ep_1G       3 10 "--micrograph khop -pt metis"
run_client A2_louvain_metis_10ep_1G    3 10 "--micrograph louvain -pt metis --mg-border off"
tc_clear

# —— 边界消融（border on，较重，放最后）——
run_client X2_louvain_metis_borderon_10ep 3 10 "--micrograph louvain -pt metis --mg-border on"

echo "=== 校验目标：V1 miss=1156859/1555269=0.7438 | V2 miss=672652/1599869=0.4204"
echo "=== phase2 done $(date '+%T')"
