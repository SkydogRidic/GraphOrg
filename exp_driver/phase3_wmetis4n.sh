#!/usr/bin/env bash
# P3：4 节点 wmetis server：A1/A12(10ep) + 1G 档
source /root/exp_driver/common.sh
export SERVERS_NUM=

kill_servers
echo "=== start 4-node wmetis servers $(date '+%T')"
( cd "$DEPLOY" && "$PY" servers_start.py --dataset ogbn_arxiv0 --partition_type wmetis ) 2>&1 | tee "$LOGROOT/servers_4n_wmetis.log"
wait_ports 4 || { echo "SERVERS FAILED to come up"; exit 1; }

echo "=== 4_wmetis 分区一致性（4 台 md5 应相同；phase0 已预生成分发）"
for ip in $ALL4; do
  echo -n "  $ip: "
  ssh root@$ip "md5sum $REPO/dist/repgnn_data/ogbn_arxiv0/dist_True/4_wmetis/*.npy | md5sum"
done

run_client A1_khop_wmetis_10ep     3 10 "--micrograph khop -pt wmetis"
run_client A12_louvain_wmetis_10ep 3 10 "--micrograph louvain -pt wmetis --mg-border off"

tc_limit 1gbit
run_client A1_khop_wmetis_10ep_1G     3 10 "--micrograph khop -pt wmetis"
run_client A12_louvain_wmetis_10ep_1G 3 10 "--micrograph louvain -pt wmetis --mg-border off"
tc_clear

echo "=== phase3 done $(date '+%T')"
