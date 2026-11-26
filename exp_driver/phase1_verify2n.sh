#!/usr/bin/env bash
# P1：2 节点 metis server + E7/E8 基线复现校验（3ep，miss 应逐位=存档）
source /root/exp_driver/common.sh
export SERVERS_NUM=2

kill_servers
echo "=== start 2-node metis servers $(date '+%T')"
( cd "$DEPLOY" && "$PY" servers_start.py --dataset ogbn_arxiv0 --partition_type metis --servers_num 2 ) 2>&1 | tee "$LOGROOT/servers_2n_metis.log"
wait_ports 2 || { echo "SERVERS FAILED to come up"; exit 1; }

echo "=== 2_metis 分区一致性（.2 vs .3，md5 应相同）"
for ip in 192.168.16.2 192.168.16.3; do
  echo -n "  $ip: "
  ssh root@$ip "md5sum $REPO/dist/repgnn_data/ogbn_arxiv0/dist_True/2_metis/*.npy | md5sum"
done

run_client E7v_ddp_2n_3ep   0 3 ""
run_client E8v_jpgnn_2n_3ep 1 3 ""

echo "=== 校验目标：E7 miss=1267685/2521663=0.5027(2) | E8 miss=514587/2534773=0.2030"
echo "=== phase1 done $(date '+%T')"
