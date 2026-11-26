#!/usr/bin/env bash
# P5 全链：精确 ECC 重生成 4_wmetis → 分发 → P5a（metis 训练）→ P5b（wmetis 训练）
# 顺序执行避免 CPU 争抢污染墙钟数据
source /root/exp_driver/common.sh
cd "$REPO"
DS=./dist/repgnn_data/ogbn_proteins0

echo "=== [W1] approx64 分区移开存档，精确 ECC 重生成 4_wmetis $(date '+%T')"
mv "$DS/dist_True/4_wmetis" "$DS/dist_True/4_wmetis_approx64"
"$PY" src/prepartition/wmetis.py --dataset "$DS" --partition 4 2>&1 | tee "$LOGROOT/proteins_wmetis_exact_gen.log"

echo "=== [W2] 分发精确分区到 peers（先清旧的 approx64 版）$(date '+%T')"
for ip in $PEERS; do
  ssh -o ConnectTimeout=5 root@$ip "rm -rf $REPO/dist/repgnn_data/ogbn_proteins0/dist_True/4_wmetis"
  rsync -az "$DS/dist_True/4_wmetis/" root@$ip:"$REPO/dist/repgnn_data/ogbn_proteins0/dist_True/4_wmetis/"
  echo "  $ip synced"
done

echo "=== [W3] 4 台 4_wmetis md5 一致性 $(date '+%T')"
for ip in $ALL4; do
  echo -n "  $ip: "
  ssh -o ConnectTimeout=5 root@$ip "cd $REPO/dist/repgnn_data/ogbn_proteins0 && md5sum dist_True/4_wmetis/*.npy | md5sum"
done

echo "=== [W4] 精确重生成完成 $(date '+%T')，进入 P5a（metis server 训练）"
bash /root/exp_driver/phase5_runs_metis.sh

echo "=== P5a 完成 $(date '+%T')，进入 P5b（wmetis server 训练）"
bash /root/exp_driver/phase5_runs_wmetis.sh

echo "=== P5 全链完成 $(date '+%T')"
