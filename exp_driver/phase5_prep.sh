#!/usr/bin/env bash
# P5-prep：ogbn-proteins 转换 → 预处理 → metis/wmetis/louvain 预生成 → 分发 → md5 校验
# zip 已 8 并发下载至 dist/repgnn_data/ogbn_proteins.zip（225MB，完整性已验）
source /root/exp_driver/common.sh
cd "$REPO"
DS=./dist/repgnn_data/ogbn_proteins0

echo "=== [1] ogb_fmt 转换 $(date '+%T')"
"$PY" src/data/ogb_fmt.py -n ogbn-proteins -p ./dist/repgnn_data -l 0 2>&1 | tee "$LOGROOT/proteins_ogb_fmt.log" | tail -5
ls -la "$DS"/ || { echo "FATAL: 转换产物不存在"; exit 1; }

echo "=== [2] preprocess（划分生成）$(date '+%T')"
"$PY" src/data/preprocess.py --ppfile pp.txt --directed --gen-set --dataset "$DS" --seed 2022 2>&1 | tee "$LOGROOT/proteins_preprocess.log" | tail -5
ls "$DS"/ | tr '\n' ' '; echo

echo "=== [3] 4_metis 预生成（node0 一次，代替 4 台各算）$(date '+%T')"
"$PY" src/prepartition/metis.py --dataset "$DS" --partition 4 2>&1 | tee "$LOGROOT/proteins_metis_gen.log" | tail -3

echo "=== [4] 4_wmetis 预生成（--approx 64，guide §5.3 大图路线）$(date '+%T')"
"$PY" src/prepartition/wmetis.py --dataset "$DS" --partition 4 --approx 64 2>&1 | tee "$LOGROOT/proteins_wmetis_gen.log" | tail -8

echo "=== [5] louvain 社区缓存预生成 $(date '+%T')"
"$PY" -c "
import sys, time; sys.path.insert(0,'src')
import scipy.sparse as spsp
from micrograph.community import get_communities
ds = '$DS'
t0 = time.time()
c = get_communities(ds, 2, 1, 1.0, adj_coo=spsp.load_npz(ds+'/adj.npz'), rank=0)
print(f'louvain cache: nodes={c.shape[0]} n_comm={int(c.max())+1} 耗时={time.time()-t0:.0f}s')
" 2>&1 | tee "$LOGROOT/proteins_louvain_gen.log"

echo "=== [6] 分发数据集+分区+微图缓存到 peers $(date '+%T')"
for ip in $PEERS; do
  rsync -az "$REPO/dist/repgnn_data/ogbn_proteins0/" root@$ip:"$REPO/dist/repgnn_data/ogbn_proteins0/"
  echo "  $ip synced $(date '+%T')"
done

echo "=== [7] 4 台一致性 md5 $(date '+%T')"
for ip in $ALL4; do
  echo -n "  $ip: "
  ssh -o ConnectTimeout=5 root@$ip "cd $REPO/dist/repgnn_data/ogbn_proteins0 && md5sum adj.npz feat.npy dist_True/4_metis/*.npy dist_True/4_wmetis/*.npy micrograph/*.npy | md5sum"
done
echo "=== phase5-prep done $(date '+%T')"
