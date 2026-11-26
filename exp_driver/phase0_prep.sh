#!/usr/bin/env bash
# P0：peer 旧目录清理 + imports 验证 + louvain/wmetis 产物预生成与分发
source /root/exp_driver/common.sh

echo "=== [0] peer 旧目录清理 $(date '+%T')"
for ip in $PEERS; do
  echo -n "  $ip: "
  ssh -o ConnectTimeout=5 root@$ip 'cd /root/LeapGNN-Advanced && rm -rf common data micrograph model prepartition rpc_client storage trainers utils "opening report" && ls | tr "\n" " " && echo'
done

echo "=== [1] imports 验证（4 台）$(date '+%T')"
for ip in $ALL4; do
  echo -n "  $ip: "
  ssh -o ConnectTimeout=5 root@$ip "cd $REPO && /root/miniconda3/envs/repgnn/bin/python -c \"import sys; sys.path.insert(0,'src'); import data; from model import gcn; from model.micrograph_nets import GCNMicrograph; from micrograph.community import get_communities; print('imports OK')\""
done

echo "=== [2] louvain 社区预生成（node0，~36s）$(date '+%T')"
cd "$REPO"
"$PY" -c "
import sys; sys.path.insert(0,'src')
import scipy.sparse as spsp
from micrograph.community import get_communities
ds = './dist/repgnn_data/ogbn_arxiv0'
c = get_communities(ds, 2, 1, 1.0, adj_coo=spsp.load_npz(ds+'/adj.npz'), rank=0)
import numpy as np
print('louvain cache: nodes=', c.shape[0], 'n_comm=', int(c.max())+1)
" 2>&1 | tee "$LOGROOT/louvain_gen.log"

echo "=== [3] 4-way wmetis 预生成（node0，~2min）$(date '+%T')"
"$PY" src/prepartition/wmetis.py --dataset ./dist/repgnn_data/ogbn_arxiv0 --partition 4 2>&1 | tee "$LOGROOT/wmetis_4way_gen.log"

echo "=== [4] 分发 micrograph 缓存 + 4_wmetis 分区到 peers $(date '+%T')"
for ip in $PEERS; do
  rsync -az "$REPO/dist/repgnn_data/ogbn_arxiv0/micrograph/" root@$ip:"$REPO/dist/repgnn_data/ogbn_arxiv0/micrograph/"
  rsync -az "$REPO/dist/repgnn_data/ogbn_arxiv0/dist_True/4_wmetis/" root@$ip:"$REPO/dist/repgnn_data/ogbn_arxiv0/dist_True/4_wmetis/"
  echo "  $ip synced"
done

echo "=== [5] 4 台分区/缓存一致性（md5 应逐台相同）$(date '+%T')"
for ip in $ALL4; do
  echo -n "  $ip: "
  ssh -o ConnectTimeout=5 root@$ip "cd $REPO/dist/repgnn_data/ogbn_arxiv0 && md5sum dist_True/4_wmetis/*.npy micrograph/*.npy | md5sum"
done
echo "=== phase0 done $(date '+%T')"
