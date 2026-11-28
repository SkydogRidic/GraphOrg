#!/usr/bin/env bash
# proteins louvain nmax256 缓存预生成 + 分发（node0 执行；IP 从 test_config.yaml 读，换代际免改）
set -uo pipefail
cd /root/LeapGNN-Advanced
PY=/root/miniconda3/envs/repgnn/bin/python
mapfile -t IPS < <($PY -c "import yaml;print('\n'.join(yaml.safe_load(open('deploy/test_config.yaml'))['cluster_servers']))")
DS=/root/LeapGNN-Advanced/dist/repgnn_data/ogbn_proteins0
OUT=$DS/micrograph/louvain_r1.0_nmax256.npy
if [ ! -s "$OUT" ]; then
  echo "[$(date '+%F %T')] generating proteins nmax256 communities..."
  $PY -c "import sys;sys.path.insert(0,'src');import scipy.sparse as spsp;import data;from micrograph.community import get_communities;ds='$DS';adj=data.get_struct(ds);get_communities(ds,2,0.5,1.0,adj_coo=adj,rank=0);print('GEN_OK')" || { echo GEN_FAILED; exit 1; }
fi
ls -la "$OUT"
LOCAL=$(hostname -I | awk '{print $1}')
for ip in "${IPS[@]}"; do
  [ "$ip" = "$LOCAL" ] && continue
  rsync -az "$OUT" "root@$ip:/root/LeapGNN-Advanced/dist/repgnn_data/ogbn_proteins0/micrograph/" || { echo "RSYNC_FAILED $ip"; exit 1; }
  echo "distributed -> $ip"
done
echo "PROTEINS_NMAX256_READY $(date '+%F %T')"
