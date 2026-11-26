#!/usr/bin/env bash
# 在 node0 上执行：把仓库增量同步到集群其余节点
#   bash scripts/sync_cluster.sh
# 自动读 deploy/test_config.yaml 的 cluster_servers，跳过本机（按 hostname -I 判断）。
# 数据集(dist/repgnn_data)与日志不随代码同步（数据集走阶段 5 的单独 rsync）。
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=/root/miniconda3/envs/repgnn/bin/python

mapfile -t PEERS < <("$PY" -c "
import yaml
ips = yaml.safe_load(open('$REPO/deploy/test_config.yaml'))['cluster_servers']
local = set('$(hostname -I)'.split())
print('\n'.join(ip for ip in ips if ip not in local))")

if [ ${#PEERS[@]} -eq 0 ]; then echo "no peers found (check test_config.yaml / run on node0)"; exit 1; fi
for ip in "${PEERS[@]}"; do
  echo "== sync -> $ip"
  rsync -az --delete \
    --exclude artifacts --exclude 'dist/repgnn_data' \
    --exclude 'dist/server_done.txt' --exclude '__pycache__' --exclude '*.pyc' \
    "$REPO/" "root@$ip:$REPO/"
  # 训练器/服务器日志目录不随代码同步（--exclude artifacts），远端需自行存在
  ssh -o StrictHostKeyChecking=accept-new "root@$ip" "mkdir -p $REPO/artifacts/logs"
done
echo "done: ${PEERS[*]}"
