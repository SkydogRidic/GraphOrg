#!/usr/bin/env bash
# 11-30 修正：4_cmetis 分区从 γ2.0/nm0.5（本地 WSL 构建）重建为 γ1.0/nm0.5，
# 与存档 n=6 对照行（L12/L125/X2，默认 --louvain-resolution 1.0）同设置，消除 L125c vs L125 的 γ 混杂。
# 步骤：归档旧分区 → node0 重生成 → 完整性检查（4 文件/全覆盖/无重叠）→ 分发 peers → 四台 md5 核对。
set -euo pipefail
cd /root/LeapGNN-Advanced
PY=/root/miniconda3/envs/repgnn/bin/python
DS=dist/repgnn_data/ogbn_arxiv0
PART=$DS/dist_True/4_cmetis
ARCH=$DS/dist_True/4_cmetis_g2

echo "=== [1/5] 归档 γ2 分区 ==="
if [ -d "$ARCH" ]; then echo "归档目录已存在，跳过 mv"; else mv "$PART" "$ARCH"; fi
ls "$ARCH"

echo "=== [2/5] 重生成 γ1.0/nm0.5（layers=2 默认，读 louvain_r1.0_nmax256 缓存） ==="
time $PY -I src/prepartition/cmetis.py --dataset ./$DS --partition 4 --resolution 1.0 --nmax-mult 0.5

echo "=== [3/5] 完整性检查 ==="
$PY - "$PART" <<'EOF'
import sys, numpy as np, os
d = sys.argv[1]
files = sorted(f for f in os.listdir(d) if f.endswith('.npy'))
assert files == ['0.npy', '1.npy', '2.npy', '3.npy'], f'残缺分区: {files}'
parts = [np.load(os.path.join(d, f)) for f in files]
sizes = [len(p) for p in parts]
u = np.concatenate(parts)
n = 169343  # ogbn-arxiv 节点数
assert u.dtype == np.int64 or u.dtype == np.int32, f'dtype {u.dtype}'
assert len(u) == len(set(u.tolist())) == n, f'覆盖/重叠异常: total={len(u)} unique={len(set(u.tolist()))} n={n}'
assert u.min() >= 0 and u.max() < n, 'nid 越界'
print(f'OK: 4 文件齐全, sizes={sizes}, 覆盖 {n} 节点无重叠, imbalance={max(sizes)/min(sizes):.3f}')
EOF

echo "=== [4/5] 分发到 peers ==="
for ip in 192.168.16.3 192.168.16.4 192.168.16.5; do
  ssh root@$ip "rm -rf /root/LeapGNN-Advanced/$PART"
  rsync -az "$PART/" root@$ip:/root/LeapGNN-Advanced/$PART/
  echo "$ip 分发完成"
  sleep 1
done

echo "=== [5/5] 四台 md5 核对（4 个 npy 全查） ==="
for f in 0 1 2 3; do
  echo "--- $f.npy ---"
  md5sum "$PART/$f.npy" | awk '{print $1}'
  for ip in 192.168.16.3 192.168.16.4 192.168.16.5; do
    ssh root@$ip "md5sum /root/LeapGNN-Advanced/$PART/$f.npy" | awk '{print $1}'
    sleep 1
  done
done

echo "=== 附带核对：louvain_r1.0_nmax256 缓存四台在位（训练默认 γ1 要读它） ==="
for ip in 192.168.16.2 192.168.16.3 192.168.16.4 192.168.16.5; do
  if [ "$ip" = "192.168.16.2" ]; then
    md5sum $DS/micrograph/louvain_r1.0_nmax256.npy
  else
    ssh root@$ip "md5sum /root/LeapGNN-Advanced/$DS/micrograph/louvain_r1.0_nmax256.npy"
    sleep 1
  fi
done
echo "=== fix_cmetis_g1 完成 ==="
