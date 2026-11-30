#!/usr/bin/env bash
# 2026-11-30 批次出发前自检（node0 上执行）——python import 部分（sys.path=src/，与 trainers 约定一致）
set -u
cd /root/LeapGNN-Advanced

CHK='import sys; sys.path.insert(0, "/root/LeapGNN-Advanced/src")
import data, torch
from model.micrograph_nets import GCNMicrograph
from micrograph.sampler import MicrographBatcher
print("OK cuda=", torch.cuda.is_available())'

echo "=== node0 ==="
/root/miniconda3/envs/repgnn/bin/python -c "$CHK" 2>&1 | tail -2

for ip in 192.168.16.3 192.168.16.4 192.168.16.5; do
  echo "=== $ip ==="
  timeout 60 ssh root@$ip "/root/miniconda3/envs/repgnn/bin/python -c '$CHK'" 2>&1 | tail -2
done
echo "=== import check done ==="
