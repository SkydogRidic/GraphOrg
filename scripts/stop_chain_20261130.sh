#!/usr/bin/env bash
# 停链 + 清场（11-30：修驱动假重试前止血）
set -u
cd /root/LeapGNN-Advanced
kill -TERM -41277 2>/dev/null
sleep 2
pkill -f 'matrix_chain_[2]0261130' 2>/dev/null
bash scripts/cluster_matrix.sh kill
bash scripts/cluster_matrix.sh tc off
bash scripts/cluster_matrix.sh status
echo "stop_chain done"
