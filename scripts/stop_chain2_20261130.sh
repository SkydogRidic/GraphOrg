#!/usr/bin/env bash
# 停链 v2（11-30 L12cg 病理处置）：杀链 bash → 杀 driver 树 → 杀四台 trainer → 杀 server → tc off → 状态
# 教训固化：上次 kill -TERM -<echo的pid> 未命中进程组（setsid 语义），孤儿 driver 续跑 655s 写出坏快照。
# 本次显式按 cmdline 模式逐层清（方括号防自匹配）。
set -u
cd /root/LeapGNN-Advanced
echo "--- kill chain bash ---"
pkill -f 'matrix_chain_[2]0261130'; sleep 1
echo "--- kill driver tree (timeout/cluster_matrix run/clients_start) ---"
pkill -f 'timeout 5400 bash scripts/cluster_matrix[.]sh'; pkill -f 'timeout 420 bash scripts/cluster_matrix[.]sh'
pkill -f 'cluster_matrix[.]sh run'; pkill -f 'clients_star[t].py'; sleep 1
echo "--- kill trainers on 4 nodes ---"
for ip in 192.168.16.2 192.168.16.3 192.168.16.4 192.168.16.5; do
  if [ "$ip" = "192.168.16.2" ]; then
    pkill -9 -f "spawn_[m]ain"; pkill -9 -f "trainers/[d]ist_"; true
  else
    ssh root@$ip 'pkill -9 -f "spawn_[m]ain"; pkill -9 -f "trainers/[d]ist_"; true'
    sleep 1
  fi
done
echo "--- servers kill + tc off + status ---"
bash scripts/cluster_matrix.sh kill
bash scripts/cluster_matrix.sh tc off
bash scripts/cluster_matrix.sh status
echo "--- 隔离 L12cg_s43 坏快照 ---"
[ -d artifacts/cluster_run_2026-11-30/L12cg_s43 ] && mv artifacts/cluster_run_2026-11-30/L12cg_s43 artifacts/cluster_run_2026-11-30/L12cg_s43_garbage_hang && echo moved
echo "--- 残留进程检查（应为空） ---"
ps -ef | grep -E "matrix_chai[n]|cluster_matri[x]|clients_star[t]" | head -5
echo "stop_chain2 done"
