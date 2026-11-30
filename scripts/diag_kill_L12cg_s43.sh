#!/usr/bin/env bash
# L12cg_s43 attempt2 挂死取证 + 只杀 trainer（保留 server，让链自动前进到下一行）
set -u
cd /root/LeapGNN-Advanced
echo "=== [1] node0 trainer 进程 ==="
pgrep -af "spawn_[m]ain" | head -5
echo "=== [2] USR1 栈转置 ==="
for p in $(pgrep -f "spawn_[m]ain"); do kill -USR1 $p 2>/dev/null; done
sleep 4
echo "=== [3] client_rank0.out 尾 40 行 ==="
tail -40 artifacts/logs/client_rank0.out 2>/dev/null
echo "=== [4] node0 rank0 trainer 日志尾 ==="
tail -6 artifacts/logs/dist_*.log 2>/dev/null
echo "=== [5] peers trainer 存活 ==="
for ip in 192.168.16.3 192.168.16.4 192.168.16.5; do
  echo -n "$ip: "; ssh root@$ip 'pgrep -cf "spawn_[m]ain" || echo 0'
  sleep 1
done
echo "=== [6] 杀四台 trainer（不动 server） ==="
for ip in 192.168.16.2 192.168.16.3 192.168.16.4 192.168.16.5; do
  if [ "$ip" = "192.168.16.2" ]; then
    pkill -9 -f "spawn_[m]ain"; pkill -9 -f "trainers/[d]ist_"; true
  else
    ssh root@$ip 'pkill -9 -f "spawn_[m]ain"; pkill -9 -f "trainers/[d]ist_"; true'
    sleep 1
  fi
done
echo "=== diag_kill done（clients_start 将返回，链自动前进） ==="
