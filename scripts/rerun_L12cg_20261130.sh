#!/usr/bin/env bash
# L12cg_s42/s43 补跑（链跑完后执行；server 已被链尾 kill，需重建）
# 病理背景：同配置 s42 挂死一次、s43 两次异常（挂点 = n_sub_batches 后首个 [phase] 前）；
# 但 s44 以原配置（含 gputil）一次通过（152s）→ 间歇性环境问题，非配置病理 → 直接原配置补跑。
# 每行最多 2 次尝试（timeout 420 + 杀 trainer 清场）；两次都败 → 跑一次去 gputil 诊断行留证。
set -uo pipefail
cd /root/LeapGNN-Advanced
D=artifacts/cluster_run_$(date +%F)
BASE="--micrograph louvain -pt cmetis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 0 --eval-full"
G="--gputil --util-interval 0.25"

kill_trainers(){
  for ip in 192.168.16.2 192.168.16.3 192.168.16.4 192.168.16.5; do
    if [ "$ip" = "192.168.16.2" ]; then pkill -9 -f "spawn_[m]ain"; pkill -9 -f "trainers/[d]ist_"; true
    else ssh root@$ip 'pkill -9 -f "spawn_[m]ain"; pkill -9 -f "trainers/[d]ist_"; true'; sleep 1; fi
  done
  pkill -f 'clients_star[t].py'; true
  bash scripts/cluster_matrix.sh tc off >/dev/null 2>&1
}

acc_count(){
  local c
  c=$(cat "$D/$1"/logs_rank0/dist_*.log 2>/dev/null | grep -ca "Test Accuracy")
  echo "${c:-0}" | head -1
}

echo "=== 重建 cmetis servers ==="
bash scripts/cluster_matrix.sh servers ogbn_arxiv0 cmetis || exit 1

FAIL=0
for S in 42 43; do
  if [ "$(acc_count L12cg_s$S)" -ge 10 ]; then echo "SKIP L12cg_s$S（已有完整快照）"; continue; fi
  ok=0
  for attempt in 1 2; do
    echo "=== L12cg_s$S 原配置尝试 $attempt（timeout 420s） ==="
    rm -rf "$D/L12cg_s$S"
    timeout 420 bash scripts/cluster_matrix.sh run L12cg_s$S ogbn_arxiv0 3 "$BASE $G --seed $S" 10 1g
    rc=$?
    if [ $rc -eq 124 ]; then echo "TIMEOUT → 清场"; kill_trainers; sleep 15; continue; fi
    n=$(acc_count L12cg_s$S)
    echo "L12cg_s$S 尝试$attempt rc=$rc acc行=$n"
    if [ "$n" -ge 10 ]; then ok=1; break; fi
    sleep 15
  done
  [ $ok -eq 0 ] && { echo "L12cg_s$S 两次尝试均失败"; FAIL=1; }
done

if [ $FAIL -eq 1 ]; then
  echo "=== 诊断行：去 gputil（隔离因子，留报告证据） ==="
  rm -rf "$D/L12cg_diag_nogputil_s42"
  timeout 420 bash scripts/cluster_matrix.sh run L12cg_diag_nogputil_s42 ogbn_arxiv0 3 "$BASE --seed 42" 10 1g
  rc=$?
  [ $rc -eq 124 ] && kill_trainers
  echo "diag rc=$rc acc行=$(acc_count L12cg_diag_nogputil_s42)"
fi

echo "=== 清场 ==="
bash scripts/cluster_matrix.sh kill
bash scripts/cluster_matrix.sh tc off
bash scripts/cluster_matrix.sh status
echo "=== rerun_L12cg done ==="
