#!/usr/bin/env bash
# §4.1 空格 4 行补齐链（2026-11-30，node0 执行；docs/docs/sessions/cluster_session_2026-11-29.md §5.4）
# 26 run：批次1 metis（L15×6 + L1_long）→ 批次2 cmetis（L1c/L12c/L125c ×6 + L125c_long）
# 对 §5.4 字面命令的修正（详见当日会话记录）：
#   ① 命令保持无 γ 标志（默认 γ1.0，与存档 L12/L125/X2 对照行同设置）；分区侧对齐——
#      4_cmetis 已由 γ2.0/nm0.5（WSL 构建版）重建为 γ1.0/nm0.5（scripts/fix_cmetis_g1_20261130.sh，
#      purity=1.0000/edge_cut −66.6%/ecc_cut −81.9%，四台 md5 一致；γ2 版归档 4_cmetis_g2/）。
#   ② L12c/L12cg 补 --mg-cache-mb 0（当前代码默认 2048=缓存开，照抄会把无缓存行跑成 L125c 重复）。
# 启动：bash scripts/matrix_chain_20261130.sh   （自脱离；日志 artifacts/matrix_chain_20261130.log）
# 加固沿用 11-28 链：断点续跑（快照存在即跳过）、每行 timeout、tc 兜底、行间 15s 缓冲、
#   server 掉线自动重建、louvain 行前断言 r2.0_nmax256 缓存四台在位、批次头 3ep 冒烟。
set -uo pipefail
cd /root/LeapGNN-Advanced
if [ "${CHAIN_DETACHED:-0}" != "1" ]; then
  CHAIN_DETACHED=1 setsid nohup bash "$0" >> artifacts/matrix_chain_20261130.log 2>&1 < /dev/null &
  echo "matrix chain 20261130 detached, pid $! ; log: artifacts/matrix_chain_20261130.log"
  exit 0
fi
DS=ogbn_arxiv0
PY=/root/miniconda3/envs/repgnn/bin/python
mapfile -t IPA < <($PY -c "import yaml;print('\n'.join(yaml.safe_load(open('deploy/test_config.yaml'))['cluster_servers']))")
IPS="${IPA[*]}"
CUR_PT=""
K="--eval-full"
G="--gputil --util-interval 0.25"
RUNDIR=artifacts/cluster_run_$(date +%F)

log(){ echo "[$(date '+%F %T')] $*"; }

sshx(){
  local n=0 rc
  while :; do
    ssh -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new "root@$1" "${@:2}"; rc=$?
    [ "$rc" -ne 255 ] && return $rc
    n=$((n+1)); [ "$n" -ge 3 ] && return 255
    sleep 2
  done
}

ensure_servers(){ # ensure_servers <ptype>
  local need=0 ip rc
  for ip in $IPS; do sshx "$ip" 'ss -lnt | grep -q 18113' || need=1; sleep 1; done
  if [ "$need" -eq 1 ] || [ "$1" != "$CUR_PT" ]; then
    log "ensure_servers: 重建 servers ($1)"
    bash scripts/cluster_matrix.sh servers "$DS" "$1"; rc=$?
    if [ $rc -ne 0 ]; then
      log "WARN: servers 首次失败，60s 退避后重试"
      sleep 60
      bash scripts/cluster_matrix.sh servers "$DS" "$1" || { log "FATAL: servers $1 两轮均失败"; exit 1; }
    fi
    CUR_PT="$1"
  fi
}

gate_louvain_cache(){ # 训练默认 γ1.0/nm0.5（与存档对照行同设置）→ 断言 louvain_r1.0_nmax256.npy 四台在位
  local ip
  for ip in $IPS; do
    sshx "$ip" "test -s /root/LeapGNN-Advanced/dist/repgnn_data/$DS/micrograph/louvain_r1.0_nmax256.npy" \
      || { log "FATAL: louvain_r1.0_nmax256 缓存缺失 @$ip"; exit 1; }
    sleep 1
  done
}

run_row(){ # run_row <name> <extra> <ep> <bw> <ptype> [timeout]
  # 默认 900s（健康行 70-350s，6× 裕量）；11-30 L12cg 病理挂死教训：5400 会白等 90min
  local name=$1 extra=$2 ep=$3 bw=$4 pt=$5 tmo=${6:-900} rc
  if [ -f "$RUNDIR/$name/orch_$name.log" ]; then
    log "SKIP $name（快照已存在，续跑跳过）"
    return 0
  fi
  ensure_servers "$pt"
  case "$extra" in *"--micrograph louvain"*) gate_louvain_cache;; esac
  log "START $name (ep=$ep bw=$bw pt=$pt)"
  timeout "$tmo" bash scripts/cluster_matrix.sh run "$name" "$DS" 3 "$extra" "$ep" "$bw"
  rc=$?
  if [ $rc -eq 124 ]; then
    log "TIMEOUT $name → kill 清场，下一行前重建 server"
    bash scripts/cluster_matrix.sh kill
    CUR_PT=""
  fi
  bash scripts/cluster_matrix.sh tc off >/dev/null 2>&1
  log "END $name rc=$rc"
  sleep 15
}

# 公共参数段
A15="--micrograph khop -pt metis --jp off --mg-cache-mb 2048 $K"          # L15（照抄 §5.4）
A1C="--micrograph khop -pt cmetis --jp off $K"                              # L1c（照抄 §5.4；khop 下缓存旗标无效）
A12C="--micrograph louvain -pt cmetis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 0 $K"   # L12c（修正②；γ 走默认 1.0，分区已重建为 γ1，修正①）
A125C="--micrograph louvain -pt cmetis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 2048 $K" # L125c（γ 走默认 1.0，修正①）

log "===== 11-30 批次启动：§4.1 空格 4 行 + 长程 2 条 = 26 run（+2 冒烟） ====="

# ── 批次 1：metis 7 run = L15×6 + L1_long ──
run_row SMOKE_K "$A15 --seed 42" 3 none metis 1200
for S in 42 43 44; do
  run_row L15_s$S  "$A15 --seed $S" 10 none metis
  run_row L15g_s$S "$A15 $G --seed $S" 10 1g metis
done
run_row L1_long "--micrograph khop -pt metis --jp off $K --eval-interval 5 --seed 42" 30 none metis

# ── 批次 2：cmetis 18 run + 1 长程 ──
run_row SMOKE_LV "$A125C --seed 42" 3 none cmetis 1200
for S in 42 43 44; do
  run_row L1c_s$S   "$A1C --seed $S" 10 none cmetis
  run_row L1cg_s$S  "$A1C $G --seed $S" 10 1g cmetis
  run_row L12c_s$S  "$A12C --seed $S" 10 none cmetis
  # L12cg 已 3 连败（s42 ep0 挂死 655s、s43 attempt1 Traceback 140s + attempt2 同点挂死）；
  # s44 限 420s 止损：attempt1(≤140s)+清场30s+attempt2(≤140s)+裕量。再败 → 行降级为刻画（预注册）。
  run_row L12cg_s$S "$A12C $G --seed $S" 10 1g cmetis 420
  run_row L125c_s$S  "$A125C --seed $S" 10 none cmetis
  run_row L125cg_s$S "$A125C $G --seed $S" 10 1g cmetis
done
run_row L125c_long "$A125C --eval-interval 5 --seed 42" 30 none cmetis

log "===== 26 run 全部完成，清场 ====="
bash scripts/cluster_matrix.sh kill
bash scripts/cluster_matrix.sh tc off
bash scripts/cluster_matrix.sh status
log "===== 链结束 ====="
