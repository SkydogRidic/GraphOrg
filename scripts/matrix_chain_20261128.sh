#!/usr/bin/env bash
# 附录 B 全矩阵链式驱动（2026-11-28 v2，node0 执行）
# v2 变更：① seed-major 顺序（seed42 全 18 行先出，尽早完整读数）；② 断点续跑：
#          快照含 orch 日志的行视为已完成，自动跳过（中断后重跑零浪费）。
# 布局：每 seed 内先 metis 块（L0/L1/L2/L1+②⑤/L2+②⑤/X1/X2 ×{none,1g}）再 wmetis 块（L1w/L1+②⑤-w ×{none,1g}）。
# 启动：bash scripts/matrix_chain_20261128.sh   （自脱离；日志 artifacts/matrix_chain_20261128.log）
# 加固：每行 timeout 90min；超时→kill+重建 server；每行后 tc off 兜底；行间 15s 缓冲（ssh 风暴教训）；
#       louvain 行前断言 nmax256 缓存四台在位；server 掉线自动按当前分区重建。
set -uo pipefail
cd /root/LeapGNN-Advanced
# 自脱离：外层用 `bash scripts/matrix_chain_20261128.sh` 调用（匹配权限白名单）；
# 首次进入立即 setsid 重执行自身为脱离进程，会话退出不被杀（11-27 P2 中断教训）。
if [ "${CHAIN_DETACHED:-0}" != "1" ]; then
  CHAIN_DETACHED=1 setsid nohup bash "$0" >> artifacts/matrix_chain_20261128.log 2>&1 < /dev/null &
  echo "matrix chain detached, pid $! ; log: artifacts/matrix_chain_20261128.log"
  exit 0
fi
DS=ogbn_arxiv0
PY=/root/miniconda3/envs/repgnn/bin/python
# IP 从 test_config.yaml 读（11-29 换代际教训：硬编码 .3/.4/.5 在新代际全是死地址）
mapfile -t IPA < <($PY -c "import yaml;print('\n'.join(yaml.safe_load(open('deploy/test_config.yaml'))['cluster_servers']))")
IPS="${IPA[*]}"
CUR_PT=metis          # 启动时 metis server 已在跑（若无则 ensure_servers 重建）
K="--eval-full"
RUNDIR=artifacts/cluster_run_$(date +%F)

log(){ echo "[$(date '+%F %T')] $*"; }

sshx(){  # 255=ssh 层失败（kex 风暴）→ 退避重试；远端命令自身退出码原样返回（11-28 L1_s43 误判事故教训）
  local n=0 rc
  while :; do
    ssh -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new "root@$1" "${@:2}"; rc=$?
    [ "$rc" -ne 255 ] && return $rc
    n=$((n+1)); [ "$n" -ge 3 ] && return 255
    sleep 2
  done
}

ensure_servers(){ # ensure_servers <ptype>：掉线或换分区才重建；重建失败退避 60s 再试一次
  local need=0 ip rc
  for ip in $IPS; do sshx "$ip" 'ss -lnt | grep -q 18113' || need=1; sleep 1; done
  if [ "$need" -eq 1 ] || [ "$1" != "$CUR_PT" ]; then
    log "ensure_servers: 重建 servers ($1)"
    bash scripts/cluster_matrix.sh servers "$DS" "$1"; rc=$?
    if [ $rc -ne 0 ]; then
      log "WARN: servers 首次失败（疑 ssh 风暴），60s 退避后重试"
      sleep 60
      bash scripts/cluster_matrix.sh servers "$DS" "$1" || { log "FATAL: servers $1 两轮均失败"; exit 1; }
    fi
    CUR_PT="$1"
  fi
}

gate_louvain_cache(){
  local ip
  for ip in $IPS; do
    sshx "$ip" "test -s /root/LeapGNN-Advanced/dist/repgnn_data/$DS/micrograph/louvain_r1.0_nmax256.npy" \
      || { log "FATAL: nmax256 louvain 缓存缺失 @$ip"; exit 1; }
    sleep 1
  done
}

run_row(){ # run_row <name> <idx> <extra> <ep> <bw> <ptype>
  local name=$1 idx=$2 extra=$3 ep=$4 bw=$5 pt=$6 rc
  # 断点续跑：完整快照（含 orch 日志）已存在 → 跳过
  if [ -f "$RUNDIR/$name/orch_$name.log" ]; then
    log "SKIP $name（快照已存在，续跑跳过）"
    return 0
  fi
  ensure_servers "$pt"
  case "$extra" in *louvain*) gate_louvain_cache;; esac
  log "START $name (idx=$idx bw=$bw ep=$ep pt=$pt)"
  timeout 5400 bash scripts/cluster_matrix.sh run "$name" "$DS" "$idx" "$extra" "$ep" "$bw"
  rc=$?
  if [ $rc -eq 124 ]; then
    log "TIMEOUT $name → kill 清场，下一行前重建 server"
    bash scripts/cluster_matrix.sh kill
    CUR_PT=""
  fi
  bash scripts/cluster_matrix.sh tc off >/dev/null 2>&1   # 兜底：1g 行中途死掉时 tc 可能残留
  log "END $name rc=$rc"
  sleep 15
}

seed_block(){ # seed_block <S>：一个 seed 的完整 18 行（metis 块 → wmetis 块）
  local S=$1
  local LV="--micrograph louvain -pt metis --mg-border off --nmax-mult 0.5 --mg-cache-mb 2048 $K --seed $S"
  local LW="--micrograph louvain -pt wmetis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 2048 $K --seed $S"
  # ---- metis 块 ----
  run_row L0_s$S     0 "-pt metis --seed $S" 10 none metis
  run_row L0g_s$S    0 "-pt metis --seed $S" 10 1g   metis
  run_row L1_s$S     3 "--micrograph khop -pt metis --jp off $K --seed $S" 10 none metis
  run_row L1g_s$S    3 "--micrograph khop -pt metis --jp off $K --seed $S" 10 1g   metis
  run_row L2_s$S     3 "--micrograph khop -pt metis --jp on $K --seed $S" 10 none metis
  run_row L2g_s$S    3 "--micrograph khop -pt metis --jp on $K --seed $S" 10 1g   metis
  run_row L125_s$S   3 "$LV --jp off" 10 none metis
  run_row L125g_s$S  3 "$LV --jp off" 10 1g   metis
  run_row L225_s$S   3 "$LV --jp on"  10 none metis
  run_row L225g_s$S  3 "$LV --jp on"  10 1g   metis
  run_row X1_s$S     3 "--micrograph louvain -pt metis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 0 $K --seed $S" 10 none metis
  run_row X1g_s$S    3 "--micrograph louvain -pt metis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 0 $K --seed $S" 10 1g metis
  run_row X2_s$S     3 "--micrograph louvain -pt metis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 2048 --mg-trim off $K --seed $S" 10 none metis
  run_row X2g_s$S    3 "--micrograph louvain -pt metis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 2048 --mg-trim off $K --seed $S" 10 1g metis
  # ---- wmetis 块 ----
  run_row L1w_s$S    3 "--micrograph khop -pt wmetis --jp off $K --seed $S" 10 none wmetis
  run_row L1wg_s$S   3 "--micrograph khop -pt wmetis --jp off $K --seed $S" 10 1g   wmetis
  run_row L125w_s$S  3 "$LW" 10 none wmetis
  run_row L125wg_s$S 3 "$LW" 10 1g   wmetis
}

log "===== 矩阵链 v2 启动（seed-major + 断点续跑）：$DS，seed ${SEEDS:-43}，bw {none,1g}，10ep，--eval-full ====="
# 用户决定（11-28）：seed42 已完成（18/18）；11:00 起续 seed43。seed44 待定。
# 续 seed：改下面默认值或 SEEDS="44" 前置（断点续跑自动跳过已完成行）
for S in ${SEEDS:-43}; do
  log "---- seed $S 块开始 ----"
  seed_block $S
  log "---- seed $S 块完成 ----"
done

log "===== 矩阵全部完成，清场 ====="
bash scripts/cluster_matrix.sh kill
bash scripts/cluster_matrix.sh tc off
bash scripts/cluster_matrix.sh status
