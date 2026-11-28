#!/usr/bin/env bash
# proteins 矩阵链式驱动（2026-11-29，node0 执行）——与 arxiv 矩阵同规格（附录 B），差异：
#   ① 数据集 ogbn_proteins0；② 无 L0_p 行（dist_ddp 无 proteins 多标签分支，11-27 方案亦只含 idx3）；
#   ③ louvain 行 timeout 提到 3h（稠密图，平均度 ~600）；④ gate 换 proteins nmax256 缓存。
# 8 配置 × {none,1g} × seed{42}（用户 11-29 决定只跑一个 seed；PSEEDS 环境变量可加）= 16 runs；
# seed-major，每 seed 内 metis 块 → wmetis 块。
# 启动：CHAIN_DETACHED=1 bash scripts/matrix_chain_proteins_20261129.sh >> <log> 2>&1（由 run_all 包装调用）
#       或裸调 bash scripts/matrix_chain_proteins_20261129.sh（自脱离，日志 artifacts/matrix_chain_proteins_20261129.log）
set -uo pipefail
cd /root/LeapGNN-Advanced
if [ "${CHAIN_DETACHED:-0}" != "1" ]; then
  CHAIN_DETACHED=1 setsid nohup bash "$0" >> artifacts/matrix_chain_proteins_20261129.log 2>&1 < /dev/null &
  echo "proteins chain detached, pid $! ; log: artifacts/matrix_chain_proteins_20261129.log"
  exit 0
fi
PY=/root/miniconda3/envs/repgnn/bin/python
DS=ogbn_proteins0
mapfile -t IPA < <($PY -c "import yaml;print('\n'.join(yaml.safe_load(open('deploy/test_config.yaml'))['cluster_servers']))")
IPS="${IPA[*]}"
CUR_PT=""             # 强制首个 ensure_servers 重建（当前 server 在 arxiv 上）
K="--eval-full"
RUNDIR=artifacts/cluster_run_$(date +%F)
CACHE_F=/root/LeapGNN-Advanced/dist/repgnn_data/$DS/micrograph/louvain_r1.0_nmax256.npy

log(){ echo "[$(date '+%F %T')] $*"; }

sshx(){  # 255=ssh 层失败（kex 风暴）→ 退避重试；远端命令自身退出码原样返回
  local n=0 rc
  while :; do
    ssh -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new "root@$1" "${@:2}"; rc=$?
    [ "$rc" -ne 255 ] && return $rc
    n=$((n+1)); [ "$n" -ge 3 ] && return 255
    sleep 2
  done
}

ensure_servers(){ # <ptype>：掉线或换分区/换数据集才重建；失败退避 60s 重试一轮
  local need=0 ip rc
  for ip in $IPS; do sshx "$ip" 'ss -lnt | grep -q 18113' || need=1; sleep 1; done
  if [ "$need" -eq 1 ] || [ "$1" != "$CUR_PT" ]; then
    log "ensure_servers: 重建 servers ($DS $1)"
    bash scripts/cluster_matrix.sh servers "$DS" "$1"; rc=$?
    if [ $rc -ne 0 ]; then
      log "WARN: servers 首次失败，60s 退避后重试"
      sleep 60
      bash scripts/cluster_matrix.sh servers "$DS" "$1" || { log "FATAL: servers $1 两轮均失败"; exit 1; }
    fi
    CUR_PT="$1"
  fi
}

gate_louvain_cache(){
  local ip
  for ip in $IPS; do
    sshx "$ip" "test -s $CACHE_F" || { log "FATAL: proteins nmax256 缓存缺失 @$ip（先跑 gen_proteins_louvain_nmax256.sh）"; exit 1; }
    sleep 1
  done
}

run_row(){ # <name> <idx> <extra> <ep> <bw> <ptype>
  local name=$1 idx=$2 extra=$3 ep=$4 bw=$5 pt=$6 rc tmo
  if [ -f "$RUNDIR/$name/orch_$name.log" ]; then
    log "SKIP $name（快照已存在，续跑跳过）"
    return 0
  fi
  ensure_servers "$pt"
  case "$extra" in *louvain*) gate_louvain_cache; tmo=10800;; *) tmo=5400;; esac
  log "START $name (idx=$idx bw=$bw ep=$ep pt=$pt timeout=${tmo}s)"
  timeout $tmo bash scripts/cluster_matrix.sh run "$name" "$DS" "$idx" "$extra" "$ep" "$bw"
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

seed_block(){ # <S>
  local S=$1
  local LV="--micrograph louvain -pt metis --mg-border off --nmax-mult 0.5 --mg-cache-mb 2048 $K --seed $S"
  local LW="--micrograph louvain -pt wmetis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 2048 $K --seed $S"
  # ---- metis 块（无 L0_p：dist_ddp 不支持 proteins 多标签）----
  run_row L1_p_s$S    3 "--micrograph khop -pt metis --jp off $K --seed $S" 10 none metis
  run_row L1g_p_s$S   3 "--micrograph khop -pt metis --jp off $K --seed $S" 10 1g   metis
  run_row L2_p_s$S    3 "--micrograph khop -pt metis --jp on $K --seed $S" 10 none metis
  run_row L2g_p_s$S   3 "--micrograph khop -pt metis --jp on $K --seed $S" 10 1g   metis
  run_row L125_p_s$S  3 "$LV --jp off" 10 none metis
  run_row L125g_p_s$S 3 "$LV --jp off" 10 1g   metis
  run_row L225_p_s$S  3 "$LV --jp on"  10 none metis
  run_row L225g_p_s$S 3 "$LV --jp on"  10 1g   metis
  run_row X1_p_s$S    3 "--micrograph louvain -pt metis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 0 $K --seed $S" 10 none metis
  run_row X1g_p_s$S   3 "--micrograph louvain -pt metis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 0 $K --seed $S" 10 1g metis
  run_row X2_p_s$S    3 "--micrograph louvain -pt metis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 2048 --mg-trim off $K --seed $S" 10 none metis
  run_row X2g_p_s$S   3 "--micrograph louvain -pt metis --mg-border off --jp off --nmax-mult 0.5 --mg-cache-mb 2048 --mg-trim off $K --seed $S" 10 1g metis
  # ---- wmetis 块 ----
  run_row L1w_p_s$S   3 "--micrograph khop -pt wmetis --jp off $K --seed $S" 10 none wmetis
  run_row L1wg_p_s$S  3 "--micrograph khop -pt wmetis --jp off $K --seed $S" 10 1g   wmetis
  run_row L125w_p_s$S  3 "$LW" 10 none wmetis
  run_row L125wg_p_s$S 3 "$LW" 10 1g   wmetis
}

log "===== proteins 矩阵链启动：$DS，seed ${PSEEDS:-42}，bw {none,1g}，10ep，--eval-full ====="
# 用户决定（11-29）：proteins 只跑 seed42（16 runs）。后续补 seed：
#   CHAIN_DETACHED=1 PSEEDS="43 44" bash scripts/matrix_chain_proteins_20261129.sh >> artifacts/matrix_chain_proteins_20261129.log 2>&1 &
for S in ${PSEEDS:-42}; do
  log "---- proteins seed $S 块开始 ----"
  seed_block $S
  log "---- proteins seed $S 块完成 ----"
done

log "===== proteins 矩阵全部完成，清场 ====="
bash scripts/cluster_matrix.sh kill
bash scripts/cluster_matrix.sh tc off
bash scripts/cluster_matrix.sh status
