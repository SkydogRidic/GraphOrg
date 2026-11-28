#!/usr/bin/env bash
# 11-29 三阶段自动链（node0）：arxiv seed44 → proteins nmax256 缓存生成 → proteins 矩阵（seed42/43/44）
# 启动：bash scripts/run_all_20261129.sh   （自脱离；总日志 artifacts/run_all_20261129.log）
# 各阶段自有日志：matrix_chain_20261128.log / proteins_louvain_nmax256_gen.log / matrix_chain_proteins_20261129.log
set -uo pipefail
cd /root/LeapGNN-Advanced
if [ "${RUNALL_DETACHED:-0}" != "1" ]; then
  RUNALL_DETACHED=1 setsid nohup bash "$0" >> artifacts/run_all_20261129.log 2>&1 < /dev/null &
  echo "run_all detached, pid $! ; log: artifacts/run_all_20261129.log"
  exit 0
fi
ts(){ date '+%F %T'; }

echo "[$(ts)] ===== 阶段1/3：arxiv seed44（18 行，server 已在 arxiv/metis 则直接续用）====="
SEEDS=44 CHAIN_DETACHED=1 bash scripts/matrix_chain_20261128.sh >> artifacts/matrix_chain_20261128.log 2>&1
echo "[$(ts)] 阶段1 结束 rc=$?"

echo "[$(ts)] ===== 阶段2/3：proteins louvain nmax256 缓存生成+分发 ====="
bash scripts/gen_proteins_louvain_nmax256.sh >> artifacts/proteins_louvain_nmax256_gen.log 2>&1
rc=$?
echo "[$(ts)] 阶段2 结束 rc=$rc"
if [ $rc -ne 0 ]; then
  echo "[$(ts)] FATAL: 缓存生成失败，跳过 proteins 矩阵（清场后退出）"
  bash scripts/cluster_matrix.sh kill
  exit 1
fi

echo "[$(ts)] ===== 阶段3/3：proteins 矩阵（8 配置 × 2bw × seed42/43/44 = 48 runs，无 L0_p）====="
CHAIN_DETACHED=1 bash scripts/matrix_chain_proteins_20261129.sh >> artifacts/matrix_chain_proteins_20261129.log 2>&1
echo "[$(ts)] 阶段3 结束 rc=$? — 全部完成"
