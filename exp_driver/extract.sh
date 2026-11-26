#!/usr/bin/env bash
# 用法: bash /root/exp_driver/extract.sh <exp目录名>
# 从归档日志提取: 各 rank 末 epoch 累计 miss / gather 耗时 / Max acc / 训练窗口 / 编排墙钟 / louvain n_comm
LOGROOT=/root/LeapGNN-Advanced/artifacts/cluster_run_2026-11-27
exp=$1
[ -d "$LOGROOT/$exp" ] || { echo "no dir $LOGROOT/$exp"; exit 1; }
echo "##### $exp"
grep -h "编排墙钟" "$LOGROOT/$exp.orch.log" 2>/dev/null
for r in 0 1 2 3; do
  d="$LOGROOT/$exp/logs_rank$r"
  [ -d "$d" ] || continue
  f=$(ls "$d"/dist_*.log 2>/dev/null | head -1)
  [ -z "$f" ] && continue
  echo "--- rank$r  ($(basename "$f"))"
  grep -h "\[micrograph\]" "$f" | head -1
  grep -h "Epoch miss rate" "$f" | tail -1 | sed 's/^.*Rank/Rank/'
  grep -h "total_local_feats_gather_time" "$f" | tail -1 | sed 's/^.*Up to now, //'
  grep -h "Max acc" "$f" | tail -1 | sed 's/^.*Rank/Rank/'
  first=$(head -1 "$f" | awk '{print $1" "$2}' | cut -d, -f1)
  last=$(grep "Max acc" "$f" | tail -1 | awk '{print $1" "$2}' | cut -d, -f1)
  s=$(date -d "$first" +%s 2>/dev/null); e=$(date -d "$last" +%s 2>/dev/null)
  if [ -n "$s" ] && [ -n "$e" ]; then echo "training_window: ${first} -> ${last} = $((e-s))s"; fi
done
