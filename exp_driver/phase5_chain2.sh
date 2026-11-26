#!/usr/bin/env bash
# P5 续链（Go server 越界修复后）：P5a（metis 训练）→ P5b（wmetis 训练）
# W1-W3（精确 wmetis 重生成+分发+md5）已在上一链完成，跳过
echo "=== P5a（proteins metis server）start $(date '+%T')"
bash /root/exp_driver/phase5_runs_metis.sh
echo "=== P5a 完成 $(date '+%T')，进入 P5b（wmetis server）"
bash /root/exp_driver/phase5_runs_wmetis.sh
echo "=== P5 续链全部完成 $(date '+%T')"
