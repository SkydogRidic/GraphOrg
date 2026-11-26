#!/usr/bin/env bash
# P5 三度启动（ssh 风暴加固后）：P5a（metis 训练）→ P5b（wmetis 训练）
# 加固点：kill_servers 带验证重试；run_client 陈旧快照防护+快速失败重试；节奏全面放缓
echo "=== P5a（proteins metis server）start $(date '+%T')"
bash /root/exp_driver/phase5_runs_metis.sh
rc_a=$?
echo "=== P5a 结束 rc=$rc_a $(date '+%T')，缓冲 15s 后进 P5b"
sleep 15
bash /root/exp_driver/phase5_runs_wmetis.sh
rc_b=$?
echo "=== P5 链结束 rc_a=$rc_a rc_b=$rc_b $(date '+%T')"
