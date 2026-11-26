#!/usr/bin/env bash
# 收工：杀 client/server、清 tc（guide 第 4 章）
source /root/exp_driver/common.sh
( cd "$DEPLOY" && "$PY" clients_kill.py ) 2>/dev/null
kill_servers
tc_clear
echo "=== shutdown done $(date '+%T')"
