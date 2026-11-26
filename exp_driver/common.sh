#!/usr/bin/env bash
# 共享函数：2026-11-27 arxiv 集群实验驱动
REPO=/root/LeapGNN-Advanced
LOGROOT=$REPO/artifacts/cluster_run_2026-11-27
DEPLOY=$REPO/deploy
PY=/root/miniconda3/envs/repgnn/bin/python
ALL4="192.168.16.2 192.168.16.3 192.168.16.4 192.168.16.5"
PEERS="192.168.16.3 192.168.16.4 192.168.16.5"
IFACE=eth0
mkdir -p "$LOGROOT"

kill_servers() { # 加固版：3 轮尝试，每轮验证端口确实关闭（ssh 失败不再静默吞掉）
  local attempt up ip
  for attempt in 1 2 3; do
    for ip in $ALL4; do
      ssh -o ConnectTimeout=10 root@$ip 'pkill -x server 2>/dev/null; pkill -f "[.]/server -nodeip" 2>/dev/null; pkill -f "spawn_[m]ain" 2>/dev/null; true' \
        || echo "  WARN: kill ssh 失败 @$ip (attempt $attempt)"
      sleep 1
    done
    sleep 3
    up=0
    for ip in $ALL4; do
      if ssh -o ConnectTimeout=10 root@$ip 'ss -lnt | grep -q 18113' 2>/dev/null; then up=$((up+1)); echo "  WARN: $ip 仍在监听"; fi
      sleep 1
    done
    [ "$up" -eq 0 ] && { echo "  all servers down (attempt $attempt)"; return 0; }
    echo "  强杀 -9 (attempt $attempt)"
    for ip in $ALL4; do ssh -o ConnectTimeout=10 root@$ip 'pkill -9 -x server 2>/dev/null; true'; sleep 1; done
    sleep 2
  done
  echo "  ERROR: 3 轮后仍有 server 存活"; return 1
}

wait_ports() { # $1 = 需要监听的节点数；10s 间隔降频防 ssh 风暴；失败时打印各机 server 日志尾部
  local need=$1 i ok
  for i in $(seq 1 60); do
    ok=0
    for ip in $ALL4; do
      ssh -o ConnectTimeout=10 root@$ip 'ss -lnt | grep -q 18113' 2>/dev/null && ok=$((ok+1))
      sleep 1
    done
    echo "  ports up: $ok/$need (try $i)"
    [ "$ok" -ge "$need" ] && return 0
    sleep 10
  done
  echo "  ==== server 起不来，各机日志尾部 ===="
  for ip in $ALL4; do
    echo "  -- $ip:"
    ssh -o ConnectTimeout=10 root@$ip "tail -3 $REPO/artifacts/logs/server_output_$ip.log 2>/dev/null"
  done
  return 1
}

clear_trainer_logs() {
  for ip in $ALL4; do
    ssh -o ConnectTimeout=5 root@$ip "rm -f $REPO/artifacts/logs/dist_*.log 2>/dev/null; true" 2>/dev/null
  done
}

archive_run() { # $1=expid：把收集到的 logs_rank* 快照到 LOGROOT/<exp>/（仅本次运行的 rank 数）
  local exp=$1 r maxr=${SERVERS_NUM:-4}
  mkdir -p "$LOGROOT/$exp"
  rm -rf "$LOGROOT/$exp"/logs_rank*
  for r in $(seq 0 $((maxr-1))); do
    [ -d "$REPO/artifacts/logs_rank$r" ] && cp -r "$REPO/artifacts/logs_rank$r" "$LOGROOT/$exp/"
  done
}

check_run() { # 编排脚本不回传远端崩溃码：必须验证 Max acc
  local exp=$1
  if grep -l "Max acc" "$LOGROOT/$exp"/logs_rank0/dist_*.log >/dev/null 2>&1; then
    echo "  [OK] $exp"
    grep -h "Epoch miss rate" "$LOGROOT/$exp"/logs_rank0/dist_*.log | tail -1
    grep -h "Max acc" "$LOGROOT/$exp"/logs_rank*/dist_*.log
    grep -h "total_local_feats_gather_time" "$LOGROOT/$exp"/logs_rank0/dist_*.log | tail -1
    return 0
  else
    echo "  [FAIL] $exp: rank0 日志无 Max acc！查看 $LOGROOT/$exp/logs_rank0/"
    return 1
  fi
}

set_dataset() { # 改 test_config.yaml 的 dataset 行
  "$PY" - "$1" <<'EOF'
import sys, re
p = '/root/LeapGNN-Advanced/deploy/test_config.yaml'
s = open(p).read()
s = re.sub(r'^dataset: .*$', 'dataset: "%s"' % sys.argv[1], s, flags=re.M)
open(p, 'w').write(s)
print('  dataset ->', sys.argv[1])
EOF
}

set_extra() { # 改 test_config.yaml 的 extra_args 行
  "$PY" - "$1" <<'EOF'
import sys, re
p = '/root/LeapGNN-Advanced/deploy/test_config.yaml'
s = open(p).read()
line = 'extra_args: "%s"' % sys.argv[1]
if re.search(r'^extra_args:', s, re.M):
    s = re.sub(r'^extra_args:.*$', line, s, flags=re.M)
else:
    s = s.rstrip('\n') + '\n' + line + '\n'
open(p, 'w').write(s)
print('  extra_args ->', repr(sys.argv[1]))
EOF
}

run_client() { # $1=expid $2=run_client_idx $3=n_epochs $4=extra_args(可空)
  local exp=$1 idx=$2 ep=$3 extra="$4" t0 t1 attempt
  set_extra "$extra"
  clear_trainer_logs
  rm -rf "$REPO"/artifacts/logs_rank*   # 陈旧收集防护：快照只可能来自本次运行
  for attempt in 1 2; do
    echo "=== RUN $exp (idx=$idx ep=$ep extra='$extra') attempt=$attempt start $(date '+%F %T')"
    t0=$(date +%s)
    ( cd "$DEPLOY" && "$PY" clients_start.py --model_name gcn --sampling 2-2 --n_epochs "$ep" \
        --batch_size 512 --hidden_size 16 --run_client_idx "$idx" \
        ${SERVERS_NUM:+--servers_num $SERVERS_NUM} ) 2>&1 | tee "$LOGROOT/$exp.orch.log"
    t1=$(date +%s)
    echo "  编排墙钟: $((t1-t0))s, end $(date '+%F %T')" | tee -a "$LOGROOT/$exp.orch.log"
    # 快速失败检测：10ep 不可能 40s 内完成；ssh 限流(kex)/Traceback 直接重试
    if [ $((t1-t0)) -lt 40 ] || grep -qE "Traceback|kex_exchange|Connection closed" "$LOGROOT/$exp.orch.log"; then
      if [ "$attempt" -eq 1 ]; then
        echo "  [RETRY] 编排异常快速结束或含 ssh/Traceback 错误，30s 后重试一次"
        sleep 30
        clear_trainer_logs
        continue
      fi
    fi
    break
  done
  archive_run "$exp"
  check_run "$exp"
}

tc_limit() { # $1=1gbit|10gbit，4 台 eth0
  for ip in $ALL4; do
    ssh -o ConnectTimeout=5 root@$ip "tc qdisc del dev $IFACE root 2>/dev/null; tc qdisc add dev $IFACE root tbf rate $1 burst 1mbit latency 20ms && echo \"  $ip tc $1 OK\""
  done
}

tc_clear() {
  for ip in $ALL4; do
    ssh -o ConnectTimeout=5 root@$ip "tc qdisc del dev $IFACE root 2>/dev/null; true"
  done
  echo "  tc cleared on all nodes"
}
