#!/usr/bin/env bash
# 集群实验驱动（**仅 node0 执行**：依赖集群 conda 环境的 pyyaml 与内网互信；
# 在 WSL 本地跑会报 ModuleNotFoundError: yaml，属预期）。固化 2026-11-27 的全部编排教训：
#   kill 必验证端口真闭、ssh 失败显式告警不吞错；wait_ports 退避+失败打 server 日志尾；
#   每 run 前清 logs_rank* 防陈旧假阳性；编排墙钟异常/Traceback 自动重试一次；每 run 快照。
# 用法：
#   bash scripts/cluster_matrix.sh tc on|off|show          # 1G 限速开关（4 台 eth0）
#   bash scripts/cluster_matrix.sh servers <dataset> <ptype>   # 清场+起 server+验收
#   bash scripts/cluster_matrix.sh kill                    # 清场（client/server/孤儿）
#   bash scripts/cluster_matrix.sh run <name> <dataset> <client_idx> <extra_args> [epochs] [bw]
#                                                          # bw=1g 时自动 tc on/off 包裹
#   bash scripts/cluster_matrix.sh status                  # 4 台进程/端口/限速一览
set -uo pipefail
REPO=/root/LeapGNN-Advanced
PY=/root/miniconda3/envs/repgnn/bin/python
cd "$REPO" || exit 1
mapfile -t IPS < <($PY -c "import yaml;print('\n'.join(yaml.safe_load(open('deploy/test_config.yaml'))['cluster_servers']))")

sshx() {  # 255=ssh 层失败（kex 风暴等）→ 退避重试 3 次；远端命令自身的非零退出码原样返回
  local n=0 rc
  while :; do
    ssh -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new "root@$1" "${@:2}"; rc=$?
    [ "$rc" -ne 255 ] && return $rc
    n=$((n+1)); [ "$n" -ge 3 ] && return 255
    sleep 2
  done
}

kill_all() {
  # server 实际 cmdline 是 "./server -nodeip ..."（进程名 server），旧模式 "dist/[s]erver" 匹配不到
  # （11-27 P5 级联故障根源之一：旧 server 幸存 → bind 冲突）。改用 pkill -x server + 显式模式。
  for attempt in 1 2 3; do
    local alive=0
    for ip in "${IPS[@]}"; do
      sshx "$ip" 'pkill -9 -x server; pkill -9 -f "[.]/server -nodeip"; pkill -9 -f "spawn_[m]ain"; pkill -9 -f "trainers/[d]ist_"; pkill -9 -f "src/trainers/[d]ist_"; true' \
        || { echo "WARN: ssh to $ip failed (attempt $attempt) — 不吞错，请手工检查"; alive=1; }
      if sshx "$ip" 'ss -lnt | grep -q 18113 || pgrep -x server >/dev/null'; then alive=1; fi
    done
    [ "$alive" -eq 0 ] && { echo "kill_all: 4 台端口/进程已确认清空"; return 0; }
    sleep 2
  done
  echo "ERROR: 3 轮后仍有残留，手工处理"; return 1
}

kill_clients() {  # 只清 client/trainer 残留，不动 server（run 期间 server 必须存活）
  for attempt in 1 2; do
    local alive=0
    for ip in "${IPS[@]}"; do
      sshx "$ip" 'pkill -9 -f "spawn_[m]ain"; pkill -9 -f "trainers/[d]ist_"; pkill -9 -f "src/trainers/[d]ist_"; true' \
        || { echo "WARN: ssh to $ip failed (attempt $attempt)"; alive=1; }
      if sshx "$ip" 'pgrep -f "spawn_[m]ain" >/dev/null || pgrep -f "trainers/[d]ist_" >/dev/null'; then alive=1; fi
    done
    [ "$alive" -eq 0 ] && { echo "kill_clients: client 进程已清空"; return 0; }
    sleep 2
  done
  echo "ERROR: 2 轮后 client 仍有残留，手工处理"; return 1
}

wait_ports() {
  local t=0
  while [ $t -lt 240 ]; do
    local ok=1
    for ip in "${IPS[@]}"; do
      sshx "$ip" 'ss -lnt | grep -q 18113' || ok=0
      sleep 1   # 降 ssh 速率，防 MaxStartups 丢连（11-27 教训）
    done
    [ $ok -eq 1 ] && { echo "servers ready (${t}s)"; return 0; }
    sleep 10; t=$((t+11))
  done
  echo "ERROR: servers 240s 未就绪，打印各机 server 日志尾："
  for ip in "${IPS[@]}"; do echo "--- $ip"; sshx "$ip" 'tail -5 '"$REPO"'/artifacts/logs/server_output_'"$ip"'.log 2>/dev/null || tail -5 '"$REPO"'/dist/nohup.out 2>/dev/null'; done
  return 1
}

set_yaml() {  # set_yaml <key> <value>；键不存在则追加（extra_args 默认不在 yaml 里）
  $PY - "$1" "$2" << 'EOF'
import re, sys
k, v = sys.argv[1], sys.argv[2]
p = 'deploy/test_config.yaml'
s = open(p).read()
s2 = re.sub(rf'^{k}:.*$', f'{k}: {v}', s, flags=re.M)
if s2 == s:
    s2 = s.rstrip('\n') + f'\n{k}: {v}\n'
open(p, 'w').write(s2)
EOF
}

cmd=${1:-help}
case "$cmd" in
tc)
  case "$2" in
  on)   for ip in "${IPS[@]}"; do sshx "$ip" 'tc qdisc replace dev eth0 root tbf rate 1gbit burst 256k limit 2m'; done; echo "tc 1gbit on";;
  off)  for ip in "${IPS[@]}"; do sshx "$ip" 'tc qdisc del dev eth0 root 2>/dev/null'; done; echo "tc off";;
  show) for ip in "${IPS[@]}"; do echo -n "$ip: "; sshx "$ip" 'tc qdisc show dev eth0 | head -1'; done;;
  esac;;
kill) kill_all;;
servers)
  kill_all || exit 1
  rm -f dist/server_done.txt
  set_yaml dataset "\"$2\""; set_yaml partition_type "\"$3\""
  (cd deploy && $PY servers_start.py --dataset "$2" --partition_type "$3") 2>&1 | tail -5
  wait_ports;;
run)
  name=$2; ds=$3; idx=$4; extra=$5; ep=${6:-10}; bw=${7:-none}
  # server 需已在正确 dataset/ptype 上起好（先跑 servers 子命令）；这里只清 client 残留。
  # 旧版误用 kill_all：既杀不掉 ./server（模式不匹配），又会因 18113 在听而三轮报错退出。
  for ip in "${IPS[@]}"; do
    sshx "$ip" 'ss -lnt | grep -q 18113' || { echo "ERROR: $ip 上 server 未监听 18113 — 先跑 servers 子命令"; exit 1; }
    sleep 1
  done
  if [ "$bw" = "1g" ]; then bash "$0" tc on; fi
  kill_clients || exit 1
  rm -rf artifacts/logs_rank*
  # 收集源也要清：clients_start 结束时把各节点 artifacts/logs/*.log 全量 scp 回 logs_rank*，
  # 不清则陈旧 trainer 日志混入快照（11-28 E7v 首次踩到：昨日 A2_p 的 dist_exp 日志污染 tail 输出）
  for ip in "${IPS[@]}"; do
    sshx "$ip" 'rm -f '"$REPO"'/artifacts/logs/dist_*.log '"$REPO"'/artifacts/logs/client_rank*.out; true'
    sleep 1
  done
  set_yaml dataset "\"$ds\""; set_yaml run_client_idx "$idx"; set_yaml n_epochs "$ep"
  if [ -n "$extra" ]; then set_yaml extra_args "\"$extra\""; else set_yaml extra_args "\"\""; fi
  t0=$(date +%s)
  (cd deploy && $PY clients_start.py --model_name gcn --sampling 2-2 --batch_size 512 --hidden_size 16) > "artifacts/orch_$name.log" 2>&1
  rc=$?; t1=$(date +%s); wall=$((t1-t0))
  bad=0
  # 墙钟下限随 epoch 数自适应。11-30 再修：ep*12 对 khop/louvain 快行（10ep 实测 70-105s）仍误判
  # → 每行假重试一次；且假重试的 attempt2 在脏环境跑，louvain+cmetis 行实测 acc 严重劣化
  # （L12c_s42: attempt1 0.619 vs attempt2 0.434，配置逐字同）。改 ep*3（10ep→30s：健康 70+ 过、
  # 秒死 5s 拦），并在重试前 kill_clients+清远端日志，保证 attempt2 环境干净。
  { [ $wall -lt $((ep * 3)) ] || grep -qE "Traceback|kex_exchange" "artifacts/orch_$name.log"; } && bad=1
  if [ $bad -eq 1 ]; then
    echo "WARN: $name 墙钟 ${wall}s 或含 Traceback/kex → 清场后 30s 自动重试一次"
    kill_clients || true
    for ip in "${IPS[@]}"; do
      sshx "$ip" 'rm -f '"$REPO"'/artifacts/logs/dist_*.log '"$REPO"'/artifacts/logs/client_rank*.out; true'
      sleep 1
    done
    sleep 30; rm -rf artifacts/logs_rank*
    t0=$(date +%s)
    (cd deploy && $PY clients_start.py --model_name gcn --sampling 2-2 --batch_size 512 --hidden_size 16) > "artifacts/orch_$name.log" 2>&1
    rc=$?; t1=$(date +%s); wall=$((t1-t0))
  fi
  echo "$name rc=$rc wall=${wall}s"
  snap="artifacts/cluster_run_$(date +%F)/$name"
  mkdir -p "$snap"
  cp -r artifacts/logs_rank* "$snap/" 2>/dev/null
  cp "artifacts/orch_$name.log" deploy/test_config.yaml "$snap/"
  grep -hE "miss rate|Max acc|Test Accuracy" "$snap"/logs_rank0/dist_*.log 2>/dev/null | tail -4
  if [ "$bw" = "1g" ]; then bash "$0" tc off; fi
  ;;
status)
  for ip in "${IPS[@]}"; do
    nsrv=$(sshx "$ip" 'pgrep -cx server || true')
    nport=$(sshx "$ip" 'ss -lnt | grep -c 18113 || true')
    ntc=$(sshx "$ip" 'tc qdisc show dev eth0 | grep -c tbf || true')
    echo "$ip: server=$nsrv port=$nport tc=$ntc"
  done;;
*) sed -n '2,16p' "$0";;
esac
