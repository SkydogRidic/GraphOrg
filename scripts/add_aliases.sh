#!/usr/bin/env bash
#
# 一键给网卡添加 LeapGNN 单机模拟分布式所需的 IP 别名。
#
# 背景：方式二（模拟分布式）需要 N 个彼此不同的 IP（默认 12.12.12.1~N），
# 让 N 个 Go server 各自"认为"自己是不同机器。这些别名通过 `ip addr add`
# 叠加到本机网卡（通常是 eth0）上。
#
# 注意：`ip addr add` 添加的地址不会持久化，WSL2 / 机器重启后会丢失，
# 需要重新执行本脚本（幂等，已存在的地址会自动跳过）。
#
# 用法:
#   sudo bash scripts/add_aliases.sh [选项]
#
# 选项:
#   --iface <name>   网卡名（默认自动探测默认路由网卡，通常为 eth0）
#   --nodes <N>      别名 IP 数量（默认 4，与 local_dist.py --nodes 一致）
#   --base-ip <ip>   起始 IP（默认 12.12.12.1，与 local_dist.py --base-ip 一致）
#   -h, --help       打印本帮助
#
set -euo pipefail

IFACE=""
NODES=4
BASE_IP="12.12.12.1"
PREFIX=24

usage() {
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

# ---------- 解析参数 ----------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --iface)   IFACE="$2"; shift 2;;
    --nodes)   NODES="$2"; shift 2;;
    --base-ip) BASE_IP="$2"; shift 2;;
    --prefix)  PREFIX="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "未知参数: $1" >&2; usage >&2; exit 1;;
  esac
done

# ---------- 校验 root 权限 ----------
if [[ $EUID -ne 0 ]]; then
  echo "错误: 需要 root 权限，请用 sudo 运行，例如:" >&2
  echo "  sudo bash scripts/add_aliases.sh" >&2
  exit 1
fi

# ---------- 探测网卡 ----------
if [[ -z "$IFACE" ]]; then
  IFACE="$(ip route show default 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}')"
fi
if [[ -z "$IFACE" ]]; then
  IFACE="eth0"
fi
if ! ip link show dev "$IFACE" &>/dev/null; then
  echo "错误: 网卡 $IFACE 不存在。可用网卡:" >&2
  ip -o link show | awk -F': ' '{print "  - "$2}' >&2
  echo "请用 --iface <name> 指定正确的网卡名。" >&2
  exit 1
fi

# ---------- 校验 IP 格式 ----------
if ! [[ "$BASE_IP" =~ ^([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})$ ]]; then
  echo "错误: 起始 IP 格式非法: $BASE_IP" >&2
  exit 1
fi
a="${BASH_REMATCH[1]}"; b="${BASH_REMATCH[2]}"; c="${BASH_REMATCH[3]}"; d="${BASH_REMATCH[4]}"
base_prefix="${a}.${b}.${c}"

echo "网卡: $IFACE | 起始 IP: $BASE_IP | 数量: $NODES | 前缀: /$PREFIX"

# ---------- 幂等添加别名 ----------
added=0
for i in $(seq 0 $((NODES - 1))); do
  ip="${base_prefix}.$((d + i))"
  if ip addr show dev "$IFACE" 2>/dev/null | grep -qE "inet ${ip}/${PREFIX}[[:space:]]"; then
    echo "  [跳过] 已存在: $ip/$PREFIX"
  else
    ip addr add "${ip}/${PREFIX}" dev "$IFACE"
    echo "  [添加] $ip/$PREFIX -> $IFACE"
    added=$((added + 1))
  fi
done

echo "完成，本次新增 $added 个别名。当前 $IFACE 上的 12.x 地址:"
ip addr show dev "$IFACE" | grep -E "inet .*12\." || echo "  (无)"
