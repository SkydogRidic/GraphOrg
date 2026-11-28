#!/usr/bin/env bash
# 新集群 SSH 全链路一键配置（WSL 执行）。目标：Windows 本机 VSCode Remote-SSH 直连 4 台。
# 用法: bash scripts/setup_cluster_ssh.sh <EIP> <N0> <N1> <N2> <N3>
# 做完的事: 双端 config 重写 leapgnn 块 / 双端旧指纹清理 / node0 自连+peer 互信 accept /
#           peer 主机密钥种入双端 known_hosts / WSL 与 Windows ssh.exe 双侧认证实测 /
#           失败时打印密码或控制台 VNC 的补救路径。
set -uo pipefail
[ $# -eq 5 ] || { echo "usage: $0 <EIP> <N0> <N1> <N2> <N3>"; exit 1; }
EIP=$1; N0=$2; N1=$3; N2=$4; N3=$5
WIN_USER=skydo
WIN_CFG=/mnt/c/Users/$WIN_USER/.ssh/config
WIN_KH=/mnt/c/Users/$WIN_USER/.ssh/known_hosts
WIN_KEY=/mnt/c/Users/$WIN_USER/.ssh/id_ed25519_leapgnn
WSL_CFG=$HOME/.ssh/config
SSHKEY=/root/.ssh/id_ed25519

echo "== 1) 清理双端旧指纹（新机器主机密钥必变）"
for ip in "$EIP" "$N0" "$N1" "$N2" "$N3"; do
  ssh-keygen -R "$ip" >/dev/null 2>&1
  ssh-keygen -R "$ip" -f "$WIN_KH" >/dev/null 2>&1
done
echo done

echo "== 2) 重写双端 config 的 leapgnn 块"
rewrite_cfg() {  # rewrite_cfg <path> <with-identityfile>
  python3 - "$1" "$2" "$EIP" "$N0" "$N1" "$N2" "$N3" << 'EOF'
import re, sys
path, with_id, eip, n0, n1, n2, n3 = sys.argv[1], sys.argv[2] == '1', *sys.argv[3:8]
lines = open(path).read().splitlines(keepends=True)
out, skip = [], False
for ln in lines:
    if re.match(r'^\s*Host\s+leapgnn-node\d\s*$', ln):
        skip = True
        continue
    if skip and re.match(r'^\s*(Host\s|$)', ln):
        skip = False
    if not skip:
        out.append(ln)
idline = '    IdentityFile ~/.ssh/id_ed25519_leapgnn\n' if with_id else ''
block = f"""
Host leapgnn-node0
    HostName {eip}
    User root
{idline}    ServerAliveInterval 30
Host leapgnn-node1
    HostName {n1}
    User root
{idline}    ProxyJump leapgnn-node0
Host leapgnn-node2
    HostName {n2}
    User root
{idline}    ProxyJump leapgnn-node0
Host leapgnn-node3
    HostName {n3}
    User root
{idline}    ProxyJump leapgnn-node0
"""
open(path, 'w').write(''.join(out).rstrip('\n') + '\n' + block)
print(f'rewritten: {path}')
EOF
}
rewrite_cfg "$WSL_CFG" 0
[ -f "$WIN_CFG" ] && rewrite_cfg "$WIN_CFG" 1 || echo "WARN: Windows config 不存在: $WIN_CFG"
[ -f "$WIN_KEY" ] || { echo "ERROR: Windows 私钥缺失 $WIN_KEY"; exit 1; }

echo "== 3) WSL → node0 认证实测"
if ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 "root@$EIP" 'echo WSL_AUTH_OK' 2>/tmp/ssh_err; then
  :
else
  cat /tmp/ssh_err
  echo "---- 补救（镜像不含本机公钥时）----"
  echo "  a) 知道 root 密码: ssh-copy-id root@$EIP  然后重跑本脚本"
  echo "  b) 不知道: 控制台 → 实例 → 远程登录(VNC) 进 node0 执行:"
  echo "     mkdir -p /root/.ssh && echo '$(cat $SSHKEY.pub)' >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys"
  echo "     或 控制台 → 更多 → 重置密码 后走 a)"
  exit 2
fi

echo "== 4) node0 自连 + peer 互信 accept-new（含 N0 自连，11-27 坑）"
ssh -o BatchMode=yes "root@$EIP" "for ip in $N0 $N1 $N2 $N3; do ssh-keygen -R \$ip >/dev/null 2>&1; done; for ip in $N0 $N1 $N2 $N3; do ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=8 root@\$ip 'hostname' || echo PEER_FAIL_\$ip; done"

echo "== 5) peer 主机密钥种入双端 known_hosts（经 node0 跳板扫描）"
ssh -o BatchMode=yes "root@$EIP" "ssh-keyscan -T 5 -t ed25519,rsa $N1 $N2 $N3 2>/dev/null" > /tmp/peer_keys
ssh-keyscan -T 8 -t ed25519,rsa "$EIP" 2>/dev/null > /tmp/node0_keys
cat /tmp/peer_keys /tmp/node0_keys >> "$HOME/.ssh/known_hosts"
cat /tmp/peer_keys /tmp/node0_keys >> "$WIN_KH"
echo "seeded $(wc -l < /tmp/peer_keys) peer + $(wc -l < /tmp/node0_keys) node0 keys"

echo "== 6) WSL 全链路实测（node0 + ProxyJump node1）"
ssh -o BatchMode=yes leapgnn-node0 'hostname -I' || exit 3
ssh -o BatchMode=yes leapgnn-node1 'hostname -I' || exit 3

echo "== 7) Windows ssh.exe 全链路实测（VSCode 的真实连接路径）"
/mnt/c/Windows/System32/OpenSSH/ssh.exe -o BatchMode=yes -o ConnectTimeout=15 leapgnn-node0 'echo WIN_AUTH_OK' || { echo "ERROR: Windows 侧认证失败"; exit 4; }
/mnt/c/Windows/System32/OpenSSH/ssh.exe -o BatchMode=yes -o ConnectTimeout=20 leapgnn-node1 'echo WIN_JUMP_OK' || { echo "ERROR: Windows 侧 ProxyJump 失败"; exit 4; }

echo
echo "== 全部通过。VSCode 侧操作："
echo "   1) Ctrl+Shift+P → Reload Window"
echo "   2) Ctrl+Shift+P → Remote-SSH: Connect to Host → 选 leapgnn-node0（node1-3 亦可直连）"
echo "   3) 首次选 Linux 平台；打开 /root/LeapGNN-Advanced 即可"
