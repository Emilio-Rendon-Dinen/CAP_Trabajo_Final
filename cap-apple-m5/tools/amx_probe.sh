#!/usr/bin/env bash
# B4 · BLIS-AMX 归因证据采集（在 Mac 上执行，不在 Linux PC）
# 用法: bash tools/amx_probe.sh <blis_bench 二进制> <N> <sgemm|dgemm>
# 目的: 证明 kernel 真的走了 aaplmx，而不是落到通用路径/Accelerate。
# 协议要求: 符号 + 反汇编 + 热路径进入计数，三者留一即可判定；单独看符号不算。

set -euo pipefail
BIN="${1:?需要二进制路径}"
N="${2:?需要矩阵尺寸}"
IMPL="${3:-blis_sgemm}"

mkdir -p evidence/amx
TAG="${IMPL}_n${N}"

echo "=== [1/4] 二进制信息 ===" > "evidence/amx/${TAG}_info.txt"
file "$BIN" >> "evidence/amx/${TAG}_info.txt" 2>&1
echo "--- 链接库（otool -L）---" >> "evidence/amx/${TAG}_info.txt"
otool -L "$BIN" >> "evidence/amx/${TAG}_info.txt" 2>&1 || true

echo "=== [2/4] aaplmx 符号（nm）===" > "evidence/amx/${TAG}_symbols.txt"
nm -gU "$BIN" 2>/dev/null | grep -i -E 'aaplmx|amx|sgemm|dgemm' >> "evidence/amx/${TAG}_symbols.txt" || true
echo "(空结果 = 静态链接的 BLIS 可能剥离符号，不代表未走 AMX)" >> "evidence/amx/${TAG}_symbols.txt"

echo "=== [3/4] 反汇编查找 AMX 指令 ===" > "evidence/amx/${TAG}_disasm.txt"
# Apple AMX 通过系统寄存器访问，反汇编通常看不到独立 AMX 助记符；
# 这里记录调用点附近的汇编供人工核对，不作为唯一证据。
objdump -d "$BIN" 2>/dev/null | grep -i -A4 -B4 -E 'sgemm|dgemm' | head -200 >> "evidence/amx/${TAG}_disasm.txt" || true

echo "=== [4/4] 热路径进入计数（lldb 断点）==="
# 需要知道实际 kernel 符号名；若 nm 为空则改用采样 profile。
cat > "evidence/amx/${TAG}_lldb.cmd" <<EOF
breakpoint set --name bli_sgemm_aaplmx
breakpoint set --name bli_dgemm_aaplmx
run --impl ${IMPL} --n ${N} --a data/${N}/A.f32 --b data/${N}/B.f32 --out C.f32 --warmups 0 --reps 1
breakpoint list
thread backtrace
quit
EOF
echo "手动执行: lldb -s evidence/amx/${TAG}_lldb.cmd -- $BIN"
echo "若断点命中 -> 有 AMX kernel 进入证据；若未命中 -> 用 Instruments 采样并保存 trace 摘录。"

echo "证据目录: evidence/amx/"
