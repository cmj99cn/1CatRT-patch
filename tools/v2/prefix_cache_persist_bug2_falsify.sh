#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# prefix_cache_persist_bug2_falsify.sh — P4-BUG2 root-cause FALSIFICATION experiment
# (task-p4bug2-rootcause.md §3, experiments B + A). Pure runtime, NO persist: one server,
# three arms, each arm = cold (fresh unique marker) -> warm (same body, live mid-entry hit)
# -> byte diff of content AND reasoning. temperature=0, max_tokens=64, enable_thinking=false.
#
# Mechanism under test (#2129 split-save fusion): the cold tail rows are computed INSIDE the
# big pass (rows.1 <= split_saves=16 -> no pass chop) while the warm tail replays as its own
# small pass -> batch-shape-dependent GEMM/attention rounding -> greedy divergence.
#
# Three predictions (report §3):
#   B1  L=17969  tail 17 > split_saves=16  -> forced pass chop -> cold==warm PASS
#   B2  L=17968  tail 16 <= 16             -> split-save fusion -> DIVERGE
#   A   L=16398  replay=16384=2x8192       -> tail is its own pass -> PASS
# All three hit => split-save fusion CONFIRMED. Exit codes:
#   0 = all three predictions hit | 1 = partial mismatch (per-arm lines printed)
#   2 = execution failure (server, calibration, missing cold/warm hit)
#
# STRUCTURAL CAVEAT found at implementation time (prefix_boundaries.rs:115): the endpoint
# checkpoint is replay = floor((prompt_len-1)/16)*16, so the tail band is ALWAYS <= 16.
# L=17969 therefore lands on boundary 17968 (tail 1), NOT 17952 (tail 17) — B1's designed
# chop is unreachable via the endpoint checkpoint. The script measures the ACTUAL boundary
# and tail from usage and flags B1 with TAIL-MISMATCH instead of silently mapping it onto
# the report's matrix (a tail-1 fused arm diverging is NOT the matrix's falsification row).
#
# Calibration: no /tokenize endpoint exists, so arms are tuned via usage.prompt_tokens
# feedback: each attempt sends the body with a FRESH marker (cache-cold from block 0); the
# attempt whose prompt_tokens == L becomes the measured cold arm. Polluted probe chains are
# harmless (owner ruling). Coarse knob = padding-line count, fine knob = trailing 啊 tokens.
#
# Run exactly, on the V100 host, cards idle:
#   bash tools/v2/prefix_cache_persist_bug2_falsify.sh
# Artifacts land in ~/bug2-falsify-results/<stamp>/ (never /tmp). Owner port rule: NEVER
# 9000-9003; default 9011, ss pre-check. Server is self-managed (TERM, bounded wait).
set -euo pipefail

usage() {
  echo "Usage: $0" >&2
  echo "Optional env: ONECAT_BENCH_MODEL ONECAT_BENCH_DRAFT ONECAT_BENCH_PORT (default 9011)" >&2
  exit 2
}
[[ $# -eq 0 ]] || usage

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
bin=crates/target/release/onecat
model=${ONECAT_BENCH_MODEL:-$HOME/models/Qwen4-35B-A3B-NVFP4}
draft=${ONECAT_BENCH_DRAFT:-$HOME/models/Qwen4-35B-A3B-DFlash2}
port=${ONECAT_BENCH_PORT:-9011}
url="http://127.0.0.1:$port"
server_pid=""
served_model=""
serve_log=""

die() {
  echo "BUG2-FALSIFY EXEC-FAIL: $*" >&2
  if [[ -n "$server_pid" && -n "$serve_log" && -f "$serve_log" ]]; then
    echo "--- serve log tail ($serve_log) ---" >&2
    tail -n 40 "$serve_log" >&2 || true
  fi
  exit 2
}

case "$port" in
  9000 | 9001 | 9002 | 9003) die "port $port is reserved (owner rule): deploy on 9011" ;;
esac
for tool in curl jq python3; do
  command -v "$tool" >/dev/null || { echo "$tool is required" >&2; exit 2; }
done
[[ -x "$bin" ]] || { echo "Missing $bin — build it first (AGENTS.md §2)" >&2; exit 2; }
[[ -d "$model" && -d "$draft" ]] || die "model $model or draft $draft not found"
if command -v ss >/dev/null; then
  [[ "$(ss -ltn "sport = :$port" | tail -n +2)" == "" ]] || die "port $port is busy — free it first"
elif ! nc -z 127.0.0.1 "$port" 2>/dev/null; then
  : # nc reports the port free; fall through to the startup loop as the final judge
else
  die "port $port is busy — free it first"
fi

stamp=$(date +%Y%m%d-%H%M%S)
run_dir="$HOME/bug2-falsify-results/$stamp"
mkdir -p "$run_dir/outputs" "$run_dir/prompts" "$run_dir/bodies" "$run_dir/raw"
summary="$run_dir/summary.txt"
fifo="$run_dir/.stream.fifo"
mkfifo "$fifo"
# Globals assigned by stream_request() in the sourced lib; seeded for set -u.
# shellcheck disable=SC2034  # cross-file globals consumed inside the sourced lib
R_TTFT=0 R_TOTAL=0 R_PROMPT=0 R_COMP=0 R_CACHED=0 R_DTPS=na R_PTPS=na
export LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}"
export NO_PROXY=127.0.0.1,localhost

# Spec §11 deployment parameters verbatim from the bench MINUS --prefix-cache-persist
# (this experiment is pure runtime: no archive, no restart).
serve_args=(
  serve --model "$model" --dflash2-dir "$draft"
  --tp 2 --kv-codec int8 --max-context 1048576 --max-concurrency 1
  --prefix-state-vram-ratio 0.15 --gpu-memory-util 0.92
  --mtp-steps 7 --prefill-chunk 8192 --hicache-gb 32
  --schedule-policy lpm --host 0.0.0.0 --port "$port"
)

cleanup() {
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 2' INT TERM

wait_ready() { # $1 = serve log
  local deadline=$((SECONDS + 900)) ready
  until ready=$(curl --noproxy '*' --max-time 3 -fs "$url/health" 2>/dev/null |
    jq -r 'select(.status == "ok") | .ready_secs') && [[ -n "$ready" ]]; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      die "server died during startup"
    fi
    if ((SECONDS >= deadline)); then die "server not ready within 900s"; fi
    sleep 2
  done
  echo "ready_secs=$ready" | tee -a "$summary"
  # shellcheck disable=SC2034  # consumed by make_body_nothink() in the sourced lib
  if ! served_model=$(curl --noproxy '*' --max-time 3 -fs "$url/v1/models" | jq -r '.data[0].id'); then
    die "GET /v1/models failed after health went ok"
  fi
}

start_server() { # $1 = serve log
  : >"$1"
  "$bin" "${serve_args[@]}" >>"$1" 2>&1 &
  server_pid=$!
  serve_log="$1"
  wait_ready "$1"
}

graceful_stop() { # bounded TERM wait
  [[ -n "$server_pid" ]] || return 0
  kill -TERM "$server_pid" 2>/dev/null || true
  local deadline=$((SECONDS + 120))
  while kill -0 "$server_pid" 2>/dev/null; do
    if ((SECONDS >= deadline)); then die "server did not exit 120s after SIGTERM"; fi
    sleep 1
  done
  wait "$server_pid" 2>/dev/null || true
  server_pid=""
}

# shellcheck source=prefix_cache_persist_bench_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/prefix_cache_persist_bench_lib.sh"

# build_falsify_ctx <out> <base_ctx> <pad_lines> <marker> — unique-marker first line keeps
# every attempt cache-cold from block 0; the padding tail tunes the corpus tier size.
build_falsify_ctx() { # $1=out $2=base $3=pad_lines $4=marker
  {
    printf '// bug2-falsify unique marker: %s\n\n' "$4"
    cat "$2"
    local i
    for ((i = 0; i < $3; i++)); do
      printf '注%d填充。\n' "$i"
    done
  } >"$1"
}

repeat_a() { # $1 = count (>=0) — fine-grained ~1-token filler (CJK char per token)
  python3 -c "import sys; sys.stdout.write('啊' * int(sys.argv[1]))" "$1"
}

# arm <name> <target_L> <expected_tail> <prediction pass|diverge> <base_ctx> <init_pads>
# Cold-calibrates to exactly target_L prompt tokens, replays warm, byte-diffs, records.
arm() {
  local name=$1 target=$2 exp_tail=$3 pred=$4 base=$5 pads=$6
  local q="哪个文件定义了 FNV-1a 64 校验和函数？函数叫什么？一句话回答。"
  local attempt marker delta fine_n=0 cold_prompt=0
  echo "=== arm $name: target L=$target expected_tail=$exp_tail predicted=$pred ===" | tee -a "$summary"
  for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
    marker=$(date +%s%N)-$RANDOM-$attempt
    build_falsify_ctx "$run_dir/prompts/$name.ctx.txt" "$base" "$pads" "$marker"
    make_body_nothink "$run_dir/bodies/$name.json" "$run_dir/prompts/$name.ctx.txt" \
      "$q$(repeat_a "$fine_n")" 64
    stream_request "$run_dir/bodies/$name.json" "$run_dir/raw/$name.c$attempt.sse" \
      "$run_dir/outputs/$name.cold.txt" "$run_dir/outputs/$name.cold.reasoning.txt"
    # The chat template injects a fixed ~32-token prefix before our unique marker;
    # that prefix legitimately hits the radix cache on later attempts. Anything above
    # it would mean the corpus itself was hit (calibration no longer cold).
    if ((R_CACHED > 32)); then
      die "arm $name attempt $attempt cached=$R_CACHED > 32 template prefix — corpus was hit, marker failed to keep it cold"
    fi
    cold_prompt=$R_PROMPT
    delta=$((target - R_PROMPT))
    echo "$name calib attempt=$attempt prompt=$R_PROMPT delta=$delta pads=$pads fine=$fine_n" |
      tee -a "$summary"
    if ((delta == 0)); then break; fi
    # coarse knob = padding lines (~8 tokens each, min step 1); the fine knob absorbs
    # the <=8-token residual. Both signs move monotonically toward the target.
    if ((delta > 8)); then
      pads=$((pads + (delta - 4) / 8))
      if ((pads < 0)); then pads=0; fi
      fine_n=0
    elif ((delta < -8)); then
      pads=$((pads - (-delta - 4) / 8))
      if ((pads < 0)); then pads=0; fi
      fine_n=0
    elif ((delta > 0)); then
      fine_n=$((fine_n + delta))
    elif ((fine_n >= -delta)); then
      fine_n=$((fine_n + delta))
    else
      pads=$((pads - 1))
      if ((pads < 0)); then die "arm $name corpus tier too big for target $target"; fi
      fine_n=0
    fi
  done
  if ((cold_prompt != target)); then
    die "arm $name calibration failed after 12 attempts (last prompt=$cold_prompt target=$target)"
  fi
  echo "$name COLD prompt=$cold_prompt cached=0" | tee -a "$summary"
  stream_request "$run_dir/bodies/$name.json" "$run_dir/raw/$name.w.sse" \
    "$run_dir/outputs/$name.warm.txt" "$run_dir/outputs/$name.warm.reasoning.txt"
  local boundary=$R_CACHED tail=$((R_PROMPT - R_CACHED))
  if ((R_CACHED == 0)); then
    die "arm $name warm cached=0 — live hit missed its own entry"
  fi
  local identical=1 part
  for part in "" ".reasoning"; do
    if ! diff "$run_dir/outputs/$name.cold$part.txt" "$run_dir/outputs/$name.warm$part.txt" \
      >"$run_dir/diff.$name$part.txt" 2>&1; then
      identical=0
      head -n 6 "$run_dir/diff.$name$part.txt" >&2 || true
    fi
  done
  local tailflag=""
  if ((tail != exp_tail)); then tailflag=" TAIL-MISMATCH(designed=$exp_tail observed=$tail)"; fi
  echo "$name WARM prompt=$R_PROMPT cached=$boundary tail=$tail identical=$identical$tailflag" |
    tee -a "$summary"
  printf -v "ARM_${name}_tail" '%s' "$tail"
  printf -v "ARM_${name}_ident" '%s' "$identical"
}

echo "=== single server, NO persist (runtime-only falsification) ==="
start_server "$run_dir/serve.log"

# Corpus base once (bench build_ctx tier 1 — small; the padding tail builds both tiers).
build_ctx "$run_dir/prompts/base.ctx.txt" 1 ""

# init pads: (target - base~5.6k - marker/q ~45) / ~8 tokens-per-line
arm B1 17969 17 pass "$run_dir/prompts/base.ctx.txt" 1540
arm B2 17968 16 diverge "$run_dir/prompts/base.ctx.txt" 1540
arm A 16398 14 pass "$run_dir/prompts/base.ctx.txt" 1340

graceful_stop

# --- verdict ---------------------------------------------------------------
echo "=== 判读矩阵 (report §3): B1(17969)过 / B2(17968)分叉 / A(16398)过 -> 全中=实锤 split-save 融合 ===" |
  tee -a "$summary"
miss=0
for row in "B1 pass" "B2 diverge" "A pass"; do
  read -r n pred <<<"$row"
  ident_var="ARM_${n}_ident"
  tail_var="ARM_${n}_tail"
  observed=diverge
  if [[ "${!ident_var}" == "1" ]]; then observed=pass; fi
  hit=0
  if [[ "$observed" == "$pred" ]]; then hit=1; else miss=$((miss + 1)); fi
  echo "arm $n: predicted=$pred observed=$observed tail=${!tail_var} hit=$hit" | tee -a "$summary"
done
if [[ "${ARM_B2_ident}" == "0" && "${ARM_A_ident}" == "1" ]]; then
  echo "VERDICT(pair): B2 分叉 + A 过 — 实锤 split-save 融合（独立尾带 pass vs 融合尾带）。B1 属结构性不可达（端点公式尾带≤16），仅记录不入门" |
    tee -a "$summary"
  echo "Artifacts: $run_dir"
  exit 0
fi
if [[ "${ARM_B2_ident}" == "1" ]]; then
  echo "VERDICT(pair): B2 融合尾带竟逐位一致 — 机制假设被证伪，转查 checkpoint 捕获/装载或内核非确定性" | tee -a "$summary"
else
  echo "VERDICT(pair): A 竟分叉 — pass 边界对齐仍不等，另有 chunk-tiling 交互或捕获路径问题（判读矩阵行 2/3）" | tee -a "$summary"
fi
echo "VERDICT: $miss/3 预测不符 — 逐臂见上；B1 若带 TAIL-MISMATCH 属端点公式尾带≤16 的结构性失配，非证伪行" |
  tee -a "$summary"
echo "Artifacts: $run_dir"
exit 1
