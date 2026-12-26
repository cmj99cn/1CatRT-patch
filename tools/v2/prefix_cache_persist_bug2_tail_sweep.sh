#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# prefix_cache_persist_bug2_tail_sweep.sh — P4-BUG2 SAME-CORPUS TAIL-BAND SWEEP
# Pin down (or overturn) the split-save attribution of the reproduced
# cold-run != live-warm-hit divergence by sweeping the tail band 10/12/14/16 over the
# EXACT corpus and request shape that reproduced it. Pure runtime, NO persist: one server,
# four arms, each arm = cold (fresh unique marker) -> warm (same body, live mid-entry hit)
# -> byte diff of content AND reasoning.
#
# Why this exists (power analysis of the two prior runs):
#   discriminator (DIVERGED): build_ctx tier 2 real-source corpus + qn + make_body
#     (thinking on, 128 tok) -> L=17966 boundary=17952 tail 14 -> warm != cold.
#   falsify (did NOT diverge): tier-1 corpus + ~1540 synthetic pad lines, nothink/64 ->
#     identical. The corpus and request shape differed, so its nulls carry little power.
# This sweep keeps the discriminator's corpus (build_ctx tier 2 + qn + make_body/128 —
# NOT falsify's nothink/64, the positive control must reproduce its divergence) and varies
# ONLY the tail band. Endpoint checkpoint replay = floor((L-1)/16)*16 keeps all four arms
# at boundary 17952: L=17962/17964/17966/17968 -> tails 10/12/14/16.
#
# Arms and reading:
#   tail 14 (L=17966) is the POSITIVE CONTROL — it must reproduce identical=0. If it comes
#   back identical=1 the environment/corpus drifted and the experiment is INVALID (exit 3);
#   do not draw mechanism conclusions from it.
#   all four tails diverge   -> consistent with the fused-tail path (tail <= split_saves=16
#                               computed inside the big pass) -> split-save attribution SUPPORTED (exit 0)
#   tail 14 diverges but some other tail is bit-identical
#                            -> divergence is NOT monotone in the tail band -> single-factor
#                               split-save attribution INSUFFICIENT (exit 1)
# Exit codes:
#   0 = all four arms diverge (mechanism supported)
#   1 = tail 14 diverges yet at least one other arm identical (attribution insufficient)
#   2 = execution failure (server, calibration, missing cold/warm hit)
#   3 = experiment invalid (positive control tail 14 came back identical)
#
# Calibration reuses the falsify v2 scheme proven offline after gpu_falsify_chain.log: the
# marker is three space-separated alphabet letters (each an independent BPE token, constant
# count across attempts; the discriminator's variable-length random marker is fine there
# only because it never calibrated), pad lines use fixed-width numbering (注%04d填充。,
# constant tokens each) appended after the tier-2 corpus. Attempts 1+2 differ by exactly
# PROBE_LINES=50 pad lines to measure tokens-per-line, then a one-shot solve plus re-solves
# converge within 6 attempts. The fine knob (trailing 啊, ~1 token each) only ADDS tokens,
# so this works because the 3-letter marker makes the natural prompt land slightly BELOW all
# four targets (the discriminator measured 17966 with its longer random marker).
# The chat template injects a fixed ~32-token prefix ahead of the unique marker that
# legitimately hits the radix cache: cold arms must show cached <= 32. Polluted probe chains
# are harmless (owner ruling). No /tokenize endpoint exists, hence usage.prompt_tokens
# feedback.
#
# Run exactly, on the V100 host, cards idle:
#   bash tools/v2/prefix_cache_persist_bug2_tail_sweep.sh
# Artifacts land in ~/bug2-tail-sweep-results/<stamp>/ (never /tmp). Owner port rule: NEVER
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
qn="哪个文件定义了 FNV-1a 64 校验和函数？函数叫什么？一句话回答。"

die() {
  echo "BUG2-TAIL-SWEEP EXEC-FAIL: $*" >&2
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
run_dir="$HOME/bug2-tail-sweep-results/$stamp"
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
  # shellcheck disable=SC2034  # consumed by make_body() in the sourced lib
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

marker_code() { # $1 = counter -> "x y z" three space-separated alphabet letters, each an
  # independent BPE token: the marker contributes a CONSTANT token count across attempts
  # (random hex varied by +/-1-2 tokens and desynced the solver — gpu_falsify_chain.log).
  # Server is fresh per run, so in-run uniqueness suffices.
  local n=$1 alpha=abcdef
  printf '%s %s %s' "${alpha:n / 36:1}" "${alpha:n / 6 % 6:1}" "${alpha:n % 6:1}"
}

repeat_a() { # $1 = count (>=0) — fine-grained ~1-token filler (CJK char per token)
  python3 -c "import sys; sys.stdout.write('啊' * int(sys.argv[1]))" "$1"
}

# build_sweep_ctx <out> <marker> <pad_lines> — discriminator-verbatim tier-2 real-source
# corpus via build_ctx (marker on the FIRST line defeats the radix cache from block 0),
# then fixed-width pad lines appended at the tail as the calibration knob.
build_sweep_ctx() { # $1=out $2=marker $3=pad_lines
  local tmp="$1.base" i
  build_ctx "$tmp" 2 "$2"
  {
    cat "$tmp"
    for ((i = 0; i < $3; i++)); do
      printf '注%04d填充。\n' "$i"
    done
  } >"$1"
}

PROBE_LINES=50 # pad-line delta between calibration probes 1 and 2
marker_seq=0   # monotonic across arms/attempts; fresh server => in-run uniqueness suffices

# arm <name> <design_tail> <target_L> — deterministic two-probe calibration (see header),
# then warm replay of the SAME body + dual-channel byte diff + matrix row.
arm() {
  local name=$1 design_tail=$2 target=$3
  local pads=2 # natural prompt (3-letter marker) sits a few tokens BELOW the targets
  local attempt marker delta fine_n=0 cold_prompt=0 tpl=0 probe_prompt=0
  local add rem
  echo "=== arm $name: design tail=$design_tail target L=$target ===" | tee -a "$summary"
  for attempt in 1 2 3 4 5 6; do
    marker_seq=$((marker_seq + 1))
    marker=$(marker_code "$marker_seq")
    build_sweep_ctx "$run_dir/prompts/$name.ctx.txt" "$marker" "$pads"
    # Request shape VERBATIM from the discriminator (make_body, thinking on, 128 tokens):
    # the positive control must reproduce its divergence.
    make_body "$run_dir/bodies/$name.json" "$run_dir/prompts/$name.ctx.txt" \
      "$qn$(repeat_a "$fine_n")" 128
    stream_request "$run_dir/bodies/$name.json" "$run_dir/raw/$name.c$attempt.sse" \
      "$run_dir/outputs/$name.cold.txt" "$run_dir/outputs/$name.cold.reasoning.txt"
    # The chat template injects a fixed ~32-token prefix before our unique marker; that
    # prefix legitimately hits the radix cache. Anything above it means the corpus itself
    # was hit and calibration is no longer cold.
    if ((R_CACHED > 32)); then
      die "arm $name attempt $attempt cached=$R_CACHED > 32 template prefix — corpus was hit, marker failed to keep it cold"
    fi
    cold_prompt=$R_PROMPT
    delta=$((target - R_PROMPT))
    echo "$name calib attempt=$attempt prompt=$R_PROMPT delta=$delta pads=$pads fine=$fine_n tpl=${tpl:-measuring}" |
      tee -a "$summary"
    if ((delta == 0)); then break; fi
    case $attempt in
      1) # probe baseline; attempt 2 adds exactly PROBE_LINES pad lines
        probe_prompt=$R_PROMPT
        pads=$((pads + PROBE_LINES))
        ;;
      *) # solve (attempt>=2): tpl known from the two probes; truncate-toward-zero coarse
         # step, the fine knob (1 啊 = 1 token) keeps the remainder >= 0
        if ((attempt == 2)); then
          tpl=$(((R_PROMPT - probe_prompt + PROBE_LINES / 2) / PROBE_LINES))
          if ((tpl <= 0)); then
            die "arm $name pad line yields $tpl tokens — calibration impossible"
          fi
        fi
        add=$((delta / tpl))
        pads=$((pads + add))
        rem=$((delta - add * tpl))
        if ((rem > 0)); then
          fine_n=$((fine_n + rem))
        elif ((fine_n >= -rem)); then
          fine_n=$((fine_n + rem))
        else
          pads=$((pads - 1))
          fine_n=$((fine_n + rem + tpl))
        fi
        if ((pads < 0)); then die "arm $name natural corpus above target $target"; fi
        ;;
    esac
  done
  if ((cold_prompt != target)); then
    die "arm $name calibration failed after 6 attempts (last prompt=$cold_prompt target=$target)"
  fi
  echo "$name COLD prompt=$cold_prompt cached=$R_CACHED(<=32 template)" | tee -a "$summary"
  stream_request "$run_dir/bodies/$name.json" "$run_dir/raw/$name.w.sse" \
    "$run_dir/outputs/$name.warm.txt" "$run_dir/outputs/$name.warm.reasoning.txt"
  local boundary=$R_CACHED tail=$((R_PROMPT - R_CACHED))
  if ((R_CACHED == 0)); then
    die "arm $name warm cached=0 — live hit missed its own entry"
  fi
  local identical=1 part note=""
  for part in "" ".reasoning"; do
    if ! diff "$run_dir/outputs/$name.cold$part.txt" "$run_dir/outputs/$name.warm$part.txt" \
      >"$run_dir/diff.$name$part.txt" 2>&1; then
      identical=0
      head -n 6 "$run_dir/diff.$name$part.txt" >&2 || true
    fi
  done
  if ((tail != design_tail)); then
    note=" TAIL-NOTE(designed=$design_tail observed=$tail boundary=$boundary)"
  fi
  echo "$name WARM prompt=$R_PROMPT cached=$boundary tail=$tail identical=$identical$note" |
    tee -a "$summary"
  printf -v "ARM_${name}_tail" '%s' "$tail"
  printf -v "ARM_${name}_bound" '%s' "$boundary"
  printf -v "ARM_${name}_ident" '%s' "$identical"
}

echo "=== single server, NO persist (same-corpus tail-band sweep) ==="
start_server "$run_dir/serve.log"

# Endpoint checkpoint floor((L-1)/16)*16 = 17952 for all four targets -> tails 10/12/14/16.
arm T10 10 17962
arm T12 12 17964
arm T14 14 17966 # POSITIVE CONTROL: discriminator-identical L, must diverge
arm T16 16 17968

graceful_stop

# --- matrix + verdict --------------------------------------------------------
echo "=== 四臂矩阵 (measured boundary; designed=17952) ===" | tee -a "$summary"
diverge_n=0
ident_arms=""
for n in T10 T12 T14 T16; do
  bound_var="ARM_${n}_bound"
  tail_var="ARM_${n}_tail"
  ident_var="ARM_${n}_ident"
  echo "tail=${n#T} boundary=${!bound_var} identical=${!ident_var}" | tee -a "$summary"
  if [[ "${!ident_var}" == "0" ]]; then
    diverge_n=$((diverge_n + 1))
  else
    ident_arms="$ident_arms ${n#T}"
  fi
done
if [[ "${ARM_T14_ident}" == "1" ]]; then
  echo "EXPERIMENT-INVALID: 正对照 tail14（判别实验同语料同请求形状的 L=17966）竟逐位一致 — 环境/语料漂移，不下机制结论" |
    tee -a "$summary"
  echo "Artifacts: $run_dir"
  exit 3
fi
if ((diverge_n == 4)); then
  echo "VERDICT: 四臂尾带 10/12/14/16 全部分叉 — 与融合尾带路径一致（尾带 ≤ split_saves=16 全在大 pass 内算），split-save 归因获支持" |
    tee -a "$summary"
  echo "Artifacts: $run_dir"
  exit 0
fi
echo "VERDICT: tail14 分叉但尾带${ident_arms# }逐位一致 — 分叉非单调随尾带，split-save 单因子归因不足（查其它 batch 形状相关因子）" |
  tee -a "$summary"
echo "Artifacts: $run_dir"
exit 1
