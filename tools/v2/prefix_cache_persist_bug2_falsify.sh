#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# prefix_cache_persist_bug2_falsify.sh — P4-BUG2 root-cause FALSIFICATION experiment
# (task-p4bug2-rootcause.md §3, discriminating pair B2 + A). Pure runtime, NO persist: one
# server, two arms, each arm = cold (fresh unique marker) -> warm (same body, live mid-entry
# hit) -> byte diff of content AND reasoning. temperature=0, max_tokens=64,
# enable_thinking=false.
#
# Mechanism under test (#2129 split-save fusion): the cold tail rows are computed INSIDE the
# big pass (rows.1 <= split_saves=16 -> no pass chop) while the warm tail replays as its own
# small pass -> batch-shape-dependent GEMM/attention rounding -> greedy divergence.
#
# Predictions (report §3, owner ruling: B1 arm dropped — the endpoint checkpoint formula
# replay = floor((prompt_len-1)/16)*16 (prefix_boundaries.rs:115) caps the tail at <= 16, so
# B1's designed tail-17 forced chop is structurally unreachable):
#   B2  L=17968  tail 16 <= split_saves=16 -> split-save fusion      -> DIVERGE
#   A   L=16398  replay=16384=2x8192       -> tail is its own pass   -> PASS
# Exit codes:
#   0 = B2 diverges AND A passes  -> split-save fusion CONFIRMED
#   1 = B2 passes (mechanism falsified: look at checkpoint capture/load or kernel
#       nondeterminism) OR A diverges (chunk-tiling interaction beyond the pass boundary)
#   2 = execution failure (server, calibration, missing cold/warm hit)
#
# Calibration (deterministic; the v1 free-form marker oscillated +/-2 tokens per attempt and
# never converged — gpu_falsify_chain.log): the marker is three space-separated alphabet
# letters (each an independent BPE token, constant count; random hex varied its merge pattern
# and desynced the solver); pad lines use fixed-width numbering (注%04d填充。) so each pad
# line contributes a constant token count.
# Attempts 1+2 differ by exactly PROBE_LINES=50 pad lines; the deficit is then solved
# (pads += delta/tpl, remainder as trailing 啊 tokens) and attempts 3..6 re-solve, converging
# by attempt 3-4. The server is fresh per run, so an in-run-unique marker keeps every
# attempt cold from block 0 (beyond the ~32-token chat-template prefix). Polluted probe
# chains are harmless (owner ruling). No /tokenize endpoint exists, hence this
# usage.prompt_tokens feedback design.
# Each attempt uses a FRESH marker (cold from block 0 beyond the ~32-token chat-template
# prefix); the attempt whose prompt_tokens == L becomes the measured cold arm. Polluted
# probe chains are harmless (owner ruling). No /tokenize endpoint exists, hence this
# usage.prompt_tokens feedback design.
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
# every attempt cache-cold (beyond the fixed chat-template prefix); the fixed-width pad
# numbering keeps every pad line at a constant token count for deterministic calibration.
build_falsify_ctx() { # $1=out $2=base $3=pad_lines $4=marker
  {
    printf '// bug2-falsify unique marker: %s\n\n' "$4"
    cat "$2"
    local i
    for ((i = 0; i < $3; i++)); do
      printf '注%04d填充。\n' "$i"
    done
  } >"$1"
}

marker_code() { # $1 = counter (0..215) -> "x y z" three space-separated alphabet letters.
  # Single letters flanked by spaces are separate BPE tokens in any tokenizer, so the marker
  # contributes a CONSTANT token count across attempts (random hex varied by +/-1-2 tokens
  # and desynced the solver — gpu_falsify_chain.log). Server is fresh per run, so in-run
  # uniqueness suffices.
  local n=$1 alpha=abcdef
  printf '%s %s %s' "${alpha:n / 36:1}" "${alpha:n / 6 % 6:1}" "${alpha:n % 6:1}"
}

repeat_a() { # $1 = count (>=0) — fine-grained ~1-token filler (CJK char per token)
  python3 -c "import sys; sys.stdout.write('啊' * int(sys.argv[1]))" "$1"
}

PROBE_LINES=50 # pad-line delta between calibration probes 1 and 2
marker_seq=0   # monotonic across arms/attempts; fresh server => in-run uniqueness suffices

# arm <name> <target_L> <prediction pass|diverge> <base_ctx> <init_pads>
# Deterministic two-probe calibration (see header), then warm replay + byte diff.
arm() {
  local name=$1 target=$2 pred=$3 base=$4 pads=$5
  local q="哪个文件定义了 FNV-1a 64 校验和函数？函数叫什么？一句话回答。"
  local attempt marker delta fine_n=0 cold_prompt=0 tpl=0 probe_prompt=0
  local add rem
  echo "=== arm $name: target L=$target predicted=$pred ===" | tee -a "$summary"
  for attempt in 1 2 3 4 5 6; do
    marker_seq=$((marker_seq + 1))
    marker=$(marker_code "$marker_seq")
    build_falsify_ctx "$run_dir/prompts/$name.ctx.txt" "$base" "$pads" "$marker"
    make_body_nothink "$run_dir/bodies/$name.json" "$run_dir/prompts/$name.ctx.txt" \
      "$q$(repeat_a "$fine_n")" 64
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
      1) # probe baseline; attempt 2 adds exactly PROBE_LINES pad lines so the marker's
         # +/-1-token content noise washes out of the tokens-per-line measurement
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
        if ((pads < 0)); then die "arm $name corpus tier too big for target $target"; fi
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
  local identical=1 part
  for part in "" ".reasoning"; do
    if ! diff "$run_dir/outputs/$name.cold$part.txt" "$run_dir/outputs/$name.warm$part.txt" \
      >"$run_dir/diff.$name$part.txt" 2>&1; then
      identical=0
      head -n 6 "$run_dir/diff.$name$part.txt" >&2 || true
    fi
  done
  echo "$name WARM prompt=$R_PROMPT cached=$boundary tail=$tail identical=$identical" |
    tee -a "$summary"
  printf -v "ARM_${name}_tail" '%s' "$tail"
  printf -v "ARM_${name}_ident" '%s' "$identical"
}

echo "=== single server, NO persist (runtime-only falsification) ==="
start_server "$run_dir/serve.log"

# Corpus base once (bench build_ctx tier 1 — small; the padding tail builds both tiers).
build_ctx "$run_dir/prompts/base.ctx.txt" 1 ""

# init pads: (target - base~5.6k - marker/q ~55) / ~7 tokens-per-line (probes correct it)
arm B2 17968 diverge "$run_dir/prompts/base.ctx.txt" 1750
arm A 16398 pass "$run_dir/prompts/base.ctx.txt" 1530

graceful_stop

# --- verdict (owner ruling: B2 + A discriminating pair; B1 dropped as structurally
# unreachable, see header) ---------------------------------------------------
echo "=== 判读 (report §3): B2(17968 尾带16)分叉 + A(16398 尾带14、pass 末)过 -> 实锤 split-save 融合 ===" |
  tee -a "$summary"
for row in "B2 diverge" "A pass"; do
  read -r n pred <<<"$row"
  ident_var="ARM_${n}_ident"
  tail_var="ARM_${n}_tail"
  observed=diverge
  if [[ "${!ident_var}" == "1" ]]; then observed=pass; fi
  echo "arm $n: predicted=$pred observed=$observed tail=${!tail_var}" | tee -a "$summary"
done
if [[ "${ARM_B2_ident}" == "0" && "${ARM_A_ident}" == "1" ]]; then
  echo "VERDICT: B2 分叉 + A 过 — 实锤 split-save 融合（独立尾带 pass vs 融合尾带）" | tee -a "$summary"
  echo "Artifacts: $run_dir"
  exit 0
fi
if [[ "${ARM_B2_ident}" == "1" ]]; then
  echo "VERDICT: B2 融合尾带竟逐位一致 — 机制假设被证伪，转查 checkpoint 捕获/装载或内核非确定性" |
    tee -a "$summary"
else
  echo "VERDICT: A 竟分叉 — pass 边界对齐仍不等，另有 chunk-tiling 交互或捕获路径问题（判读矩阵行 2/3）" |
    tee -a "$summary"
fi
echo "Artifacts: $run_dir"
exit 1
