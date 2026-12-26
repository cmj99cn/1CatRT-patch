#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# prefix_cache_persist_bug2_discriminate.sh — P4-BUG2 GPU discriminator (task p4bug2).
#
# Question answered by ONE run (~4 min GPU): does the greedy output divergence after a
# persist restore come from (A) the runtime mid-entry GDN checkpoint+replay path itself,
# or (B) persist save/restore corrupting the checkpoint bytes?
#
# The bench (prefix_cache_persist_bench.sh S4) compares S3 q1 COLD (cached=0, full-prefill
# GDN exact at prompt end) against S4 q1 RESTORED (mid-entry hit at the floor-16 endpoint
# checkpoint + tail replay). That conflates two properties nobody has ever separated:
#   P1  mid-entry hit + tail replay == cold full prefill, byte-for-byte (runtime path)
#   P2  a restored checkpoint replays identically to the same in-process checkpoint (persist)
# This script runs the SAME request three times at the SAME boundary and separates them:
#   O_cold     fresh server, unique-marker context (cached=0)              -> baseline
#   O_warm     same server, immediate replay (mid-entry hit + tail replay) -> runtime control
#   O_restored saveall (SIGTERM) -> restart -> replay (restored checkpoint) -> persist arm
#
# Decision matrix (exit codes):
#   exit 0  all three byte-identical (both content and reasoning)      -> NOT reproduced at
#           bench scale; report back with artifacts.
#   exit 41 O_warm != O_cold                                           -> RUNTIME mid-entry
#           replay diverges from cold even with persist untouched: persist is INNOCENT; the
#           bench byte-identity invariant is unsound for mid-entry hits (Options A/B in the
#           p4bug2 report).
#   exit 42 O_warm == O_cold and O_restored != O_warm                  -> PERSIST save/restore
#           corrupts the GDN checkpoint bytes; runtime replay is byte-exact.
#   exit 44 restored hit boundary != in-process hit boundary           -> boundary drift;
#           byte comparison invalid, inspect summary.txt cached= columns.
#   exit 1  infrastructure failure (server, curl, missing hit at all).
#
# Run exactly, on the V100 host, once `nvidia-smi` shows the cards idle:
#   bash tools/v2/prefix_cache_persist_bug2_discriminate.sh
# Artifacts land in tools/v2/results/prefix-cache-persist-bug2-<stamp>/ (untracked).
# Owner port rule: NEVER 9000-9003; default 9011, ss pre-check. Dedicated archive dir,
# wiped on start — never touches ~/1catrt-bench-cache or ~/1catrt-prefix-cache.
set -euo pipefail

usage() {
  echo "Usage: $0" >&2
  echo "Optional env: ONECAT_BENCH_MODEL ONECAT_BENCH_DRAFT ONECAT_BUG2_PERSIST_DIR" >&2
  echo "              ONECAT_BENCH_PORT (default 9011; 9000-9003 forbidden)" >&2
  exit 2
}
[[ $# -eq 0 ]] || usage

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
bin=crates/target/release/onecat
model=${ONECAT_BENCH_MODEL:-$HOME/models/Qwen4-35B-A3B-NVFP4}
draft=${ONECAT_BENCH_DRAFT:-$HOME/models/Qwen4-35B-A3B-DFlash2}
persist_dir=${ONECAT_BUG2_PERSIST_DIR:-$HOME/1catrt-bug2-discriminate}
port=${ONECAT_BENCH_PORT:-9011}
url="http://127.0.0.1:$port"
server_pid=""
served_model=""
serve_log=""
qn="哪个文件定义了 FNV-1a 64 校验和函数？函数叫什么？一句话回答。"

die() {
  echo "BUG2-DISCRIMINATE FAIL: $*" >&2
  if [[ -n "$server_pid" && -n "$serve_log" && -f "$serve_log" ]]; then
    echo "--- serve log tail ($serve_log) ---" >&2
    tail -n 40 "$serve_log" >&2 || true
  fi
  exit 1
}

case "$port" in
  9000 | 9001 | 9002 | 9003) die "port $port is reserved (owner rule): deploy on 9011" ;;
esac
for tool in curl jq python3; do
  command -v "$tool" >/dev/null || { echo "$tool is required" >&2; exit 1; }
done
[[ -x "$bin" ]] || { echo "Missing $bin — build it first (AGENTS.md §2)" >&2; exit 1; }
[[ -d "$model" && -d "$draft" ]] || die "model $model or draft $draft not found"
[[ "$persist_dir" == /* && "$persist_dir" != "/" && "$persist_dir" != "$HOME" ]] ||
  die "refusing to manage archive dir '$persist_dir'"
if command -v ss >/dev/null; then
  [[ "$(ss -ltn "sport = :$port" | tail -n +2)" == "" ]] || die "port $port is busy — free it first"
elif ! nc -z 127.0.0.1 "$port" 2>/dev/null; then
  : # nc reports the port free; fall through to the startup loop as the final judge
else
  die "port $port is busy — free it first"
fi

stamp=$(date +%Y%m%d-%H%M%S)
run_dir="tools/v2/results/prefix-cache-persist-bug2-$stamp"
mkdir -p "$run_dir/outputs" "$run_dir/prompts" "$run_dir/bodies" "$run_dir/raw"
summary="$run_dir/summary.txt"
fifo="$run_dir/.stream.fifo"
mkfifo "$fifo"
# Globals assigned by stream_request()/record_row() in the sourced lib; seeded for set -u.
# shellcheck disable=SC2034  # cross-file globals consumed inside the sourced lib
R_TTFT=0 R_TOTAL=0 R_PROMPT=0 R_COMP=0 R_CACHED=0 R_DTPS=na R_PTPS=na
export LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}"
export NO_PROXY=127.0.0.1,localhost

# Spec §11 deployment parameters, verbatim from prefix_cache_persist_bench.sh; only the
# archive dir differs. Port stays 9011 per owner rule.
serve_args=(
  serve --model "$model" --dflash2-dir "$draft"
  --tp 2 --kv-codec int8 --max-context 1048576 --max-concurrency 1
  --prefix-state-vram-ratio 0.15 --gpu-memory-util 0.92
  --mtp-steps 7 --prefill-chunk 8192 --hicache-gb 32
  --schedule-policy lpm --prefix-cache-persist "$persist_dir"
  --host 0.0.0.0 --port "$port"
)

cleanup() {
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM

wait_ready() { # $1 = serve log; $2 = label
  local log=$1 label=$2 deadline=$((SECONDS + 900)) ready
  until ready=$(curl --noproxy '*' --max-time 3 -fs "$url/health" 2>/dev/null |
    jq -r 'select(.status == "ok") | .ready_secs') && [[ -n "$ready" ]]; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      serve_log="$log"
      die "$label server died during startup"
    fi
    if ((SECONDS >= deadline)); then
      serve_log="$log"
      die "$label server not ready within 900s"
    fi
    sleep 2
  done
  echo "$label ready_secs=$ready" | tee -a "$summary"
  # shellcheck disable=SC2034  # consumed by make_body() in the sourced lib
  if ! served_model=$(curl --noproxy '*' --max-time 3 -fs "$url/v1/models" | jq -r '.data[0].id'); then
    serve_log="$log"
    die "$label: GET /v1/models failed after health went ok"
  fi
}

start_server() { # $1 = serve log; $2 = label
  : >"$1"
  "$bin" "${serve_args[@]}" >>"$1" 2>&1 &
  server_pid=$!
  serve_log="$1"
  wait_ready "$1" "$2"
}

graceful_stop() { # SIGTERM => save-once; bounded by persist save timeout (60s)
  [[ -n "$server_pid" ]] || return 0
  kill -TERM "$server_pid" 2>/dev/null || true
  local deadline=$((SECONDS + 180))
  while kill -0 "$server_pid" 2>/dev/null; do
    if ((SECONDS >= deadline)); then
      die "server did not exit 180s after SIGTERM (graceful save hung?)"
    fi
    sleep 1
  done
  wait "$server_pid" 2>/dev/null || true
  server_pid=""
}

# shellcheck source=prefix_cache_persist_bench_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/prefix_cache_persist_bench_lib.sh"

# ask <label> — replays the identical body; globals R_CACHED/R_PROMPT set by the lib.
ask() { # $1 = label; reads $run_dir/bodies/q1.json
  stream_request "$run_dir/bodies/q1.json" "$run_dir/raw/$1.sse" \
    "$run_dir/outputs/$1.txt" "$run_dir/outputs/$1.reasoning.txt"
  echo "$1 prompt=$R_PROMPT cached=$R_CACHED ttft=${R_TTFT}s" | tee -a "$summary"
}

echo "=== cold start (bug2 archive dir wiped for a clean baseline) ==="
rm -rf -- "$persist_dir"
start_server "$run_dir/serve-cold.log" "cold"

echo "=== arm 1 O_cold: unique-marker ~16k context + q1 (must be cached=0) ==="
build_ctx "$run_dir/prompts/ctx.txt" 2 "bug2-$(date +%s%N)-$RANDOM"
make_body "$run_dir/bodies/q1.json" "$run_dir/prompts/ctx.txt" "$qn" 128
ask O_cold
((R_CACHED == 0)) || die "O_cold cached=$R_CACHED != 0 — marker failed, baseline invalid"

echo "=== arm 2 O_warm: SAME body, same server (in-process mid-entry hit + tail replay) ==="
ask O_warm
warm_cached=$R_CACHED
((R_CACHED > 0)) || die "O_warm cached=0 — in-process hit missed its own entry, control invalid"

echo "=== arm 3 O_restored: SIGTERM saveall -> restart -> SAME body (restored checkpoint) ==="
graceful_stop
grep -q 'persist: saveall wrote' "$run_dir/serve-cold.log" ||
  die "no 'persist: saveall wrote' summary in cold log"
start_server "$run_dir/serve-warm.log" "warm"
grep -q 'persist: enabled dir=' "$run_dir/serve-warm.log" ||
  die "warm start logged no 'persist: enabled dir=' line before traffic"
grep -E 'persist: enabled dir=' "$run_dir/serve-warm.log" | tail -n 1 | tee -a "$summary"
downgraded=$(grep -oE 'gdn_downgraded=[0-9]+' "$run_dir/serve-warm.log" | tail -n 1 |
  grep -oE '[0-9]+$' || echo 0)
echo "warm gdn_downgraded=$downgraded" | tee -a "$summary"
ask O_restored
restored_cached=$R_CACHED
((R_CACHED > 0)) || die "O_restored cached=0 — restored prefix cache missed the context"

if ((warm_cached != restored_cached)); then
  echo "BOUNDARY DRIFT: in-process hit at $warm_cached, restored hit at $restored_cached" |
    tee -a "$summary"
  echo "Artifacts: $run_dir"
  exit 44
fi

same() { # $1 $2 = output basenames; both content and reasoning parts must diff clean
  local a=$1 b=$2 part rc=0
  for part in "" ".reasoning"; do
    if ! diff "$run_dir/outputs/$a$part.txt" "$run_dir/outputs/$b$part.txt" \
      >"$run_dir/diff.$a-vs-$b$part.txt" 2>&1; then
      head -n 6 "$run_dir/diff.$a-vs-$b$part.txt" >&2 || true
      rc=1
    fi
  done
  return "$rc"
}

verdict=0
if same O_cold O_warm; then
  warm_eq_cold=1
else
  warm_eq_cold=0
fi
if same O_warm O_restored; then
  restored_eq_warm=1
else
  restored_eq_warm=0
fi

echo "matrix: warm==cold:$warm_eq_cold restored==warm:$restored_eq_warm boundary=$warm_cached" |
  tee -a "$summary"
if ((warm_eq_cold == 1 && restored_eq_warm == 1)); then
  echo "VERDICT: not reproduced — all three arms byte-identical at boundary=$warm_cached" |
    tee -a "$summary"
elif ((warm_eq_cold == 0)); then
  verdict=41
  echo "VERDICT: RUNTIME mid-entry replay diverges from cold WITH PERSIST UNTOUCHED —" \
    "persist is innocent; bench byte-identity invariant unsound for mid-entry hits" |
    tee -a "$summary"
else
  verdict=42
  echo "VERDICT: persist save/restore corrupts the GDN checkpoint bytes (runtime replay exact)" |
    tee -a "$summary"
fi
echo "Artifacts: $run_dir"
exit "$verdict"
