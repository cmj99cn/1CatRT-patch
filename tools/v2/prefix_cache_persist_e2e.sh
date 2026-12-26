#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# GPU end-to-end acceptance for `--prefix-cache-persist` (spec §9 GPU stage, task 12).
#
# Lifecycle per iteration (repeated twice): start with the spec §11 deployment flags ->
# N=6 same-session continuation rounds (content + reasoning archived per round, request bodies
# pinned to disk) -> WARM ARM: resend the SAME 6 pinned bodies on the live server as
# independent completions (no conversation continuation) -> `kill -TERM` -> assert index.bin +
# entry files -> restart with the same flags -> assert the `persist: restored` /
# `persist: enabled dir=` summary line BEFORE any traffic -> resend the SAME 6 pinned bodies ->
# per-round `diff` of content AND reasoning byte-identical against the WARM-ARM baseline
# (Ruling P4-BUG2: restored==live-hit is the hard invariant; post-vs-pre cold is informational
# only — v2.1.0 mid-entry hit + tail replay is not bit-associative with cold full prefill, GDN
# chunked scan; discriminator exit 41 restored==warm:1 warm==cold:0, /home/cmj/gpu_bug2_chain.log).
# Cascade trap: every round's baseline is ONLY its own pre-TERM warm-arm body — post rounds
# replay pinned bodies and never feed their own completions forward, so no post round can
# silently re-baseline the next one.
#
# Execution status: v2.0.0 acceptance ran PASS (2 iterations, 2026-12-25); v2.1.0 run 2026-12-26
# green on save/restore but old cold-baseline identity assertion unsound (Ruling P4-BUG2) —
# re-baselined to the warm-hit arm, GPU re-run pending. Needs both V100s free.
# Run exactly, on the V100 host, once `nvidia-smi` shows the cards idle:
#   bash tools/v2/prefix_cache_persist_e2e.sh
# Exit 0 = every assertion passed. Artifacts land in tools/v2/results/<stamp>/ (untracked).
# The archive dir is the persistent ~/1catrt-prefix-cache (persist rejects /tmp by design).
#
# Owner port rule: NEVER 9000-9003; deployment is pinned to --port 9011 (pre-checked free).
set -euo pipefail

usage() {
  echo "Usage: $0" >&2
  echo "Optional env: ONECAT_E2E_MODEL ONECAT_E2E_DRAFT ONECAT_E2E_PERSIST_DIR" >&2
  echo "              ONECAT_E2E_PORT (default 9011; 9000-9003 forbidden) ONECAT_E2E_MAX_TOKENS" >&2
  exit 2
}
[[ $# -eq 0 ]] || usage

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
bin=crates/target/release/onecat
model=${ONECAT_E2E_MODEL:-$HOME/models/Qwen4-35B-A3B-NVFP4}
draft=${ONECAT_E2E_DRAFT:-$HOME/models/Qwen4-35B-A3B-DFlash2}
persist_dir=${ONECAT_E2E_PERSIST_DIR:-$HOME/1catrt-prefix-cache}
port=${ONECAT_E2E_PORT:-9011}
rounds=6
loops=2
max_tokens=${ONECAT_E2E_MAX_TOKENS:-128}
url="http://127.0.0.1:$port"
server_pid=""
served_model=""

die() {
  echo "E2E FAIL: $*" >&2
  if [[ -n "${1:-}" && -n "${DIAG_LOG:-}" && -f "$DIAG_LOG" ]]; then
    echo "--- serve log tail ($DIAG_LOG) ---" >&2
    tail -n 40 "$DIAG_LOG" >&2 || true
    echo "--- archive listing ($persist_dir) ---" >&2
    ls -la "$persist_dir" >&2 || true
  fi
  exit 1
}
diag() { DIAG_LOG=${1:-}; }
diag ""

case "$port" in
  9000 | 9001 | 9002 | 9003) die "port $port is reserved (owner rule): deploy on 9011" ;;
esac
command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
command -v jq >/dev/null || { echo "jq is required" >&2; exit 1; }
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
run_dir="tools/v2/results/prefix-cache-persist-e2e-$stamp"
mkdir -p "$run_dir"
summary="$run_dir/summary.txt"
export LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}"
export NO_PROXY=127.0.0.1,localhost

# Spec §11 deployment parameters, verbatim (host/port appended per owner rule).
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

echo "=== [0] onecat plan (archived to $run_dir/plan.json) ==="
"$bin" plan --model "$model" --dflash2-dir "$draft" \
  --tp 2 --kv-codec int8 --max-context 1048576 --max-concurrency 1 \
  --prefix-state-vram-ratio 0.15 --gpu-memory-util 0.92 \
  --mtp-steps 7 --prefill-chunk 8192 --hicache-gb 32 \
  --schedule-policy lpm --json >"$run_dir/plan.json"
jq -e '. != null' "$run_dir/plan.json" >/dev/null || die "plan --json produced no JSON"

wait_ready() { # $1 = serve log; $2 = label
  local log=$1 label=$2 deadline=$((SECONDS + 900)) ready
  until ready=$(curl --noproxy '*' --max-time 3 -fs "$url/health" 2>/dev/null |
    jq -r 'select(.status == "ok") | .ready_secs') && [[ -n "$ready" ]]; do
    if ! kill -0 "$server_pid" 2>/dev/null; then
      diag "$log"
      die "$label server died during startup"
    fi
    if ((SECONDS >= deadline)); then
      diag "$log"
      die "$label server not ready within 900s"
    fi
    sleep 2
  done
  echo "$label ready_secs=$ready" | tee -a "$summary"
  if ! served_model=$(curl --noproxy '*' --max-time 3 -fs "$url/v1/models" | jq -r '.data[0].id'); then
    diag "$log"
    die "$label: GET /v1/models failed after health went ok"
  fi
}

start_server() { # $1 = serve log; $2 = label
  : >"$1"
  "$bin" "${serve_args[@]}" >>"$1" 2>&1 &
  server_pid=$!
  wait_ready "$1" "$2"
}

graceful_stop() { # SIGTERM => spec §7 save-once; bounded by persist save timeout (60s)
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

scrape_metrics() { # ttft_sum ttft_count prefix_hits cached_tokens
  curl --noproxy '*' --max-time 5 -fs "$url/metrics" | awk '
    /^onecat_time_to_first_token_seconds_sum[{ ]/   {s = $NF}
    /^onecat_time_to_first_token_seconds_count[{ ]/ {c = $NF}
    /^onecat_prefix_cache_hits_total[{ ]/           {h = $NF}
    /^onecat_prefix_cache_cached_tokens_total[{ ]/  {t = $NF}
    END {printf "%.6f %d %d %d\n", s + 0, c + 0, h + 0, t + 0}'
}

run_rounds() { # pre pass only: $1 = iteration dir — conversation replay, bodies pinned
  local idir=$1
  local msgs="$idir/pre.messages.json"
  local i bodyfile resp before after line content reasoning
  jq -n '[{role: "user", content: "请记住这句话：明月出天山，苍茫云海间。"}]' >"$msgs"
  for ((i = 1; i <= rounds; i++)); do
    jq --arg p "第 $i 轮续写：继续上一轮的回答，再补充两到三句。" \
      '. + [{role: "user", content: $p}]' "$msgs" >"$msgs.tmp" && mv "$msgs.tmp" "$msgs"
    bodyfile="$idir/pre.round$i.request.json"
    jq -n --arg sm "$served_model" --slurpfile msgs "$msgs" --argjson t "$max_tokens" \
      '{model: $sm, messages: $msgs[0], temperature: 0, max_tokens: $t, stream: false}' >"$bodyfile"
    if ! before=$(scrape_metrics); then
      diag "$idir/serve-cold.log"
      die "pre round $i: /metrics scrape failed before request"
    fi
    resp="$idir/pre.round$i.response.json"
    if ! curl --noproxy '*' --max-time 900 -fsS -H 'content-type: application/json' \
      --data-binary "@$bodyfile" "$url/v1/chat/completions" -o "$resp"; then
      diag "$idir/serve-cold.log"
      die "pre round $i: HTTP request failed"
    fi
    content=$(jq -r '.choices[0].message.content // ""' "$resp")
    reasoning=$(jq -r '.choices[0].message.reasoning_content // ""' "$resp")
    printf '%s' "$content" >"$idir/pre.round$i.content.txt"
    printf '%s' "$reasoning" >"$idir/pre.round$i.reasoning.txt"
    jq --arg c "$content" --arg r "$reasoning" \
      '. + [{role: "assistant", content: $c, reasoning_content: $r}]' \
      "$msgs" >"$msgs.tmp" && mv "$msgs.tmp" "$msgs"
    if ! after=$(scrape_metrics); then
      diag "$idir/serve-cold.log"
      die "pre round $i: /metrics scrape failed after request"
    fi
    line=$(awk -v b="$before" -v a="$after" -v tag=pre -v i="$i" 'BEGIN {
      split(b, x, " "); split(a, y, " "); dn = y[2] - x[2]
      ttft = (dn > 0) ? sprintf("%.4f", (y[1] - x[1]) / dn) : "n/a"
      printf "%s round=%d ttft_s=%s prefix_hits+%d cached_tokens+%d\n", tag, i, ttft, y[3] - x[3], y[4] - x[4]
    }')
    echo "$line" | tee -a "$summary"
  done
}

run_replay_rounds() { # $1 = warm|post, $2 = iteration dir — replays the PINNED pre-pass bodies
  # as independent completions. Own outputs are never fed forward: each round's baseline is
  # only its own pinned body (Ruling P4-BUG2 cascade-trap rule).
  local tag=$1 idir=$2
  local i bodyfile resp before after line content reasoning
  local log="serve-$([ "$tag" = warm ] && echo cold || echo warm).log"
  for ((i = 1; i <= rounds; i++)); do
    bodyfile="$idir/pre.round$i.request.json"
    [[ -s "$bodyfile" ]] || die "$tag round $i: pinned request body $bodyfile missing"
    if ! before=$(scrape_metrics); then
      diag "$idir/$log"
      die "$tag round $i: /metrics scrape failed before request"
    fi
    resp="$idir/$tag.round$i.response.json"
    if ! curl --noproxy '*' --max-time 900 -fsS -H 'content-type: application/json' \
      --data-binary "@$bodyfile" "$url/v1/chat/completions" -o "$resp"; then
      diag "$idir/$log"
      die "$tag round $i: HTTP request failed"
    fi
    content=$(jq -r '.choices[0].message.content // ""' "$resp")
    reasoning=$(jq -r '.choices[0].message.reasoning_content // ""' "$resp")
    printf '%s' "$content" >"$idir/$tag.round$i.content.txt"
    printf '%s' "$reasoning" >"$idir/$tag.round$i.reasoning.txt"
    if ! after=$(scrape_metrics); then
      diag "$idir/$log"
      die "$tag round $i: /metrics scrape failed after request"
    fi
    line=$(awk -v b="$before" -v a="$after" -v tag="$tag" -v i="$i" 'BEGIN {
      split(b, x, " "); split(a, y, " "); dn = y[2] - x[2]
      ttft = (dn > 0) ? sprintf("%.4f", (y[1] - x[1]) / dn) : "n/a"
      printf "%s round=%d ttft_s=%s prefix_hits+%d cached_tokens+%d\n", tag, i, ttft, y[3] - x[3], y[4] - x[4]
    }')
    echo "$line" | tee -a "$summary"
  done
}

assert_archive() { # $1 = iteration dir, $2 = cold serve log
  local idir=$1 log=$2 entries
  diag "$log"
  grep -q 'persist: saveall wrote' "$log" || die "no 'persist: saveall wrote' summary in cold log"
  [[ -s "$persist_dir/index.bin" ]] || die "index.bin missing or zero-length in $persist_dir"
  entries=$(find "$persist_dir" -maxdepth 1 -name '*.r[0-9]*.bin' -size +0c | wc -l)
  if ((entries == 0)); then
    die "no entry files (*.r<rank>.bin) in $persist_dir"
  fi
  { grep -o 'persist: saveall wrote.*' "$log" || true; } | tail -n 1 | tee -a "$summary"
  echo "archive: entries=$entries size=$(du -sh "$persist_dir" | cut -f1)" | tee -a "$summary"
  echo "index.bin bytes=$(wc -c <"$persist_dir/index.bin")" | tee -a "$summary"
}

assert_restore() { # $1 = iteration dir, $2 = warm serve log (BEFORE any traffic)
  local idir=$1 log=$2
  diag "$log"
  grep -Eq 'persist: (restored |enabled dir=)' "$log" ||
    die "warm start logged no 'persist: restored' / 'persist: enabled dir=' line before traffic"
  { grep -o 'persist: enabled dir=.*' "$log" || true; } | tail -n 1 | tee -a "$summary"
  # Entry names are 16-hex (persist/format.rs), so the class only counts per-entry
  # 'persist: restored <hash> tokens=' lines, not the warn-only no-anchor variant.
  echo "restored_entry_lines=$(grep -c 'persist: restored [0-9a-f]' "$log" || true)" | tee -a "$summary"
}

for ((iter = 1; iter <= loops; iter++)); do
  idir="$run_dir/iter$iter"
  mkdir -p "$idir"
  echo "=== [iter $iter/$loops] cold start (archive dir wiped for a clean baseline) ==="
  rm -rf -- "$persist_dir"
  start_server "$idir/serve-cold.log" "iter$iter cold"
  run_rounds "$idir"
  run_replay_rounds warm "$idir"
  graceful_stop
  assert_archive "$idir" "$idir/serve-cold.log"

  echo "=== [iter $iter/$loops] warm restart (same flags) ==="
  start_server "$idir/serve-warm.log" "iter$iter warm"
  assert_restore "$idir" "$idir/serve-warm.log"
  run_replay_rounds post "$idir"
  graceful_stop

  echo "=== [iter $iter/$loops] per-round byte-identity vs live warm baseline (content + reasoning) ==="
  iter_pre_ident=0
  for ((i = 1; i <= rounds; i++)); do
    for part in content reasoning; do
      if ! diff "$idir/warm.round$i.$part.txt" "$idir/post.round$i.$part.txt" \
        >"$idir/diff.round$i.$part.txt" 2>&1; then
        echo "--- diff.round$i.$part.txt ---" >&2
        cat "$idir/diff.round$i.$part.txt" >&2
        die "iter$iter round $i $part diverged from the live warm baseline (restored must equal live hit)"
      fi
    done
    if diff -q "$idir/pre.round$i.content.txt" "$idir/post.round$i.content.txt" >/dev/null 2>&1 &&
      diff -q "$idir/pre.round$i.reasoning.txt" "$idir/post.round$i.reasoning.txt" >/dev/null 2>&1; then
      iter_pre_ident=$((iter_pre_ident + 1))
    fi
  done
  echo "iter $iter: all $rounds rounds byte-identical to live warm baseline" | tee -a "$summary"
  echo "iter $iter cold_vs_restored: $iter_pre_ident/$rounds identical (informational, mid-entry replay)" |
    tee -a "$summary"
done

echo "PASS: $loops iterations x $rounds rounds, archive + restore + byte-identical vs live warm baseline OK"
echo "Artifacts: $run_dir"
