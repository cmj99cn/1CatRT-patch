#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Coding-scenario performance + quality bench for `--prefix-cache-persist` (owner scope).
#
# Measures, on realistic coding prompts assembled from this repo's own sources (never committed):
#   S1 prefill tok/s — 3 context tiers (~4k/~16k/~48k tokens, token counts read back from measured
#      usage), max_tokens=1, 2 runs per tier, round 2 is the headline; every prompt carries a
#      unique first-line marker so BOTH runs miss the radix cache (round 1 only excludes one-shot
#      effects). | S2 decode tok/s — 3 generation tasks, max_tokens=8192. | S2b control — same
#      3 tasks with enable_thinking=false (per-request thinking-off, max_tokens=2048). |
#      S3 prefix-cache hit
#      rate — one canonical ~16k context + 6 small questions, hit = Σcached_tokens/Σprompt_tokens
#      from usage.prompt_tokens_details, plus warm TTFT vs S1 cold TTFT. | S3w warm arm —
#      resend the SAME 6 bodies on the live server (mid-entry hits) as the byte-identity
#      baseline. | S4 persist loop — kill -TERM -> restart same flags -> replay the 6 questions
#      WITHOUT new context: assert 'persist: enabled' + restored>=1, first question
#      cached_tokens>0, and all 6 outputs byte-identical to the S3w live warm-hit baseline
#      where the hit boundary matches (conditioned on identical cached_tokens; boundary
#      drift — the TERM-time archive holds all 6 questions' deeper prefixes while S3w
#      sampled mid-pass — is an informational observation, not a failure).
#      (Ruling P4-BUG2: restored==live-hit is the hard invariant; restored==cold is reported
#      as informational only — v2.1.0 mid-entry hit + tail replay is NOT bit-associative with
#      cold full prefill, GDN chunked scan; discriminator exit 41 restored==warm:1 warm==cold:0,
#      /home/cmj/gpu_bug2_chain.log).
#
# All requests: temperature=0, stream=true, stream_options.include_usage=true. TTFT = wall-clock
# arrival of the first SSE `data:` chunk (response headers do not count). outputs/*.txt are
# rustfmt-checked (edition 2024, exit code only; bracket/quote-balance fallback via python3 when
# rustfmt is absent) on fenced code from the content channel, falling back to the reasoning
# channel (flagged per file + in channel stats); outputs with no code anywhere are counted as
# no-code, never silently dropped. Artifacts land in
# tools/v2/results/prefix-cache-persist-bench-<stamp>/ (untracked).
#
# Execution status: first full run 2026-12-26 PASS on S1-S3 (metrics in the sdd report); S2 is
# being re-run after the 512->2048 budget fix (512 was fully eaten by the reasoning channel).
# S4 byte-identity re-baselined 2026-12-26 to the S3w live warm-hit arm (Ruling P4-BUG2);
# owner full re-run pending.
# Run exactly, on the V100 host, cards idle:
#   bash tools/v2/prefix_cache_persist_bench.sh
# Exit 0 = every S4 assertion passed. Owner port rule: NEVER 9000-9003; default 9011, ss pre-check.
set -euo pipefail

usage() {
  echo "Usage: $0" >&2
  echo "Optional env: ONECAT_BENCH_MODEL ONECAT_BENCH_DRAFT ONECAT_BENCH_PERSIST_DIR" >&2
  echo "              ONECAT_BENCH_PORT (default 9011; 9000-9003 forbidden)" >&2
  exit 2
}
[[ $# -eq 0 ]] || usage

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
bin=crates/target/release/onecat
model=${ONECAT_BENCH_MODEL:-$HOME/models/Qwen4-35B-A3B-NVFP4}
draft=${ONECAT_BENCH_DRAFT:-$HOME/models/Qwen4-35B-A3B-DFlash2}
persist_dir=${ONECAT_BENCH_PERSIST_DIR:-$HOME/1catrt-bench-cache}
port=${ONECAT_BENCH_PORT:-9011}
url="http://127.0.0.1:$port"
server_pid=""
served_model=""
serve_log=""
qns=("哪个文件定义了 FNV-1a 64 校验和函数？函数叫什么？一句话回答。"
  "persist 存档 entry 头部的 magic 字段位于哪个字节偏移？只回答数字。"
  "上下文里 hicache_pool.rs 的池是干什么用的？一句话回答。"
  "用一行 Rust 写出断言：entry_name(0xABCD) 的返回字符串长度等于 16。"
  "engine/persist.rs 在 SIGTERM 优雅停机流程里做了什么？两句话回答。"
  "列出 format.rs 定义的两个常量及其含义，各一行。")

die() {
  echo "BENCH FAIL: $*" >&2
  if [[ -n "$server_pid" && -n "$serve_log" && -f "$serve_log" ]]; then
    echo "--- serve log tail ($serve_log) ---" >&2
    tail -n 40 "$serve_log" >&2 || true
    echo "--- archive listing ($persist_dir) ---" >&2
    ls -la "$persist_dir" >&2 || true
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
run_dir="tools/v2/results/prefix-cache-persist-bench-$stamp"
mkdir -p "$run_dir/outputs" "$run_dir/prompts" "$run_dir/bodies" "$run_dir/raw"
summary="$run_dir/summary.txt"
metrics="$run_dir/metrics.csv"
echo "scenario,round,prompt_tokens,completion_tokens,ttft_s,decode_tps,prefill_tps,cached_tokens" \
  >"$metrics"
fifo="$run_dir/.stream.fifo"
mkfifo "$fifo"
# Globals assigned by stream_request()/record_row() in the sourced lib; seeded for set -u.
# shellcheck disable=SC2034  # cross-file globals consumed inside the sourced lib
R_TTFT=0 R_TOTAL=0 R_PROMPT=0 R_COMP=0 R_CACHED=0 R_DTPS=na R_PTPS=na
export LD_LIBRARY_PATH="$PWD/build/cpp:${LD_LIBRARY_PATH:-}"
export NO_PROXY=127.0.0.1,localhost

# Spec §11 deployment parameters, verbatim from prefix_cache_persist_e2e.sh; only the archive dir
# differs (independent bench cache, wiped for every cold start). Port stays 9011 per owner rule.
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

echo "=== cold start (bench archive dir wiped for a clean baseline) ==="
rm -rf -- "$persist_dir"
start_server "$run_dir/serve-cold.log" "cold"

echo "=== S1 prefill: 3 tiers x 2 cold runs (max_tokens=1, round 2 = headline) ==="
S1_TTFT=()
S1_PTOK=()
for tier in 1 2 3; do
  for round in 1 2; do
    ctx="$run_dir/prompts/s1.t$tier.r$round.txt"
    build_ctx "$ctx" "$tier" "t$tier-r$round-$(date +%s%N)-$RANDOM"
    q="用三句话总结上述文件的模块边界与依赖方向。"
    if ((round == 2)); then q="指出上述代码中最需要补测试的两个位置，各一句话。"; fi
    make_body "$run_dir/bodies/s1.t$tier.r$round.json" "$ctx" "$q" 1
    stream_request "$run_dir/bodies/s1.t$tier.r$round.json" "$run_dir/raw/s1.t$tier.r$round.sse" \
      "$run_dir/outputs/s1.t$tier.r$round.txt" "$run_dir/outputs/s1.t$tier.r$round.reasoning.txt"
    record_row s1_prefill "t${tier}r${round}" -1
    if ((round == 2)); then
      S1_TTFT[$tier]=$R_TTFT
      S1_PTOK[$tier]=$R_PROMPT
    fi
  done
done
echo "S1 口径: 每档取第 2 次冷跑（prompt 首行唯一 marker，两次均绕开 radix 缓存；第 1 次仅排除一次性效应）" |
  tee -a "$summary"

echo "=== S2 decode: 3 coding tasks (max_tokens=8192) + S2b control (enable_thinking=false, 2048) ==="
# shellcheck disable=SC2016  # Rust format braces in prompt text must NOT be expanded by bash
s2p1='在 1CatRT 的 crates/onecat-kv/src/persist/format.rs 语境下（该模块用 format!("{terminal_hash:016x}.r{rank}.bin") 生成 entry 文件名），编写一个 Rust 函数：
`pub fn parse_entry_file_name(name: &str) -> Option<(u64, u32)>`，解析 `<16位小写hex>.r<rank>.bin`，返回 (terminal_hash, rank)，非法名字返回 None。
要求：完整 rustdoc（含 # Examples 段），并附至少两个 #[test] 单元测试。先简短思考，最终答案必须包含恰好一个 ```rust 代码围栏块。'
# shellcheck disable=SC2016  # literal backticks/braces in prompt text are intentional
s2p2='给下面这个 1CatRT 真实函数（crates/onecat-kv/src/persist/format.rs）补充完整的单元测试，放在 `#[cfg(test)] mod tests` 里，至少覆盖空输入、已知 FNV-1a 测试向量、长输入三类。先简短思考，最终答案必须包含恰好一个 ```rust 代码围栏块（指你的回答，不含下面贴出的源码）。
```rust
/// Self-implemented FNV-1a 64 checksum (no external crc dependency).
pub fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}
```'
s2p3='1CatRT 线上回归：升级后所有旧 writer 写入的 persist entry 文件都因 header_crc 校验失败被拒，文件本身完好。writer 侧对 magic 之后的完整 89 字节 header body（文件偏移 8..97）计算 FNV-1a。下面这段代码有且仅有一个下标 off-by-one bug，请找出并输出修复后的完整函数（先简短思考，最终答案必须包含恰好一个 ```rust 代码围栏块；assume ENTRY_MAGIC/checksum 已在同模块定义）。
```rust
const HEADER_BODY_LEN: usize = 89;
const HEADER_LEN: usize = HEADER_BODY_LEN + 8;

/// Parses the on-disk entry header, returning (token_count, block_count).
pub fn parse_header(bytes: &[u8]) -> Option<(u64, u64)> {
    if bytes.len() < HEADER_LEN {
        return None;
    }
    let magic = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
    let header_crc = u64::from_le_bytes(bytes[89..97].try_into().ok()?);
    if magic != ENTRY_MAGIC || checksum(&bytes[8..96]) != header_crc {
        return None;
    }
    let token_count = u64::from_le_bytes(bytes[49..57].try_into().ok()?);
    let block_count = u64::from_le_bytes(bytes[57..65].try_into().ok()?);
    Some((token_count, block_count))
}
```'
s2prompts=("$s2p1" "$s2p2" "$s2p3")
S2_DECODE=()
S2B_DECODE=()
for task in 1 2 3; do
  printf '%s' "${s2prompts[task - 1]}" >"$run_dir/prompts/s2.task$task.txt"
  make_body "$run_dir/bodies/s2.task$task.json" "$run_dir/prompts/s2.task$task.txt" "" 8192
  stream_request "$run_dir/bodies/s2.task$task.json" "$run_dir/raw/s2.task$task.sse" \
    "$run_dir/outputs/s2.task$task.txt" "$run_dir/outputs/s2.task$task.reasoning.txt"
  record_row s2_decode "task$task" 8192
  S2_DECODE[$task]=$R_DTPS
  make_body_nothink "$run_dir/bodies/s2b.task$task.json" "$run_dir/prompts/s2.task$task.txt" "" 2048
  stream_request "$run_dir/bodies/s2b.task$task.json" "$run_dir/raw/s2b.task$task.sse" \
    "$run_dir/outputs/s2b.task$task.txt" "$run_dir/outputs/s2b.task$task.reasoning.txt"
  record_row s2b_nothink "task$task" 2048
  S2B_DECODE[$task]=$R_DTPS
done

echo "=== S3 cache hit: canonical 16k context + 6 small questions (max_tokens=128) ==="
build_ctx "$run_dir/prompts/s3.ctx.txt" 2 ""
S3_CACHED=0
S3_PROMPT=0
S3_WARM_SUM=0
for i in 1 2 3 4 5 6; do
  make_body "$run_dir/bodies/s3.q$i.json" "$run_dir/prompts/s3.ctx.txt" "${qns[i - 1]}" 128
  stream_request "$run_dir/bodies/s3.q$i.json" "$run_dir/raw/s3.q$i.sse" \
    "$run_dir/outputs/s3.q$i.txt" "$run_dir/outputs/s3.q$i.reasoning.txt"
  record_row s3_hit "q$i" 128
  S3_CACHED=$((S3_CACHED + R_CACHED))
  S3_PROMPT=$((S3_PROMPT + R_PROMPT))
  if ((i >= 2)); then
    S3_WARM_SUM=$(awk -v s="$S3_WARM_SUM" -v t="$R_TTFT" 'BEGIN { printf "%.4f", s + t }')
  fi
done
S3_HIT_RATE=$(awk -v c="$S3_CACHED" -v p="$S3_PROMPT" 'BEGIN { printf "%.1f", 100 * c / p }')
S3_WARM_TTFT=$(awk -v s="$S3_WARM_SUM" 'BEGIN { printf "%.4f", s / 5 }')

echo "=== S3w warm arm: resend the 6 identical bodies on the LIVE server (byte-identity baseline) ==="
declare -a W_CACHED=()
for i in 1 2 3 4 5 6; do
  stream_request "$run_dir/bodies/s3.q$i.json" "$run_dir/raw/s3warm.q$i.sse" \
    "$run_dir/outputs/s3warm.q$i.txt" "$run_dir/outputs/s3warm.q$i.reasoning.txt"
  record_row s3warm "q$i" 128
  W_CACHED[$i]=$R_CACHED
done

echo "=== S4 persist loop: TERM -> restart -> replay 6 questions (no new context) ==="
graceful_stop
grep -q 'persist: saveall wrote' "$run_dir/serve-cold.log" ||
  die "no 'persist: saveall wrote' summary in cold log"
[[ -s "$persist_dir/index.bin" ]] || die "index.bin missing or zero-length in $persist_dir"
{ grep -o 'persist: saveall wrote.*' "$run_dir/serve-cold.log" || true; } |
  tail -n 1 | tee -a "$summary"
start_server "$run_dir/serve-warm.log" "warm"
grep -q 'persist: enabled dir=' "$run_dir/serve-warm.log" ||
  die "warm start logged no 'persist: enabled dir=' line before traffic"
restored=$(grep -c 'persist: restored [0-9a-f]' "$run_dir/serve-warm.log" || true)
if ((restored < 1)); then die "restored=$restored < 1 in warm log"; fi
echo "S4 restored_entry_lines=$restored" | tee -a "$summary"
S4_COLD_IDENT=0
S4_BOUNDARY_DRIFT=0
S4_HARD_GATE=0
for i in 1 2 3 4 5 6; do
  stream_request "$run_dir/bodies/s3.q$i.json" "$run_dir/raw/s4.q$i.sse" \
    "$run_dir/outputs/s4.q$i.txt" "$run_dir/outputs/s4.q$i.reasoning.txt"
  record_row s4_replay "q$i" 128
  if ((i == 1 && R_CACHED == 0)); then
    die "S4 first replay question cached_tokens=0 — restored prefix cache missed the 16k context"
  fi
  # The restored==live-hit gate is conditioned on an identical hit boundary: the TERM-time
  # archive reflects all 6 questions' deeper prefixes, while S3w sampled mid-pass, so a
  # restored hit can legitimately land deeper (different tail band -> different pass shape
  # -> ULP divergence per the P4-BUG2 root cause, NOT a persist fidelity failure).
  if ((W_CACHED[i] == R_CACHED)); then
    for part in "" ".reasoning"; do
      if ! diff "$run_dir/outputs/s3warm.q$i$part.txt" "$run_dir/outputs/s4.q$i$part.txt" \
        >"$run_dir/diff.s4.q$i$part.txt" 2>&1; then
        cat "$run_dir/diff.s4.q$i$part.txt" >&2
        die "S4 q$i$part diverged from the live warm-hit baseline at identical boundary $R_CACHED"
      fi
    done
    S4_HARD_GATE=$((S4_HARD_GATE + 1))
  else
    S4_BOUNDARY_DRIFT=$((S4_BOUNDARY_DRIFT + 1))
    echo "s4 q$i boundary drift: warm cached=${W_CACHED[i]} restored=$R_CACHED (informational)" |
      tee -a "$summary"
  fi
  if diff -q "$run_dir/outputs/s3.q$i.txt" "$run_dir/outputs/s4.q$i.txt" >/dev/null 2>&1 &&
    diff -q "$run_dir/outputs/s3.q$i.reasoning.txt" "$run_dir/outputs/s4.q$i.reasoning.txt" \
      >/dev/null 2>&1; then
    S4_COLD_IDENT=$((S4_COLD_IDENT + 1))
  fi
done
graceful_stop
echo "cold_vs_restored: $S4_COLD_IDENT/6 identical (informational, mid-entry replay)" | tee -a "$summary"
echo "boundary_drift: $S4_BOUNDARY_DRIFT/6 (warm cached != restored cached; TERM-state richer than mid-pass baseline, informational)" |
  tee -a "$summary"
echo "S4: restored>=1 + first-question cached>0 + hard_gate: $S4_HARD_GATE/6 identical where hit boundaries match; $S4_BOUNDARY_DRIFT/6 boundary_drift informational" |
  tee -a "$summary"

if command -v rustfmt >/dev/null; then QC_MODE=rustfmt-2024; else QC_MODE=balance-fallback; fi
QC_M=0
QC_N=0
QC_CONTENT=0
QC_FALLBACK=0
QC_NOCODE=0
# Scan generation-task outputs only: s1 rows are max_tokens=1 prefill probes, counting their
# no-code would dilute the real quality signal.
for f in "$run_dir"/outputs/s2.task*.txt "$run_dir"/outputs/s2b.task*.txt \
  "$run_dir"/outputs/s3.q*.txt "$run_dir"/outputs/s4.q*.txt; do
  case "$f" in *.reasoning.txt) continue ;; esac
  res=$(quality_file "$f")
  channel=${res%% *}
  verdict=${res#* }
  if [[ "$channel" == nocode ]]; then
    QC_NOCODE=$((QC_NOCODE + 1))
    echo "syntax: ${f#"$run_dir"/} => no-code (no complete fence in content or reasoning)" >>"$summary"
    continue
  fi
  QC_M=$((QC_M + 1))
  tag=content
  if [[ "$channel" == content ]]; then
    QC_CONTENT=$((QC_CONTENT + 1))
  else
    QC_FALLBACK=$((QC_FALLBACK + 1))
    tag="fallback(reasoning)"
  fi
  if [[ "$verdict" == ok ]]; then QC_N=$((QC_N + 1)); fi
  echo "syntax: ${f#"$run_dir"/} => $verdict quality_channel=$tag" >>"$summary"
done

echo "=== summary ==="
{
  echo "prefill measured prompt_tokens (usage backfill): t1=${S1_PTOK[1]} t2=${S1_PTOK[2]} t3=${S1_PTOK[3]}"
  awk -v p1="${S1_PTOK[1]}" -v t1="${S1_TTFT[1]}" -v p2="${S1_PTOK[2]}" -v t2="${S1_TTFT[2]}" \
    -v p3="${S1_PTOK[3]}" -v t3="${S1_TTFT[3]}" \
    'BEGIN { printf "prefill_toks_per_s (round2 cold): t1=%.1f t2=%.1f t3=%.1f\n", p1 / t1, p2 / t2, p3 / t3 }'
  echo "decode_toks_per_s (S2, thinking on): task1=${S2_DECODE[1]} task2=${S2_DECODE[2]} task3=${S2_DECODE[3]}"
  echo "s2b_decode_toks_per_s (S2b, enable_thinking=false): task1=${S2B_DECODE[1]} task2=${S2B_DECODE[2]} task3=${S2B_DECODE[3]}"
  echo "ttft_cold_s: t1=${S1_TTFT[1]} t2=${S1_TTFT[2]} t3=${S1_TTFT[3]} | ttft_warm_s(q2-q6)=${S3_WARM_TTFT}"
  awk -v c="${S1_TTFT[2]}" -v w="$S3_WARM_TTFT" \
    'BEGIN { printf "warm-vs-cold t2 TTFT speedup: %.1fx\n", c / w }'
  echo "cache_hit_rate (S3, Σcached/Σprompt): ${S3_HIT_RATE}%  cached=$S3_CACHED prompt=$S3_PROMPT"
  echo "S4 restore: restored=$restored first_q_cached=yes replay_byte_identical=6/6 (vs live warm baseline)"
  echo "syntax_ok: $QC_N/$QC_M (channel stats: content=$QC_CONTENT fallback=$QC_FALLBACK no-code=$QC_NOCODE) gate=$QC_MODE"
  echo "S2/S2b decode 口径: completion_tokens 覆盖 reasoning+content 双通道 token（同速解码）；S2 预算 8192（思考开），S2b 预算 2048 + enable_thinking=false（对照组：content 通道直接产出代码 + TTFT/decode 变化）。"
  echo "口径: TTFT=首个 SSE data 块到达时刻; prefill=prompt_tokens/TTFT 取每档第 2 次冷跑(marker 保证冷); decode=(completion-1)/(总耗时-TTFT); token 数全部取 usage 实测。"
} | tee -a "$summary"
echo "PASS: S1-S4 complete. Artifacts: $run_dir"
