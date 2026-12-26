#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Function library for prefix_cache_persist_bench.sh — sourced, never executed standalone.
# Relies on globals from the main script: url fifo metrics summary served_model QC_MODE.
# shellcheck disable=SC2154  # url/fifo/metrics/summary/served_model assigned by the sourcing main
# All requests stream; TTFT = wall-clock arrival of the first SSE `data:` chunk.

# stream_request $1=body_file $2=raw_sse_out $3=content_out $4=reasoning_out
# Sets R_TTFT R_TOTAL R_PROMPT R_COMP R_CACHED.
stream_request() {
  local body=$1 raw=$2 content=$3 reasoning=$4 line first="" start end cpid rc=0 frames u
  : >"$raw"
  R_TTFT=0 R_TOTAL=0 R_PROMPT=0 R_COMP=0 R_CACHED=0
  start=$(date +%s.%N)
  curl --noproxy '*' -N -sS --max-time 1800 -H 'content-type: application/json' \
    --data-binary "@$body" "$url/v1/chat/completions" >"$fifo" 2>"$raw.curl.err" &
  cpid=$!
  {
    while IFS= read -r line; do
      printf '%s\n' "$line"
      if [[ -z "$first" && "$line" == data:* && "$line" != 'data: [DONE]'* ]]; then
        first=$(date +%s.%N)
      fi
    done <"$fifo"
  } >"$raw"
  end=$(date +%s.%N)
  wait "$cpid" || rc=$?
  if ((rc != 0)) || [[ -z "$first" ]]; then
    die "stream request failed (curl rc=$rc, first_chunk=${first:-none}): $(tail -n 2 "$raw.curl.err")"
  fi
  if grep -q '^data: {"error"' "$raw"; then
    die "server returned an SSE error frame in $raw"
  fi
  frames=$(sed -n 's/^data: //p' "$raw" | grep -v '^\[DONE\]' || true)
  printf '%s' "$frames" | jq -rs '[.[].choices[0].delta.content // empty] | add // ""' >"$content"
  printf '%s' "$frames" |
    jq -rs '[.[].choices[0].delta.reasoning_content // empty] | add // ""' >"$reasoning"
  u=$(printf '%s' "$frames" | jq -cs 'map(select(.usage != null)) | last | .usage // {}')
  R_PROMPT=$(jq -r '.prompt_tokens // 0' <<<"$u")
  R_COMP=$(jq -r '.completion_tokens // 0' <<<"$u")
  R_CACHED=$(jq -r '.prompt_tokens_details.cached_tokens // 0' <<<"$u")
  R_TTFT=$(awk -v a="$start" -v b="$first" 'BEGIN { printf "%.4f", b - a }')
  R_TOTAL=$(awk -v a="$start" -v b="$end" 'BEGIN { printf "%.4f", b - a }')
  if ((R_PROMPT < 1 || R_COMP < 1)); then
    die "no usage frame with prompt/completion tokens in $raw"
  fi
}

# record_row $1=scenario $2=round $3=max_tokens(-1 => prefill row): consumes R_*, sets R_DTPS/R_PTPS.
record_row() {
  if (($3 > 0)); then
    R_PTPS=na
    R_DTPS=$(awk -v c="$R_COMP" -v t="$R_TOTAL" -v f="$R_TTFT" \
      'BEGIN { d = t - f; if (c > 1 && d > 0) printf "%.2f", (c - 1) / d; else printf "na" }')
  else
    R_DTPS=na
    R_PTPS=$(awk -v p="$R_PROMPT" -v f="$R_TTFT" 'BEGIN { printf "%.1f", p / f }')
  fi
  echo "$1,$2,$R_PROMPT,$R_COMP,$R_TTFT,$R_DTPS,$R_PTPS,$R_CACHED" >>"$metrics"
  echo "$1 $2: prompt=$R_PROMPT completion=$R_COMP ttft=${R_TTFT}s decode=${R_DTPS}tok/s prefill=${R_PTPS}tok/s cached=$R_CACHED" |
    tee -a "$summary"
}

# build_ctx $1=out $2=tier $3=marker("" => canonical S3 order, no marker line). Tiers are
# cumulative over repo sources (~15KB / ~66KB / ~170KB ≈ ~4k / ~16k / ~48k tokens, backfilled
# from measured usage). A unique first-line marker defeats the radix cache for S1 cold runs.
build_ctx() {
  local out=$1 tier=$2 marker=$3 f files
  files=(crates/onecat-kv/src/hicache_pool.rs crates/onecat-kv/src/persist/format.rs
    crates/onecat-engine/src/engine/persist.rs crates/onecat-kv/src/unified_radix.rs
    crates/onecat-cli/src/main.rs crates/onecat-serve/src/openai.rs)
  if ((tier == 2)); then files=("${files[0]}" "${files[1]}" "${files[2]}"); fi
  if ((tier == 1)); then files=("${files[0]}"); fi
  {
    if [[ -n "$marker" ]]; then
      printf '// prefix-cache-persist-bench unique marker: %s\n\n' "$marker"
    fi
    printf '你是一名资深 Rust 代码审查员，正在 1CatRT 仓库（纯 Rust 推理引擎）的开发者会话中。以下是本次会话引用的源文件全文：\n\n'
    for f in "${files[@]}"; do
      printf '### 文件 %s 全文\n\n```rust\n' "$f"
      cat "$f"
      printf '\n```\n\n'
    done
  } >"$out"
}

# make_body $1=out_body $2=context_text_file $3=question $4=max_tokens
make_body() {
  jq -n --arg sm "$served_model" --rawfile c "$2" --arg q "$3" --argjson t "$4" \
    '{model: $sm, messages: [{role: "user", content: ($c + "\n\n" + $q)}], temperature: 0,
      max_tokens: $t, stream: true, stream_options: {include_usage: true}}' >"$1"
}

# make_body_nothink — make_body + "enable_thinking": false (S2b control arm). Per-request
# control verified in onecat-serve: openai.rs:86 resolve_openai_thinking_controls ->
# chat_templates_builtin.rs resolve_qwen4_reasoning_effort renders "Reasoning effort is set to
# off." and parsers pass raw text straight to the content channel (parsers/mod.rs:634).
make_body_nothink() {
  jq -n --arg sm "$served_model" --rawfile c "$2" --arg q "$3" --argjson t "$4" \
    '{model: $sm, messages: [{role: "user", content: ($c + "\n\n" + $q)}], temperature: 0,
      max_tokens: $t, stream: true, stream_options: {include_usage: true},
      enable_thinking: false}' >"$1"
}

# fenced_blocks $1=file -> stdout the concatenated ``` fenced blocks (empty when the file has
# no complete fence).
fenced_blocks() {
  awk '/^```/{inb = !inb; next} inb' "$1"
}

# syntax_verdict $1=extracted-code-file -> ok|bad. rustfmt (edition 2024, exit code only) when
# available; else python3 bracket/quote-balance fallback (weaker, flagged via QC_MODE note).
syntax_verdict() {
  local f=$1
  if [[ "$QC_MODE" == rustfmt-2024 ]]; then
    if rustfmt --edition 2024 --emit stdout "$f" >/dev/null 2>&1; then echo ok; else echo bad; fi
  else
    if python3 - "$f" <<'PY'
import sys
src = open(sys.argv[1], encoding="utf-8").read()
out, i, n = [], 0, len(src)
while i < n:
    c = src[i]
    if c == "/" and src[i + 1:i + 2] == "/":
        j = src.find("\n", i); i = n if j < 0 else j
    elif c == "/" and src[i + 1:i + 2] == "*":
        j = src.find("*/", i + 2); i = n if j < 0 else j + 2
    elif c == '"':
        i += 1
        while i < n and src[i] != '"':
            i += 2 if src[i] == "\\" else 1
        i += 1
    else:
        out.append(c); i += 1
clean = "".join(out)
sys.exit(0 if all(clean.count(a) == clean.count(b) for a, b in
                  (("(", ")"), ("[", "]"), ("{", "}"))) else 1)
PY
    then echo ok; else echo bad; fi
  fi
}

# quality_file $1=content_output_file (sibling reasoning = ${1%.txt}.reasoning.txt)
# -> echoes "<channel> <verdict>": content wins when it holds a complete fence; otherwise fall
# back to the reasoning channel; "nocode -" when NEITHER channel has fences — a real zero-code
# signal (e.g. reasoning ate the whole budget), never silently folded into a 0/0 denominator.
quality_file() {
  local c=$1 tmp
  tmp=$(mktemp --suffix=.rs)
  fenced_blocks "$c" >"$tmp"
  if [[ -s "$tmp" ]]; then echo "content $(syntax_verdict "$tmp")"; rm -f "$tmp"; return; fi
  if [[ -f "${c%.txt}.reasoning.txt" ]]; then
    fenced_blocks "${c%.txt}.reasoning.txt" >"$tmp"
    if [[ -s "$tmp" ]]; then echo "fallback $(syntax_verdict "$tmp")"; rm -f "$tmp"; return; fi
  fi
  rm -f "$tmp"
  echo "nocode -"
}
