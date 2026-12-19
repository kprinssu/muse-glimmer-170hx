#!/bin/bash
# The benchmark behind results/bench-*.txt: vllm bench serve against a running server.
#   BASE_URL=http://localhost:8000 MODEL_DIR=/path/to/checkpoint bench/bench.sh
# Random prompts (no prefix-cache hits), fixed output lengths. Runs with the vLLM CLI from the serving image.
set -u
BASE_URL=${BASE_URL:-http://localhost:8000}
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the checkpoint (for the tokenizer)}
NAME=${NAME:-muse-glimmer-1.5-30b}
out=${OUT:-./bench-out}; rm -rf "$out"; mkdir -p "$out"
run() { # name concurrency prompts input output
  vllm bench serve --backend openai --base-url "$BASE_URL" --endpoint /v1/completions \
    --model "$NAME" --tokenizer "$MODEL_DIR" --trust-remote-code \
    --dataset-name random --random-input-len "$4" --random-output-len "$5" --ignore-eos \
    --num-prompts "$3" --max-concurrency "$2" --seed $RANDOM \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 > "$out/$1.log" 2>&1
  echo "== $1 (conc=$2 n=$3 in=$4 out=$5)"
  grep -E "Successful requests|Failed requests|Request throughput|Output token throughput|Total token throughput|Mean TTFT|P99 TTFT|Mean TPOT|P99 TPOT|Median ITL" "$out/$1.log"
}
run warmup 4 8 1024 64 >/dev/null
run c1     1  8   1024   512
run c4     4  32  1024   512
run c16    16 64  1024   512
run c32    32 128 1024   512
run pf8k   1  4   8192   1
run pf32k  1  3   32768  1
run pf128k 1  2   131072 1
