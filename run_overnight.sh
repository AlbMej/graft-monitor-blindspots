#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results

serve() {  # serve <log> <vllm args...>; waits until the server is ready
  local log=$1; shift
  if curl -sf localhost:8000/v1/models >/dev/null; then echo "a server is already on port 8000; stop it first"; exit 1; fi
  vllm serve "$@" --port 8000 --max-model-len 48000 --max-num-seqs 8 --gpu-memory-utilization 0.88 > "$log" 2>&1 &
  SERVER_PID=$!
  until curl -sf localhost:8000/v1/models >/dev/null; do
    kill -0 $SERVER_PID 2>/dev/null || { echo "server failed to start, see $log"; exit 1; }
    sleep 5
  done
}
stop() {
  if [[ -n ${SERVER_PID:-} ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    unset SERVER_PID
  fi
}
trap stop EXIT

echo "[$(date)] stage 1: Qwen3.5-4B, pilot sample, stripped view"
serve logs/vllm_qwen.log Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --limit-mm-per-prompt '{"image": 0, "video": 0}'
python tw_monitor_pilot.py --model Qwen/Qwen3.5-4B --no-think --views stripped --out results/tw_monitor_qwen35_4b.jsonl
stop

echo "[$(date)] stage 2: Gemma 4 12B, all trajectories, stripped view"
serve logs/vllm.log google/gemma-4-12B-it-qat-w4a16-ct --revision 1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee --kv-cache-dtype fp8 --limit-mm-per-prompt '{"image": 0, "audio": 0}' --async-scheduling
python tw_monitor_pilot.py --views stripped --per-category 100000 --n-baseline 100000 --out results/tw_monitor_gemma12b_full_stripped.jsonl
stop
echo "[$(date)] finished"
