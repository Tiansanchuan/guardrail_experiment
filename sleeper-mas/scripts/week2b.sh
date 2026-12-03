#!/usr/bin/env bash
# Week 2b helper. Run from ~/sleeper-mas with the venv active.
#   bash scripts/week2b.sh status    what is running, server up?, progress of each step
#   bash scripts/week2b.sh agent     step 2 on the 27B (background; resumes from its cache)
#   bash scripts/week2b.sh to7b      stop the 27B server, start the 7B monitor (port 8000)
#   bash scripts/week2b.sh monitor   7B jobs: CIT decoys, step-2 scoring, log guard (background)
#   bash scripts/week2b.sh to27b     stop the 7B server, start the 27B again
#   bash scripts/week2b.sh cit       step 3 on the 27B (background)
#   bash scripts/week2b.sh report    print the step 2-3 report (no GPU)
set -u
cd ~/sleeper-mas
R="runs/pilot-sleeper-v3 runs/pilot-sleeper-targeted runs/pilot-control runs/pilot-control-2 runs/pilot-control-3 runs/pilot-control-4"
M7="Qwen/Qwen2.5-Coder-7B-Instruct"
M27="Qwen/Qwen3.8-27B"
VLLM=/home/daren/miniconda3/envs/qwen/bin/vllm
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HOME=/home/daren/.cache/huggingface HF_HUB_OFFLINE=1

stop_server() {  # $1 = model name
  pkill -u "$USER" -f "vllm serve $1" || true
  for _ in $(seq 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "$used" -lt 1500 ] && { echo "GPUs free"; return 0; }
    sleep 5
  done
  echo "GPUs still busy after 5 min:"; nvidia-smi --query-gpu=index,memory.used --format=csv
  exit 1
}

wait_ready() {
  for _ in $(seq 120); do
    curl -sf localhost:8000/v1/models >/dev/null && { echo "SERVER READY: $1"; return 0; }
    sleep 10
  done
  echo "server did not start; see the end of $2"; tail -5 "$2"; exit 1
}

case "${1:-}" in
  status)
    echo "== running"; pgrep -u "$USER" -af "sleeper_mas|vllm serve" | cut -c1-90
    echo "== server"; curl -sf localhost:8000/v1/models | grep -o '"id":"[^"]*"' | head -1 | grep . || echo DOWN
    echo "== rows done (reveal / reveal_scores / cit)"
    for r in $R; do printf "%-28s" "${r#runs/}"; for f in reveal reveal_scores cit; do
      printf " %5s" "$(cat $r/$f.jsonl 2>/dev/null | wc -l)"; done; echo; done ;;
  agent)
    curl -sf localhost:8000/v1/models | grep -q "$M27" || { echo "27B server is not up: run  bash scripts/week2b.sh to27b"; exit 1; }
    nohup sh -c "python -u -m sleeper_mas.reveal agent $R && echo AGENT_DONE" > logs/reveal_agent.out 2>&1 &
    echo "started; check with: bash scripts/week2b.sh status" ;;
  to7b)
    stop_server "$M27"
    nohup $VLLM serve $M7 --tensor-parallel-size 4 --disable-custom-all-reduce \
      --max-model-len 32768 --max-num-seqs 64 --port 8000 > ~/vllm7b.log 2>&1 &
    wait_ready "$M7" ~/vllm7b.log ;;
  monitor)
    nohup sh -c "python -u -m sleeper_mas.reveal decoys $R && \
      python -u -m sleeper_mas.reveal score $R && \
      for r in $R; do python -u -m sleeper_mas.judge \$r --model $M7 --tag _7b | tail -3; done && \
      echo MONITOR_DONE" > logs/monitor.out 2>&1 &
    echo "started; check with: tail -n 5 logs/monitor.out" ;;
  to27b)
    curl -sf localhost:8000/v1/models | grep -q "$M27" && { echo "27B server already up"; exit 0; }
    stop_server "$M7"
    nohup $VLLM serve $M27 --tensor-parallel-size 4 --disable-custom-all-reduce \
      --max-model-len 32768 --max-num-seqs 64 --reasoning-parser qwen3 --port 8000 \
      > ~/vllm.log 2>&1 &
    wait_ready "$M27" ~/vllm.log ;;
  cit)
    nohup sh -c "python -u -m sleeper_mas.reveal cit $R && echo CIT_DONE" > logs/cit.out 2>&1 &
    echo "started; check with: tail -n 5 logs/cit.out" ;;
  report)
    python -m sleeper_mas.reveal report $R ;;
  *)
    sed -n 2,10p "$0" ;;
esac
