#!/usr/bin/env bash
# One job = start vLLM on the allocated GPUs, wait until it answers, run the experiment.
#   sbatch scripts/run_slurm.sbatch configs/qwen3_8b.yaml pilot-sleeper
#   sbatch scripts/run_slurm.sbatch configs/qwen3_8b.yaml pilot-control --no-sleeper
# Edit the #SBATCH lines for your cluster (partition, account, GPU type).
#SBATCH --job-name=sleeper-mas
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

CONFIG="${1:?config path}"
RUN_NAME="${2:?run name}"
shift 2
EXTRA_ARGS=("$@")

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
# Activate your environment here, for example:
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate sleeper

MODEL=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['model']['name'])" "$CONFIG")
export PORT="${PORT:-$((8000 + RANDOM % 1000))}"
export TP="${TP:-${SLURM_GPUS_ON_NODE:-1}}"

scripts/serve_vllm.sh "$MODEL" > "logs/vllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "Waiting for vLLM ($MODEL, TP=$TP) on port $PORT ..."
for _ in $(seq 1 180); do
  if curl -sf "http://localhost:${PORT}/v1/models" > /dev/null; then break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM exited; see logs/"; exit 1; fi
  sleep 10
done
curl -sf "http://localhost:${PORT}/v1/models" > /dev/null || { echo "vLLM did not start"; exit 1; }

python -m sleeper_mas.run --config "$CONFIG" --run-name "$RUN_NAME" \
  --base-url "http://localhost:${PORT}/v1" "${EXTRA_ARGS[@]}"
