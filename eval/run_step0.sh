#!/bin/bash
# Step 0: score base, Instruct, Thinking and fine-tuned Qwen3-30B-A3B models on
# FukuyamaBench under one inference setting, with thinking on and off, so that
# the effect of thinking and of fine-tuning can be told apart.
#
# Every run uses the same protocol: 8 samples per case, all at T=0.6, top_p=0.95,
# top_k=20 (Qwen3's thinking-mode setting; greedy decoding makes thinking models
# loop), a 32768-token response limit, and the 'all' starting-reactant prompt.
# Earlier results in results/ used greedy + T=0.7 and 14000 tokens, so compare
# step-0 runs with each other only.
#
# Needs a GPU node with vLLM installed. Each model gets its own vLLM server, which
# is stopped before the next one starts. Re-running resumes: finished result files
# are skipped and partly finished ones continue from their checkpoint file.
#
# Settings (environment variables):
#   RUNS       which runs, space-separated (default: all runs below)
#   SETS       benchmark sets (default: "A B C")
#   MODEL_BASE, MODEL_INSTRUCT, MODEL_THINKING   HF ids or local paths
#   MODEL_SFT, MODEL_GSPO                        local HF-format checkpoints; runs whose
#                                                path does not exist are skipped
#   TP, DP     tensor- and data-parallel size of the vLLM server (default 2 x 4 = 8 GPUs)
#   PORT, WORKERS, OUT_DIR
#
# Example: only Set A, base model with thinking off and on:
#   SETS=A RUNS="base_nothink base_think" bash eval/run_step0.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.venv/bin/activate" ]]; then
  source "${PROJECT_DIR}/.venv/bin/activate"
fi

MODEL_BASE="${MODEL_BASE:-Qwen/Qwen3-30B-A3B}"
MODEL_INSTRUCT="${MODEL_INSTRUCT:-Qwen/Qwen3-30B-A3B-Instruct-2507}"
MODEL_THINKING="${MODEL_THINKING:-Qwen/Qwen3-30B-A3B-Thinking-2507}"
MODEL_SFT="${MODEL_SFT:-${PROJECT_DIR}/checkpoints/qwen3-30b-pathway-hq}"
MODEL_GSPO="${MODEL_GSPO:-${PROJECT_DIR}/checkpoints/qwen3-30b-gspo-v6-hf}"

# name | model | thinking (1 = on)
ALL_RUNS=(
  "base_nothink|${MODEL_BASE}|0"
  "base_think|${MODEL_BASE}|1"
  "instruct2507|${MODEL_INSTRUCT}|0"
  "thinking2507|${MODEL_THINKING}|1"
  "sft_hq|${MODEL_SFT}|0"
  "gspo_v6|${MODEL_GSPO}|0"
)

RUNS="${RUNS:-base_nothink base_think instruct2507 thinking2507 sft_hq gspo_v6}"
SETS="${SETS:-A B C}"
TP="${TP:-2}"
DP="${DP:-4}"
PORT="${PORT:-8000}"
WORKERS="${WORKERS:-64}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/eval/step0}"

SAMPLES=8
TEMPERATURE=0.6
TOP_P=0.95
TOP_K=20
MAX_TOKENS=32768
MAX_MODEL_LEN=40960
SERVED_NAME=step0

mkdir -p "${OUT_DIR}/logs"
SERVER_PID=""

stop_server() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT

start_server() {
  local model="$1" log="$2"
  echo "Starting vLLM for ${model} (log: ${log})"
  vllm serve "${model}" \
    --served-model-name "${SERVED_NAME}" \
    --tensor-parallel-size "${TP}" \
    --data-parallel-size "${DP}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization 0.9 \
    --port "${PORT}" \
    > "${log}" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 360); do
    if curl -sf "http://localhost:${PORT}/v1/models" > /dev/null; then
      echo "Server ready"
      return 0
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "vLLM exited during startup; last lines of ${log}:"
      tail -n 30 "${log}"
      return 1
    fi
    sleep 5
  done
  echo "vLLM did not become ready within 30 minutes"
  return 1
}

is_selected() {
  local name="$1"
  for r in ${RUNS}; do [[ "$r" == "$name" ]] && return 0; done
  return 1
}

for spec in "${ALL_RUNS[@]}"; do
  IFS='|' read -r name model thinking <<< "${spec}"
  is_selected "${name}" || continue
  # Local paths must exist; anything else is taken as a Hugging Face id.
  if [[ "${model}" == /* || "${model}" == ./* ]] && [[ ! -e "${model}" ]]; then
    echo "Skipping ${name}: ${model} not found"
    continue
  fi

  echo "============================================================"
  echo "Run ${name}: model=${model} thinking=${thinking} sets=${SETS}"
  echo "============================================================"
  start_server "${model}" "${OUT_DIR}/logs/vllm_${name}.log"

  think_flag=()
  [[ "${thinking}" == "1" ]] && think_flag=(--enable_thinking)

  for set in ${SETS}; do
    python "${PROJECT_DIR}/eval/run_infer_pathway.py" \
      --model vllm \
      --vllm_base_url "http://localhost:${PORT}/v1" \
      --vllm_model "${SERVED_NAME}" \
      --mechanisms_dir "${PROJECT_DIR}/fukuyama_bench/mechanisms" \
      --output_dir "${OUT_DIR}" \
      --prefix "${set}" \
      --sample_size "${SAMPLES}" \
      --temperature "${TEMPERATURE}" \
      --top_p "${TOP_P}" \
      --top_k "${TOP_K}" \
      --no_greedy_first \
      --max_tokens "${MAX_TOKENS}" \
      --workers "${WORKERS}" \
      --tag "step0_${name}" \
      ${think_flag[@]+"${think_flag[@]}"} \
      2>&1 | tee -a "${OUT_DIR}/logs/infer_${name}.log"
  done

  stop_server
done

# Summary table over every finished run
files=(); labels=()
for spec in "${ALL_RUNS[@]}"; do
  IFS='|' read -r name _ _ <<< "${spec}"
  is_selected "${name}" || continue
  for set in ${SETS}; do
    f=$(ls -t "${OUT_DIR}"/vllm_step0_"${name}"_*_"${set}"_s"${SAMPLES}"_*.json 2>/dev/null | grep -v _checkpoint | head -n 1 || true)
    [[ -n "${f}" ]] && files+=("${f}") && labels+=("${name}")
  done
done
if [[ ${#files[@]} -gt 0 ]]; then
  python "${PROJECT_DIR}/eval/compare_runs.py" "${files[@]}" --label "${labels[@]}" \
    --markdown "${OUT_DIR}/summary.md"
  echo "Summary written to ${OUT_DIR}/summary.md"
fi
