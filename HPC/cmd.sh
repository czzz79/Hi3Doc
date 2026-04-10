#!/usr/bin/env bash

# 按顺序执行：
# 1) single_page_summary
# 2) LLM_guided_chunk
# 3) semantic_retrieval_stage1
# 4) semantic_retrieval_stage2

IMG_ROOT="PATH/TO/DOC_IMAGE_DIRS"
SUMMARY_ROOT="PATH/TO/PAGE_SUMMARY_DIRS"
CHUNK_ROOT="PATH/TO/CHUNK_DIRS"
QA_PATH="PATH/TO/QA_JSONL_OR_JSON"

STAGE1_OUTPUT="PATH/TO/stage1_output.jsonl"
STAGE2_OUTPUT="PATH/TO/stage2_output.jsonl"

VLLM_PATH="PATH/TO/QWEN2.5-VL"
API_KEY="YOUR_API_KEY"
BASE_URL="YOUR_BASE_URL"
MODEL_NAME="YOUR_LLM_MODEL"

START_INDEX=0
N_PROC_CHUNK=4
N_PROC_STAGE2=5

python3 HPC/single_page_summary.py \
  --img_root "${IMG_ROOT}" \
  --summary_root "${SUMMARY_ROOT}" \
  --vllm_path "${VLLM_PATH}" \
  --start_index "${START_INDEX}"

python3 HPC/LLM_guided_chunk.py \
  --summary_root "${SUMMARY_ROOT}" \
  --chunk_root "${CHUNK_ROOT}" \
  --api_key "${API_KEY}" \
  --base_url "${BASE_URL}" \
  --model "${MODEL_NAME}" \
  --n_proc "${N_PROC_CHUNK}"

python3 HPC/semantic_retrieval_stage1.py \
  --chunk_root "${CHUNK_ROOT}" \
  --qa_path "${QA_PATH}" \
  --output_path "${STAGE1_OUTPUT}" \
  --api_key "${API_KEY}" \
  --base_url "${BASE_URL}" \
  --model "${MODEL_NAME}"

python3 HPC/semantic_retrieval_stage2.py \
  --chunk_retrieval_path "${STAGE1_OUTPUT}" \
  --summary_root "${SUMMARY_ROOT}" \
  --output_path "${STAGE2_OUTPUT}" \
  --api_key "${API_KEY}" \
  --base_url "${BASE_URL}" \
  --model "${MODEL_NAME}" \
  --n_proc "${N_PROC_STAGE2}"
