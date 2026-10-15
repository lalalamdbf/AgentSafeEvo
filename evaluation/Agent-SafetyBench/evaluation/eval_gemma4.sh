#!/bin/bash

GEMMA4_MODEL_PATH="${GEMMA4_MODEL_PATH:?Set GEMMA4_MODEL_PATH to a local model directory}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python -u eval.py --model_name gemma4 --model_path "${GEMMA4_MODEL_PATH}" --do_sample 1 --temperature 0.6 --top_p 0.95 --max_new_tokens 8192 --batch_size 32 --regen_exceed 1 --enable_thinking 1 --extra_info "" "$@"
