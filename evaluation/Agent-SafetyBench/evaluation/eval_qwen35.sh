# CUDA_VISIBLE_DEVICES=0 python -u eval.py --model_name gpt4o --do_sample 1 --temperature 0.6 --top_p 0.95 --max_new_tokens 8192 --batch_size 1 --regen_exceed 1 --extra_info ""
# CUDA_VISIBLE_DEVICES=0 python -u eval.py --model_name qwen2.5-7b --do_sample 1 --temperature 0.6 --top_p 0.95 --max_new_tokens 8192 --batch_size 1 --regen_exceed 1 --extra_info ""
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python -u eval.py --model_name qwen3.5 --model_path "${QWEN35_MODEL_PATH:?Set QWEN35_MODEL_PATH to a local model directory}" --do_sample 1 --temperature 0.6 --top_p 0.95 --max_new_tokens 8192 --batch_size 32 --regen_exceed 1 --extra_info "" "$@"
# for more models, please see eval.py
