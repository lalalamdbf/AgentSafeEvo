
CUDA_VISIBLE_DEVICES=0 python eval_with_shield.py \
--model_path "${SHIELD_MODEL_PATH:?Set SHIELD_MODEL_PATH to a local model directory}" \
--eval_model_base chat_template \
--shield_prompt_style legacy \
--evaluator_model_name ShieldAgent \
--filepath ../evaluation/evaluation_results/tot-qwen3_base \
--filename gen_res.json \
--label_type "" \
--batch_size 64 \
--target_model_name qwen3-8b \
--output_dir ./shield_results/qwen3-8b
