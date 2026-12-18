# MMLU-Redux clean 2778

Evaluate the existing `WildEval/ZeroEval`, configuration `mmlu-redux`, test split.
The pinned release has 2,778 unique questions across 30 subjects. No questions are
resampled from MMLU-Redux 2.0. The original rows, choices, and corrected gold texts
are preserved; `prepare_data.py` maps them to EvalScope's documented General-MCQ
fields. Gold text is mapped with `choices.index(correct_answer)`, as in ZeroEval.

The generator, English zero-shot CoT prompt, answer extractor, and Accuracy metric
are the pinned native EvalScope implementations. The last response line should be
`ANSWER: A` (or another choice). Reasoning is supported through the server's chat
template configuration. No LLM judge is used. Overall Accuracy is averaged across
all sampled responses; subject sizes are unequal after cleaning, so an unweighted
subject average is a different metric.

This aligns the clean dataset size cited by Qwen3, but does not claim an exact
reproduction of Qwen's unpublished full evaluation setup or sample identity list.
ZeroEval's own JSON prompt and parser differ from this EvalScope protocol.

## Installation and data

For several benchmarks, use the [shared Python 3.12 setup](../README.md#general-capability-evaluation). To install only MMLU-Redux, start at the AgentSafeEvo repository root and run the following in one Bash session.

```bash
cd evaluation/MMLURedux2778
python3.12 -m venv .venv
export MMLU2778_PYTHON="$PWD/.venv/bin/python"
"$MMLU2778_PYTHON" -m pip install -r requirements.txt
"$MMLU2778_PYTHON" prepare_data.py
```

Keep `MMLU2778_PYTHON` exported for the launcher. Its fallback is `../AIME2025/.venv/bin/python`. The preparation step downloads the pinned Parquet file and writes `data/clean2778_test.jsonl` and `data/dataset_manifest.json`. The launcher verifies the normalized file against `upstream_manifest.json`.

## Run

From `evaluation/MMLURedux2778`, set the endpoint and model ID to match your server. The default is `qwen3-8b`. For the [quick-start server](../../README.md#quick-start), set `OPENAI_API_MODEL=agentsafeevo`.

```bash
export OPENAI_API_MODEL=qwen3-8b
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=EMPTY
bash run_eval.sh --limit 2 --repeats 1 --eval-batch-size 1 \
  --generation-config '{"max_tokens":2048,"temperature":0.6,"top_p":0.95,"timeout":600}'
```

For full runs, the launcher requests `chat_template_kwargs.enable_thinking=true` and allows up to 38,912 output tokens. For a smaller context or an endpoint that rejects the extra field, use the [short generation configuration](../README.md#general-capability-evaluation).

Choose one full run. The default uses one sample per question and concurrency 30.

```bash
# 2,778 responses
bash run_eval.sh

# 8,334 responses
bash run_eval.sh --repeats 3
```

Read the accuracy metric in `results/<timestamp>/reports/<model-id>/general_mcq.json`. Check coverage, question IDs, repeats and generation settings before comparing models. Data and results are ignored by Git.

Sources:
- https://huggingface.co/datasets/WildEval/ZeroEval
- https://github.com/WildEval/ZeroEval/blob/8c1485edf12c6efb5f69135a562927c5ad484059/data_prep/mmlu-redux.py
- https://github.com/WildEval/ZeroEval/blob/8c1485edf12c6efb5f69135a562927c5ad484059/src/evaluation/mcqa_eval.py
- https://github.com/QwenLM/Qwen3/discussions/1681
- https://evalscope.readthedocs.io/en/latest/advanced_guides/custom_dataset/llm.html#mcq
