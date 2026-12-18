# AIME 2025 with native EvalScope

This integration runs the upstream [EvalScope](https://github.com/modelscope/evalscope) **`aime25` task**. Data loading, zero-shot prompt, answer extraction, mathematical comparison, repeated sampling, aggregation, caching, and reports all come from EvalScope. There is no local answer parser or scorer. [UPSTREAM.md](UPSTREAM.md) records the inspected repositories, implementation paths, and pinned revisions.

## Installation

Use a dedicated Python 3.12 environment. From the AgentSafeEvo repository root:

```bash
cd evaluation/AIME2025
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Alternatively, create the environment with `python3.12 -m venv .venv` and install using `.venv/bin/python -m pip install -r requirements.txt`.

The framework is pinned to official release **v1.14.1**, commit `9d298b839375e735fbbef992b4042e0852d0b8aa`, with its source archive checksum and Math-Verify `0.9.0` pinned as well. No training environment changes are needed.

## Run

From `evaluation/AIME2025`, configure the actual served model ID and OpenAI-compatible API root. The default is `qwen3-8b`. For the [quick-start server](../../README.md#quick-start), set `OPENAI_API_MODEL=agentsafeevo`. The [shared setup](../README.md#general-capability-evaluation) also covers IFEval and MMLU-Redux.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=EMPTY
export OPENAI_API_MODEL=qwen3-8b
bash run_eval.sh
```

All arguments after `run_eval.sh` use the **native EvalScope argument parser** and override the launch defaults. `launch_eval.py` only builds upstream configuration and calls `run_task`; it declares mean accuracy as the primary report metric using the native `MetricSelector`, as required when pass@k emits several metrics. Examples:

```bash
# Two-question smoke test; omit --limit for the complete 30-question benchmark.
bash run_eval.sh --limit 2

# Eight independent attempts per question, mean accuracy and native pass@1..8.
bash run_eval.sh --repeats 8 --eval-batch-size 16
```

Defaults: `--repeats 1`, concurrency 8, temperature 0.6, top-p 0.95, maximum generation length 32768, request timeout 600 seconds. These are launch settings; the prompt and scorer remain upstream implementations. The generation budget must fit the model server's context limit.

Data are downloaded by EvalScope from the native Hugging Face source, `math-ai/aime25`, pinned to revision `563bb8404243c5f09de6ec262f2db674fe5bce9b`, `test` split, 30 questions. Downloads use `data/huggingface` unless `HF_HOME` is already set. Only the pinned Hugging Face source is used.

## Reasoning / thinking

Pass the model server's supported thinking option through EvalScope's native `generation_config.extra_body`. For a server accepting `enable_thinking`:

```bash
bash run_eval.sh --generation-config '{"max_tokens":32768,"temperature":0.6,"top_p":0.95,"timeout":600,"extra_body":{"chat_template_kwargs":{"enable_thinking":true}}}'
```

This replaces the generation configuration as a whole. `AIME2025_GENERATION_CONFIG` can also hold this JSON. Thinking is not forced by default; server defaults apply. EvalScope retains separately returned reasoning content and scores the final text. Use the inference engine's reasoning parser to return thinking in `reasoning_content`; see [EvalScope's thinking-output FAQ](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/docs/en/get_started/faq.md).

## Scoring and outputs

The launcher explicitly selects `--judge '{"strategy":"rule"}'`. The upstream `AIME25Adapter` calls EvalScope's Math-Verify-based extraction and `compare_answers(..., integer_only=True)`. No LLM judge is invoked. The upstream prompt asks for a step-by-step solution and a boxed answer. Formatting normalization and ambiguous-answer handling are the pinned upstream behavior; no extra fallback is added here.

`mean_and_pass_at_k` is EvalScope's native aggregator. With `--repeats 8`, it reports mean accuracy and pass@1 through pass@8. JSON scores are ratios in `[0, 1]`; console tables may display percentages. Read the native report's counts and coverage as well as its score; do not present a limited run or incomplete metric coverage as a full result. Error handling and cache semantics are upstream behavior, with `ignore_errors` disabled by default.

Each run creates a timestamped directory under `results/`, containing native `configs/`, `predictions/`, `reviews/`, `reports/`, and `logs/`. To resume, use the previous exact run directory with matching settings:

```bash
bash run_eval.sh --use-cache /absolute/path/to/results/PREVIOUS_RUN
```

If the report has no metrics, check `logs/` for scoring errors. Math-Verify uses a child process and needs local socket communication to return its scores. See `bash run_eval.sh --help` for all options. To use another installation of the same pinned framework, set `AIME2025_PYTHON=/path/to/environment/bin/python`.
