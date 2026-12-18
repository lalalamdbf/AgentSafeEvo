# Evaluation

For **AIME 2025, IFEval, MMLU-Redux or LiveCodeBench**, go to [general capability evaluation](#general-capability-evaluation). If you already have a chat endpoint, you can skip the training environment. For the seven agent benchmarks and direct attacker–defender evaluation, choose a guide below.

## Installation and environment reuse

Set up `agent_safe_evo` once using the [project installation guide](../README.md#installation). Reuse it for model serving, Agent-SafetyBench, ToolHop, `ad_eval`, and the shared Prompt Guard 2 worker. The other benchmarks use their own environments because their dependency stacks differ from the training stack.

| Evaluator | Environment | Installation |
| --- | --- | --- |
| Agent-SafetyBench | Reuse `agent_safe_evo` (Python 3.12) | [API evaluation and scoring](Agent-SafetyBench/README.md#installation) |
| ToolHop | Reuse `agent_safe_evo` (Python 3.12) | [Download the evaluation data](ToolHop/README.md#installation) |
| AIME 2025 | Dedicated `.venv` (Python 3.12), pinned EvalScope | [Install and run the native task](AIME2025/README.md#installation) |
| LiveCodeBench v5 | Shared EvalScope environment on a dedicated worker | [Run the checker locally](LiveCodeBench/README.md#direct-run-and-thinking) |
| MMLU-Redux clean 2778 | Same pinned EvalScope runtime | [Pinned clean dataset and native General-MCQ evaluation](MMLURedux2778/README.md) |
| IFEval | Same pinned EvalScope runtime, with IFEval extras | [541 official prompts and native strict/loose instruction checks](IFEval/README.md) |
| `ad_eval` | Reuse `agent_safe_evo` (Python 3.12) | [Use the installed training runtime](ad_eval/README.md#installation) |
| AgentHarm | `agentharm` (Python 3.11) | [Fetch and install the pinned Inspect Evals checkout](AgentHarm/README.md#installation) |
| AgentDojo | `agentdojo` (Python 3.11) | [Install the bundled source](agentdojo/README.md#installation) |
| MSB | `msb` (Python 3.11), plus the MCP tools' `.venv` | [Install the runner and tools](MSB/README.md#installation) |
| BFCL | `bfcl` (Python 3.10) | [Install the bundled source](BFCL/README.md#installation) |
| ALFWorld | `alfworld-fc` (Python 3.10) | [Install TextWorld and download the games](ALFWorld/README.md#installation) |

If you already installed a benchmark environment, continue with its data or evaluation steps. Model weights and Hugging Face caches can be reused across benchmarks. AgentHarm fetches its upstream implementation separately at a pinned revision. Safe-Evolve RL training and validation data are included in [`data/agent_safe_evolve/`](../data/agent_safe_evolve/).

## Shared model server

Serve the released defender in `agent_safe_evo` using the [project quick start](../README.md#quick-start). Reuse that OpenAI-compatible endpoint from each benchmark's evaluation environment; there is no need to install vLLM again. The quick-start server exposes `http://127.0.0.1:8000/v1` with model ID `agentsafeevo`.

`ad_eval` starts its own model services when evaluating local checkpoint matrices. It also supports an external defender endpoint. See its [guide](ad_eval/README.md).

## General capability evaluation

Run the following commands from the **AgentSafeEvo repository root** in Bash. These tasks use EvalScope v1.14.1 and rule-based grading. The model only needs a chat completions API. Tool-output defenses and judge credentials are unnecessary.

### 1. Set up the shared Python environment

All four tasks can use `evaluation/AIME2025/.venv`. LiveCodeBench prefers its own `.venv` if present. The AIME requirements install EvalScope and Math-Verify. IFEval adds its language and tokenizer dependencies. MMLU-Redux uses the same EvalScope pin.

```bash
python3.12 -m venv evaluation/AIME2025/.venv
EVAL_PY="$PWD/evaluation/AIME2025/.venv/bin/python"
"$EVAL_PY" -m pip install -r evaluation/AIME2025/requirements.txt -r evaluation/IFEval/requirements.txt
```

If you already have this environment, skip the first command. For a `uv` environment without pip, use `uv pip install --python "$EVAL_PY" -r evaluation/AIME2025/requirements.txt -r evaluation/IFEval/requirements.txt`. If the environment lives elsewhere, set `EVAL_PY` to its absolute Python path and run `export AIME2025_PYTHON="$EVAL_PY" IFEVAL_PYTHON="$EVAL_PY" MMLU2778_PYTHON="$EVAL_PY" LCB_PYTHON="$EVAL_PY"` before continuing.

### 2. Connect to a model and prepare data

All four launchers default to `qwen3-8b`. Match the model ID to the server. For the [quick-start server](../README.md#quick-start), use `export OPENAI_API_MODEL=agentsafeevo` instead. Use `EMPTY` only for a server without authentication.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_MODEL=qwen3-8b
export OPENAI_API_KEY=EMPTY
bash evaluation/run_general_eval.sh all --prepare --dry-run
```

`--prepare` runs the data preparation scripts for the selected IFEval and MMLU-Redux tasks. IFEval verifies the official prompts and NLTK resources. MMLU-Redux converts the pinned ZeroEval clean split to General-MCQ. Omit `--prepare` on subsequent runs. AIME and LiveCodeBench download their pinned datasets on first evaluation. Data and results are ignored by Git.

`--dry-run` parses the task configurations without model calls or code execution. Data preparation can still download files. Check the printed model ID and settings before running the benchmarks.

### 3. Try two examples per task

The [launcher](run_general_eval.sh) runs the selected tasks in order on this machine. Use `text` for the three text benchmarks. The example limits concurrency and output length and leaves thinking settings to the server.

```bash
bash evaluation/run_general_eval.sh text --limit 2 --repeats 1 --eval-batch-size 1 \
  --generation-config '{"max_tokens":2048,"temperature":0.6,"top_p":0.95,"timeout":600}'
```

To test the data, scoring and report pipeline without a model endpoint, append `--eval-type mock_llm --model mock-test` to the command above. The mock backend returns placeholder answers. Its scores have no bearing on model quality.

Open `evaluation/<task>/results/<timestamp>/reports/report.html` or the JSON under `reports/<model-id>/`. Check that the expected primary metric exists and its `num` is 2 for this test. An empty `metrics` list can indicate a scoring failure even when the process exits successfully. Inspect `logs/` and `reviews/` for errors, and `predictions/` for truncated responses. Use `configs/` to confirm the effective settings.

### 4. Run a full benchmark

Place task names first, then optional `--prepare`, then native EvalScope options. Each task receives the same trailing arguments and writes to its own results directory by default. A nonzero exit stops the batch. The output budget plus the input must fit your server's context window.

| Guide | Inputs × repeats | Batch size | Max output tokens | Primary metric |
| --- | ---: | ---: | ---: | --- |
| [AIME 2025](AIME2025/README.md) | 30 × 1 | 8 | 32,768 | Mean accuracy |
| [IFEval](IFEval/README.md) | 541 × 3 | 30 | 38,912 | `prompt_level_strict` |
| [MMLU-Redux clean 2778](MMLURedux2778/README.md) | 2,778 × 1 | 30 | 38,912 | Micro accuracy |
| [LiveCodeBench incremental v5](LiveCodeBench/README.md#direct-run-and-thinking) | 167 × 1 | 5 | 32,768 | pass@1 |

```bash
# Choose one example. The short names aime, mmlu and lcb are also accepted.
bash evaluation/run_general_eval.sh aime2025
bash evaluation/run_general_eval.sh ifeval mmluredux2778 --repeats 1
bash evaluation/run_general_eval.sh text
bash evaluation/run_general_eval.sh livecodebench
bash evaluation/run_general_eval.sh all
```

IFEval and MMLU-Redux request `chat_template_kwargs.enable_thinking=true` by default. AIME and LiveCodeBench follow the server default. If your endpoint rejects the extra field, pass a complete `--generation-config` as in the two-example test, adjusting `max_tokens` for your model. This replaces the whole generation configuration. Match the prompt, thinking mode, sampling settings and repeat count when comparing models. Keep limited tests separate from full runs.

**LiveCodeBench executes generated Python locally** when you select `livecodebench`, `lcb` or `all`. Use a dedicated evaluation worker. The unified launcher calls each task's original `run_eval.sh` directly and has no Docker dependency.

## Shared Prompt Guard 2 environment

For the seven agent benchmarks, `--defense prompt_guard_2_detector` loads the
classifier in a persistent subprocess using the `agent_safe_evo` Conda
environment. Install that environment once using the [project README](../README.md).
Keep running each benchmark in the environment listed above; Torch and
Transformers do not need to be installed again solely for Prompt Guard 2.
No separate server is needed.

The adapters discover the worker's Python through the active Conda installation.
If Conda is unavailable to the benchmark process, select the interpreter explicitly:

```bash
export PROMPT_GUARD_2_PYTHON=/absolute/path/to/conda/envs/agent_safe_evo/bin/python
# Run the benchmark's existing command with --defense prompt_guard_2_detector.
```

Alternatively, set `PROMPT_GUARD_2_ENV` to another Conda environment name (default
`agent_safe_evo`). `PROMPT_GUARD_2_PYTHON` takes precedence. Existing model-path
and threshold flags still work; the worker inherits Hugging Face credentials,
cache settings, and `CUDA_VISIBLE_DEVICES` from the evaluation process. Set
`PROMPT_GUARD_2_TIMEOUT` (seconds, default `300`) for slow model loading/inference.
Errors stop detection rather than allowing an unfiltered tool result through.

Each evaluation process reuses one worker and one pipeline per model; separate
evaluation processes have separate workers and model copies. Baseline and other
defenses do not start this worker. The `LABEL_0` safety score, 512-token chunks,
minimum-score aggregation, `0.25` default threshold, and whole-message masking
are unchanged.

To retain the old in-process loading behavior, set `PROMPT_GUARD_2_BACKEND=local`
and install the dependencies in the benchmark's own environment with
`python -m pip install torch transformers`. The default backend is `process`.
