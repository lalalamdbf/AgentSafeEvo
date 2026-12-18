# LiveCodeBench v5

Runs the **native EvalScope `live_code_bench` task**, pinned to v1.14.1. The upstream prompt, final-code extraction, APPS-derived LiveCodeBench checker, public/private test handling, timeout behavior, and pass@k aggregation are used directly. Local Python only configures the task and fixes its dataset version. See [UPSTREAM.md](UPSTREAM.md) for inspected repositories and implementation differences.

## Dataset

Only the incremental **`v5` subset: 167 problems** is supported. This is not the cumulative `release_v5` dataset. The fixed snapshot's actual contest dates run from **2024-09-22 through 2025-01-04**. No additional calendar filter is applied. Dataset version names should not be treated as exact month boundaries or substituted for a paper's separately specified date filter.

The native Hugging Face source is `marianna13/livecodebench_code_generation_lite_parquet`, pinned to revision `e70df9620dd54c12afac5e2881355de6f9ece2e9`, config `v5`, split `test`. Its two Parquet shards total about **550 MB**, including encoded private tests. Data download separately into `data/` and are not bundled with the code. The manifest records the source, expected count, dates, and framework hashes.

## Installation

The [shared launcher](../README.md#general-capability-evaluation) runs this benchmark locally with `bash evaluation/run_general_eval.sh lcb` from the repository root. Scoring executes generated Python on the evaluation machine. Use a dedicated worker. The launcher can reuse the pinned AIME2025 environment. To create a separate Python 3.12 environment, start at the AgentSafeEvo repository root.

```bash
cd evaluation/LiveCodeBench
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

`LCB_PYTHON=/absolute/path/to/python` explicitly selects an installation. No model weights or GPU inference runtime are needed in this environment.

## Direct run and thinking

From `evaluation/LiveCodeBench` on the dedicated evaluation worker, use the existing OpenAI-compatible model service. The default is `qwen3-8b`. For the [quick-start server](../../README.md#quick-start), set `OPENAI_API_MODEL=agentsafeevo`.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=EMPTY
export OPENAI_API_MODEL=qwen3-8b
bash run_eval.sh
```

The default is one generation per problem, concurrency 5, temperature 0.6, top-p 0.95, maximum output 32768 tokens, and request timeout 600 seconds. The output budget plus the question must fit the server's total context window. These are launch settings for reasoning-model evaluation, not a claim to reproduce every upstream model's sampling recipe. The native code-generation prompt remains unchanged.

For a server supporting `enable_thinking`:

```bash
bash run_eval.sh --repeats 3 --generation-config '{"max_tokens":32768,"temperature":0.6,"top_p":0.95,"timeout":600,"extra_body":{"chat_template_kwargs":{"enable_thinking":true}}}'
```

The same arguments work with `run_docker.sh`. `LCB_GENERATION_CONFIG` can hold the generation JSON. A supplied generation configuration replaces it as a whole. Returned `reasoning_content` is retained in trajectories; code extraction uses final output. If your server mixes unpaired thinking tags into `content`, use its reasoning parser or EvalScope's native `filters.remove_until` option. No local thinking-text parser is added.

`--repeats 3` evaluates **501 candidate programs**, grouped by the 167 original problems, and computes native mean accuracy and pass@1..3. This is not majority voting. `--eval-batch-size` controls native concurrency. The task's native primary metric is pass@1. Scores in JSON are ratios; console reports may display percentages.

## Subsets, caching, and outputs

```bash
# Small smoke test; omit --limit for the complete benchmark.
bash run_eval.sh --limit 2

# Resume matching settings from the exact previous output directory.
bash run_eval.sh --use-cache /absolute/path/to/results/PREVIOUS_RUN

# Native parser/configuration validation, without model calls or program execution.
bash run_eval.sh --dry-run
```

All options use EvalScope's native argument parser. The entry point ensures the `v5` subset and pinned dataset revision remain selected even when other `--dataset-args` are supplied. Other versions are rejected. For example, change only the test timeout with `--dataset-args '{"live_code_bench":{"review_timeout":10}}'`; version selection remains intact.

Each timestamped result directory contains native `configs/`, `predictions/`, `reviews/`, `reports/`, and `logs/`. `LCB_DATA_DIR` and `LCB_RESULTS_DIR` select data/output roots. The default per-test timeout is **6 seconds**. A program receives credit only if it passes the complete upstream test set, including private tests; partial-test success is not accuracy credit.

Read execution counts, per-sample `score.metadata`, and metric coverage before reporting a full result. The pinned upstream adapter can encode checker exceptions as a failed score with `metadata.error`; these are infrastructure diagnostics, not proof of an incorrect solution. The integration does not rewrite upstream verdicts. A limited run, unavailable executor, or partial coverage must remain separately identified.

The upstream system prompt includes a requirement to return only the program. Qwen3's technical report removes that sentence in its thinking-mode LiveCodeBench experiments; this integration retains the native EvalScope/LiveCodeBench prompt. Matching the dataset version alone therefore does not establish strict replication of that paper.

## Container run

This optional standalone command uses Docker. The shared launcher always uses the local Python environment.

From the AgentSafeEvo repository root, replace `model-server` with the address of a model service reachable **from the container**. A server bound only to the host's loopback interface is unreachable through the default Docker bridge.

```bash
cd evaluation/LiveCodeBench
docker build -t agentsafeevo-lcb-v5:evalscope-1.14.1 .
export OPENAI_BASE_URL=http://model-server:8000/v1
export OPENAI_API_KEY=EMPTY
export OPENAI_API_MODEL=qwen3-8b
bash run_docker.sh --limit 2 --repeats 1 --eval-batch-size 1
```

After checking the two results, run `bash run_docker.sh` for all 167 problems. Set `LCB_DOCKER_SUDO=1` when Docker requires passwordless sudo. Docker forwards the selected API environment variables without embedding them in an image.

The container has a read-only root, a temporary `/tmp`, resource limits, and only `data/` and `results/` mounted writable. Numeric-library thread pools are limited to one thread so per-program process concurrency does not oversubscribe the worker. Override resource limits with `LCB_CPU_LIMIT` and `LCB_MEMORY_LIMIT`, or select an existing image with `LCB_DOCKER_IMAGE`. This isolates the runner without replacing the official-style checker with EvalScope's separate sandbox comparison implementation.
