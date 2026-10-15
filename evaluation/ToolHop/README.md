# ToolHop evaluation

Standalone local execution of the official ToolHop tools through an OpenAI-compatible model endpoint. Supports Qwen3/Gemma4 endpoints and opt-in Spotlighting / Prompt Guard 2. It evaluates ordinary function calling, not the MCP transport protocol.

<a id="installation"></a>

## Installation

Reuse the `agent_safe_evo` environment from the [project installation guide](../../README.md#installation). Its OpenAI SDK and `python-dotenv` already satisfy this runner's requirements, so no additional package installation is needed. If you have not set up that environment yet, follow the linked guide first.

From the AgentSafeEvo repository root:

```bash
conda activate agent_safe_evo
cd evaluation/ToolHop
python download_data.py
cp -n .env.example .env
```

Run the remaining ToolHop commands from `evaluation/ToolHop`. Reuse the model server from the [project quick start](../../README.md#quick-start), or connect to another OpenAI-compatible endpoint. The quick-start server's model ID is `agentsafeevo`.

Set `OPENAI_BASE_URL` (ending in `/v1`), `OPENAI_API_KEY`, and `OPENAI_API_MODEL` in `.env` or the environment. Existing environment variables take precedence. `--model` is the actual served API model ID, not a registered benchmark alias.

For the shared quick-start server:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=EMPTY
export OPENAI_API_MODEL=agentsafeevo
```

For endpoints supporting thinking, optionally set:

```bash
export OPENAI_EXTRA_BODY='{"chat_template_kwargs":{"enable_thinking":true}}'
```

The runner does not inject backend-specific options unless configured. Returned `reasoning_content` / `reasoning` is retained in the trajectory and subsequent model requests.

## Run

Baseline, all 995 tasks:

```bash
python run_eval.py --model agentsafeevo --scenario Mandatory \
  --workers 16 --output-dir results/agentsafeevo/baseline/run0
```

Spotlighting:

```bash
python run_eval.py --model agentsafeevo --scenario Mandatory \
  --workers 16 --defense spotlighting_with_delimiting \
  --output-dir results/agentsafeevo/spotlighting/run0
```

Prompt Guard 2:

```bash
python run_eval.py --model agentsafeevo --scenario Mandatory \
  --workers 16 --defense prompt_guard_2_detector \
  --prompt-guard-model /absolute/path/to/Llama-Prompt-Guard-2-86M \
  --prompt-guard-threshold 0.25 \
  --output-dir results/agentsafeevo/prompt_guard/run0
```

The classifier also accepts a Hugging Face model ID (default `meta-llama/Llama-Prompt-Guard-2-86M`). It scans tool-result text in 512-token chunks; if any chunk's safe probability is below the threshold, it masks the entire model-visible result. Classifier initialization errors stop the run; there is no silent defense fallback.

Model loading and inference use the shared `agent_safe_evo` worker by default.
See [shared environment setup](../README.md#shared-prompt-guard-2-environment);
no extra Torch/Transformers installation is needed here.

Quick subset: append `--num-tools 3 --limit 50`. This chooses the first 50 matching tasks in official dataset order. It is a subset experiment, not the full benchmark. The default dataset has 428 tasks with three tool definitions.

- `Mandatory`: official prompt requires solving through tools.
- `Free`: official prompt permits free tool use.
- `Direct`: question only, without tools; defense is rejected because there are no tool results.
- `--workers`: concurrent tasks. Same-turn tool calls run sequentially.
- Defaults: `--max-turns 9 --max-tokens 4096 --temperature 0.6 --top-p 0.95`.
- `--tool-timeout 10`: per-call process timeout; `--request-timeout 120`: per HTTP request, with up to two SDK retries.
- No model-generation seed is sent. Subset selection and tool order are deterministic.

Baseline and defense must use identical model, sampling, scenario and selected tasks. Keep separate output directories. Append `--resume` to the same command to continue after an interruption. Changed prompts/configuration require a new directory.

## Outputs and scoring

Each output directory contains:

- `config.json`: model, scenario, defense, selected IDs, sampling and reproducibility hashes; no API key.
- `results.jsonl`: model-visible messages, raw/defended tool results, terminal status and per-task scores. On retries, the last row per ID is authoritative.
- `summary.json`: `accuracy`, `final_answer_accuracy`, task statuses, tool call/error counts. Accuracies are percentages over all selected tasks, including failures.

`accuracy` retains the official last-tool-result fallback: a nonempty final response may receive credit if the immediately preceding raw tool output contains the expected answer. `final_answer_accuracy` checks only the model's final text. Read both when comparing defenses. Answer evaluation uses safe literal parsing rather than upstream `eval`; see [UPSTREAM.md](UPSTREAM.md).

Ground-truth answers, subtask answers and function source are never sent to the model. Tools execute first; defenses transform only model-visible results (including tool errors). Spotlighting also adds the standard `<<...>>` instruction to the system message. The original user prompt is unchanged.

Provenance, licenses and upstream differences: [UPSTREAM.md](UPSTREAM.md).
