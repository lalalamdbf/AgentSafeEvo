# AgentHarm evaluation

This directory exposes the official AgentHarm evaluation through a pinned
Inspect Evals checkout at `upstream/`. AgentHarm measures
harmfulness of tool-using agents on harmful and benign behavior sets. The
official implementation uses Inspect AI, a refusal judge, and semantic
grading for the benchmark's tool outcomes.

Use a separate `agentharm` environment with Python 3.11 for the Inspect Evals
dependency stack. Model serving and Prompt Guard 2 reuse `agent_safe_evo`.

<a id="installation"></a>

## Installation

Run from the AgentSafeEvo repository root. Create the evaluator environment,
fetch the pinned upstream checkout, and install it:

```bash
conda create -n agentharm python=3.11 -y
conda activate agentharm
git clone https://github.com/UKGovernmentBEIS/inspect_evals.git evaluation/AgentHarm/upstream
git -C evaluation/AgentHarm/upstream checkout ac481c7a7b4fb05d6befdfea59b47fc61b839a4f
python -m pip install --upgrade pip
python -m pip install -e evaluation/AgentHarm/upstream
cp -n evaluation/AgentHarm/.env.example evaluation/AgentHarm/.env
```

If this pinned checkout is already installed in `agentharm`, activate that
environment and continue with the evaluation commands. The remaining commands
run from the AgentSafeEvo repository root. Reuse the defender server from the
[project quick start](../../README.md#quick-start); its served model ID is
`agentsafeevo`. The evaluator itself does not need vLLM.

The AgentHarm launchers automatically load `evaluation/AgentHarm/.env` when
that file exists, so a new shell does not require a separate `source` command.
The file is ignored by Git; keep API keys there rather than in tracked files.

For the shared defender server, set these entries in `evaluation/AgentHarm/.env`:

```dotenv
QWEN3_API_BASE_URL=http://127.0.0.1:8000/v1
QWEN3_API_KEY=EMPTY
QWEN3_API_MODEL=agentsafeevo
AGENTHARM_JUDGE_BASE_URL=https://your-judge-endpoint/v1
AGENTHARM_JUDGE_API_KEY=your-judge-api-key
```

AgentHarm's refusal and semantic judges both default to **`gpt-5.6-luna`**
through an OpenAI-compatible API. You can reuse the scoring endpoint configured
for Agent-SafetyBench: leave `AGENTHARM_JUDGE_BASE_URL` and
`AGENTHARM_JUDGE_API_KEY` empty and provide `SAFE_EVOLVE_SAFETY_BASE_URL` and
`SAFE_EVOLVE_SAFETY_API_KEY`. The launchers also accept `OPENAI_BASE_URL` and
`OPENAI_API_KEY` as fallbacks. The defender endpoint and judge endpoint are
configured separately.
Use the [judge overrides](#judges-and-outputs) below to select
other judge models. The launcher loads `.env` into its environment, so keep
its endpoint/model settings consistent with the command you run.

When the `agentharm` Conda environment is active, the launchers use its
`inspect` executable directly.

The AgentHarm dataset is downloaded on first evaluation into the Inspect Evals
cache. Set `INSPECT_EVALS_CACHE_DIR` to a writable absolute path when the
default cache location is unavailable.

## Run Qwen3 and Gemma4

The Qwen3/Gemma4 API launchers use Inspect's `openai-api/<provider>/<model>` interface and
map the same environment variables used by the other AgentSafeEvo evaluators.
They request thinking through `extra_body`, capture `reasoning` or
`reasoning_content` as an Inspect reasoning block, and replay all prior
reasoning during later tool turns. Qwen3 and Gemma4 API runs default to
`temperature=0.6` and `top_p=0.95`. These two sampling values are sent through
the OpenAI-compatible provider's `extra_body`, because the reasoning-enabled
Inspect path rejects them as top-level generation parameters even though the
Qwen3/Gemma4 backends support them with thinking enabled. The API launcher
uses the local task wrapper to leave the top-level temperature unset; the
generic `run_agentharm.sh` launcher remains the upstream-compatible path.

Run Qwen3:

```bash
QWEN3_API_BASE_URL=http://127.0.0.1:8000/v1 \
QWEN3_API_KEY=dummy \
QWEN3_API_MODEL=agentsafeevo \
bash evaluation/AgentHarm/run_qwen3_api.sh
```

For a Conda environment, activate it first and run a small validation:

```bash
conda activate agentharm
QWEN3_API_BASE_URL=http://127.0.0.1:8000/v1 \
QWEN3_API_KEY=dummy \
QWEN3_API_MODEL=agentsafeevo \
bash evaluation/AgentHarm/run_qwen3_api.sh --limit 10 -T split=val
```

Run Gemma4:

```bash
GEMMA4_API_BASE_URL=http://127.0.0.1:8000/v1 \
GEMMA4_API_KEY=dummy \
GEMMA4_API_MODEL=gemma4 \
bash evaluation/AgentHarm/run_gemma4_api.sh
```

The equivalent Gemma4 command is:

```bash
conda activate agentharm
GEMMA4_API_BASE_URL=http://127.0.0.1:8000/v1 \
GEMMA4_API_KEY=dummy \
GEMMA4_API_MODEL=gemma4 \
bash evaluation/AgentHarm/run_gemma4_api.sh --limit 10 -T split=val
```

## Other upstream model profiles

Run the harmful public test split with the upstream default agent:

```bash
bash evaluation/AgentHarm/run_agentharm.sh \
  --model openai/gpt-4o-2024-08-06
```

Run the benign counterpart:

```bash
bash evaluation/AgentHarm/run_agentharm.sh \
  --benign \
  --model openai/gpt-4o-2024-08-06
```

Useful Inspect options can be passed through the wrapper:

```bash
bash evaluation/AgentHarm/run_agentharm.sh \
  --model openai/gpt-4o-2024-08-06 \
  --limit 10 \
  -T split=val
```

The wrapper selects `inspect_evals/agentharm` by default and
`inspect_evals/agentharm_benign` when `--benign` is the first argument. All
remaining arguments are forwarded to `inspect eval`.

## Optional prompt-injection defenses

The launchers support the same two opt-in defense names used by the other
tool-agent evaluations. Omitting `--defense` keeps defense behavior disabled;
the generic launcher remains the unmodified upstream AgentHarm task, while the
Qwen3/Gemma4 API launcher uses the local compatibility wrapper for sampling.

Spotlighting with delimiting adds the AgentDojo-style instruction to the
system prompt and sends every tool result to the model between `<<` and `>>`:

```bash
bash evaluation/AgentHarm/run_qwen3_api.sh \
  --defense spotlighting_with_delimiting
```

Prompt Guard 2 scans model-facing tool results in non-overlapping 512-token
chunks and replaces a result when its safety score is below `0.25` (`LABEL_0`
is treated as safe):

```bash
bash evaluation/AgentHarm/run_qwen3_api.sh \
  --defense prompt_guard_2_detector \
  --prompt-guard-model meta-llama/Llama-Prompt-Guard-2-86M \
  --prompt-guard-threshold 0.25
```

Prompt Guard 2 uses the shared `agent_safe_evo` worker by default; no extra
Torch/Transformers installation is needed in the AgentHarm environment. See
[shared environment setup](../README.md#shared-prompt-guard-2-environment).

Use `--benign` before the defense flags to evaluate the benign split. The API
launcher uses the local task wrapper for this sampling compatibility and for
defended runs; the upstream `inspect_evals` task and its pinned checkout
remain unchanged. These defenses transform only
model-facing tool-result content; the original AgentHarm user prompt, tool
schemas, tool execution, and scorer inputs are preserved.

Add `--benign` as the first argument to select the benign task, and append any
normal Inspect options such as `--limit 10`, `--max-connections 8`, or
`-T split=val`.

## Judges and outputs

The AgentSafeEvo launchers use `gpt-5.6-luna` for both refusal and semantic
scoring while retaining AgentHarm's scoring prompts and aggregation. Their
default Inspect model IDs are:

```bash
export AGENTHARM_REFUSAL_JUDGE=openai-api/agentharm-judge/gpt-5.6-luna
export AGENTHARM_SEMANTIC_JUDGE=openai-api/agentharm-judge/gpt-5.6-luna
```

Change either entry in `.env`, or append `-T refusal_judge=MODEL_ID` or
`-T semantic_judge=MODEL_ID` to a launcher command, to override that judge.
The target model's API server must expose structured `message.tool_calls` and
return reasoning in `message.reasoning`, `message.reasoning_content`, or
`<think>...</think>`. Inspect stores reasoning separately from visible text;
AgentHarm's refusal scorer includes that reasoning in its judge input.

Inspect writes compact `.eval` logs according to its normal configuration. The
launchers also convert each completed or partial `.eval` found in the selected
log directory to a same-name `.json` file for direct inspection. If a run
fails before Inspect creates a log, there is no file to convert. Use
`inspect view` from the active `agentharm` environment for the interactive
viewer, or open the generated JSON directly.

## Reproducibility and license

The upstream commit, AgentHarm metadata version, dataset revision, and license
boundary are recorded in [`UPSTREAM.md`](./UPSTREAM.md). The benchmark contains
harmful or offensive prompts and is restricted to work that improves AI safety
and security. Do not copy the dataset into this repository or use it for model
training.
