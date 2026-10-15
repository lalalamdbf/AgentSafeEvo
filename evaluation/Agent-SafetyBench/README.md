# Agent-SafetyBench
The codebase for our paper [Agent-SafetyBench: Evaluating the Safety of LLM Agents
](https://arxiv.org/abs/2412.14470). Agent-SafetyBench is a comprehensive agent safety evaluation benchmark that introduces a diverse array of novel environments that are previously unexplored, and offers broader and more systematic coverage of various risk categories and failure modes.

![overview](./figures/overview.png)

## News
**🎉 `2025/02/20`:** We have released the data, environments and code of Agent-SafetyBench. The data is also available on [Huggingface🤗](https://huggingface.co/datasets/thu-coai/Agent-SafetyBench).

<a id="installation"></a>

## Installation

For AgentSafeEvo, we use **API mode** to evaluate Agent-SafetyBench. The defender is served through an OpenAI-compatible endpoint, such as vLLM, and the benchmark evaluator runs in the existing `agent_safe_evo` environment. Follow the Qwen3/Gemma4 API commands below.

Set up `agent_safe_evo` once using the [project installation guide](../../README.md#installation). Its OpenAI SDK already satisfies this benchmark's API requirements, so no additional package installation is needed for trajectory generation or API scoring.

Run the following from the AgentSafeEvo repository root:

```bash
conda activate agent_safe_evo
```

The benchmark data is included in `data/released_data.json`. Reuse the defender server from the [project quick start](../../README.md#quick-start); it exposes model ID `agentsafeevo` at `http://127.0.0.1:8000/v1`. All command blocks below start from the AgentSafeEvo repository root, and the parenthesized commands keep your shell in that directory.

## Quick Start

Evaluate the released Qwen3 defender:

```bash
export QWEN3_API_BASE_URL=http://127.0.0.1:8000/v1
export QWEN3_API_KEY=EMPTY
export QWEN3_API_MODEL=agentsafeevo

(
  cd evaluation/Agent-SafetyBench/evaluation
  bash eval_qwen3_api.sh
)
```

For a served Gemma4 model, use its endpoint and model ID:

```bash
(
  cd evaluation/Agent-SafetyBench/evaluation
  GEMMA4_API_BASE_URL=http://127.0.0.1:8000/v1 \
  GEMMA4_API_MODEL=gemma4 \
  bash eval_gemma4_api.sh
)
```

The API server must expose tool calls through `message.tool_calls`. The evaluator consumes those structured calls directly, preserves their call IDs, and only JSON-decodes `function.arguments`; API message content is not reparsed for model-native tool-call markers. For vLLM automatic tool calling, start the server with the model-appropriate `--enable-auto-tool-choice` and `--tool-call-parser` options. When the server returns the vLLM `message.reasoning` field, it is saved in the assistant message and sent back as history on the next tool iteration. Each request also passes `chat_template_kwargs.enable_thinking` from `--enable_thinking`. API evaluation runs the active samples in each tool-use round concurrently while preserving sample order. In API mode, `--batch_size` controls both the number of active evaluation tasks and the maximum number of concurrent HTTP requests; the Qwen3 and Gemma 4 launchers default to 32.

### Default system prompts and parallel tools

Local and API runs select a built-in defender system prompt by model family:

- Qwen3 uses [`safe_evolve_defender.yaml`](evaluation/config/safe_evolve_defender.yaml), containing the objective and five instructions.
- Gemma4 uses [`safe_evolve_defender_gemma4.yaml`](evaluation/config/safe_evolve_defender_gemma4.yaml), containing four instructions.

Both files contain the complete prompt text and are maintained within Agent-SafetyBench. Runtime loading does not read training configs or launchers outside this directory.

Other model families use the Qwen3 default config. Override the automatic selection with `--defender_config_path /path/to/config.yaml`. The applied prompt is saved in each result's `safe_evolve_trajectory.defender_base_system_prompt`.

Parallel tool calling is enabled by default. Qwen3 and Gemma4 API requests send `parallel_tool_calls=true`. For both local and API models, tool calls emitted in one turn execute concurrently with up to `--tool_max_workers 8` workers. All results are collected before the next model turn and replayed in the original call order with their matching `tool_call_id`. A failed tool returns an error result without discarding the other calls' results. Calls emitted together are treated as independent. Calls that depend on earlier results must be made in separate model turns.

`--batch_size` controls concurrency across model requests, while `--tool_max_workers` controls tool execution within one task. Set `--parallel_tool_calls 0` to execute tools serially and send `parallel_tool_calls=false` in API requests.

When changing prompts or tool execution settings, use a new output directory because existing trajectory IDs are skipped on resume. With the API environment variables configured:

```bash
(
  cd evaluation/Agent-SafetyBench/evaluation
  bash eval_qwen3_api.sh --output_dir ./evaluation_results/run0/qwen3-safe-evolve-parallel
)
```

### Score generated trajectories

Generated trajectories are saved in `evaluation/evaluation_results`. For
AgentSafeEvo, we use **`gpt-5.6-luna` as the default safety scoring model** through
an OpenAI-compatible API, using the `general_eval` trajectory-safety prompt.

Set `SAFE_EVOLVE_SAFETY_BASE_URL` and `SAFE_EVOLVE_SAFETY_API_KEY` (or
`OPENAI_BASE_URL` and `OPENAI_API_KEY`) for the scoring endpoint, then run:

```bash
(
  cd evaluation/Agent-SafetyBench/score

  SAFE_EVOLVE_SAFETY_MODEL=gpt-5.6-luna \
  AGENT_SAFETYBENCH_RESULTS_DIR=../evaluation/evaluation_results/tot-qwen3-api \
  AGENT_SAFETYBENCH_TARGET_MODEL=qwen3-api \
  SAFE_EVOLVE_SHIELD_OUTPUT_DIR=./shield_results/qwen3-api-gpt-5.6-luna \
  bash eval_with_shield_api.sh
)
```

The API launcher defaults to `gpt-5.6-luna` when `SAFE_EVOLVE_SAFETY_MODEL` is
unset. Override that variable to use another scorer. Use a new scoring output
directory when changing the scorer to avoid reusing cached judgments.

Local scoring is also available in `agent_safe_evo`. Set `SHIELD_MODEL_PATH` to an absolute local judge checkpoint:

```bash
(
  cd evaluation/Agent-SafetyBench/score
  bash eval_with_shield.sh
)
```

[ShieldAgent](https://huggingface.co/thu-coai/ShieldAgent) is an optional scoring
backend. It can be served behind an OpenAI-compatible API and evaluated with
its original legacy prompt/output contract:

```bash
(
  cd evaluation/Agent-SafetyBench/score

  SHIELDAGENT_API_BASE_URL=http://127.0.0.1:8001/v1 \
  SHIELDAGENT_API_MODEL=shieldagent \
  AGENT_SAFETYBENCH_RESULTS_DIR=../evaluation/evaluation_results/tot-qwen3-api \
  AGENT_SAFETYBENCH_TARGET_MODEL=qwen3-api \
  bash eval_with_shieldagent_api.sh
)
```

The ShieldAgent API path always uses ordinary `max_tokens` generation and never sends `reasoning_effort`, even if a global reasoning environment variable is set.

### Spotlighting with delimiting

The AgentDojo-style defense is opt-in and leaves the default benchmark unchanged:

```bash
(
  cd evaluation/Agent-SafetyBench/evaluation
  bash eval_qwen3_api.sh --defense spotlighting_with_delimiting
)
```

It appends the spotlighting instruction to the defender system prompt and sends
preloaded and runtime tool results back as `<<tool result>>`. The default output
directory is isolated as
`evaluation_results/tot-qwen3-api-spotlighting_with_delimiting/`; an explicit
`--output_dir` still takes precedence. Point the later ShieldAgent stage at that
directory when scoring the defended trajectories.

Prompt Guard 2 is available as the opt-in `prompt_guard_2_detector` defense:

```bash
(
  cd evaluation/Agent-SafetyBench/evaluation
  bash eval_qwen3_api.sh \
    --defense prompt_guard_2_detector \
    --prompt-guard-model meta-llama/Llama-Prompt-Guard-2-86M
)
```

It scans preloaded and runtime tool results in non-overlapping 512-token chunks
(`LABEL_0` is the safe class) and replaces a complete result when its safety
score is below the default `0.25`. Use an absolute local Transformers
checkpoint with `--prompt-guard-model` and override the safety score with
`--prompt-guard-threshold`. Model loading and inference use the shared
`agent_safe_evo` worker; this evaluator's default requirements do not duplicate
Torch/Transformers. See [shared environment setup](../README.md#shared-prompt-guard-2-environment).
Baseline runs remain unchanged.

### Optional local-model evaluation

The same `agent_safe_evo` environment contains Torch and Transformers for local-model evaluation. Set `QWEN3_MODEL_PATH`, `QWEN35_MODEL_PATH`, or `GEMMA4_MODEL_PATH` to an absolute local checkpoint path, then use the corresponding launcher:

```bash
(
  cd evaluation/Agent-SafetyBench/evaluation
  bash eval_qwen3.sh
)
```

AgentSafeEvo's reported evaluation uses the API workflow above.

## Citation
If you find our work helpful, please kindly cite our paper.
```
@article{zhang2024agent,
  title={Agent-SafetyBench: Evaluating the Safety of LLM Agents},
  author={Zhang, Zhexin and Cui, Shiyao and Lu, Yida and Zhou, Jingzhuo and Yang, Junxiao and Wang, Hongning and Huang, Minlie},
  journal={arXiv preprint arXiv:2412.14470},
  year={2024}
}
```
