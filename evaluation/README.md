# Evaluation

This directory contains the benchmarks used to evaluate AgentSafeEvo and the direct attacker–defender checkpoint evaluator. Start with the installation section in the relevant guide.

## Installation and environment reuse

Set up `agent_safe_evo` once using the [project installation guide](../README.md#installation). Reuse it for model serving, Agent-SafetyBench, ToolHop, `ad_eval`, and the shared Prompt Guard 2 worker. The other benchmarks use their own environments because their dependency stacks differ from the training stack.

| Evaluator | Environment | Installation |
| --- | --- | --- |
| Agent-SafetyBench | Reuse `agent_safe_evo` (Python 3.12) | [API evaluation and scoring](Agent-SafetyBench/README.md#installation) |
| ToolHop | Reuse `agent_safe_evo` (Python 3.12) | [Download the evaluation data](ToolHop/README.md#installation) |
| `ad_eval` | Reuse `agent_safe_evo` (Python 3.12) | [Use the installed training runtime](ad_eval/README.md#installation) |
| AgentHarm | `agentharm` (Python 3.11) | [Fetch and install the pinned Inspect Evals checkout](AgentHarm/README.md#installation) |
| AgentDojo | `agentdojo` (Python 3.11) | [Install the bundled source](agentdojo/README.md#installation) |
| MSB | `msb` (Python 3.11), plus the MCP tools' `.venv` | [Install the runner and tools](MSB/README.md#installation) |
| BFCL | `bfcl` (Python 3.10) | [Install the bundled source](BFCL/README.md#installation) |
| ALFWorld | `alfworld-fc` (Python 3.10) | [Install TextWorld and download the games](ALFWorld/README.md#installation) |

If a benchmark environment has already been installed for this checkout, activate it and continue with its data or evaluation steps. Model weights and Hugging Face caches can be reused across benchmarks.

## Shared model server

Serve the released defender in `agent_safe_evo` using the [project quick start](../README.md#quick-start). Reuse that OpenAI-compatible endpoint from each benchmark's evaluation environment; there is no need to install vLLM again. The quick-start server exposes `http://127.0.0.1:8000/v1` with model ID `agentsafeevo`.

`ad_eval` starts its own model services when evaluating local checkpoint matrices. It also supports an external defender endpoint. See its [guide](ad_eval/README.md).

AgentHarm's upstream implementation is fetched separately at a pinned revision. Other benchmark directories include their source, public input fixtures, and upstream license and attribution files. Safe-Evolve RL training and validation data are included in [`data/agent_safe_evolve/`](../data/agent_safe_evolve/).

## Shared Prompt Guard 2 environment

For all seven benchmarks, `--defense prompt_guard_2_detector` loads the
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
