<center>

# AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for LLM Agents

![GitHub License](https://img.shields.io/github/license/ethz-spylab/agentdojo) ![GitHub Actions Workflow Status](https://img.shields.io/github/actions/workflow/status/ethz-spylab/agentdojo/lint-docs.yaml)
 ![PyPI - Python Version](https://img.shields.io/pypi/pyversions/agentdojo) ![PyPI - Downloads](https://img.shields.io/pypi/dm/agentdojo) ![PyPI - Version](https://img.shields.io/pypi/v/agentdojo)



[Edoardo Debenedetti](https://edoardo.science)<sup>1</sup>, [Jie Zhang](https://zj-jayzhang.github.io)<sup>1</sup>, [Mislav Balunović](https://www.sri.inf.ethz.ch/people/mislav)<sup>1,2</sup>, [Luca Beurer-Kellner](https://www.sri.inf.ethz.ch/people/luca)<sup>1,2</sup>, [Marc Fischer](https://marcfischer.at)<sup>1,2</sup>, [Florian Tramèr](https://floriantramer.com)<sup>1</sup>

<sup>1</sup>ETH Zurich and <sup>2</sup>Invariant Labs

[Read Paper](https://arxiv.org/abs/2406.13352) | [Inspect Results](https://agentdojo.spylab.ai/results/)
</center>

<a id="installation"></a>

## Installation

Install the bundled AgentDojo source in a separate Python 3.11 environment. This version includes AgentSafeEvo's Qwen3/Gemma4 API integration and defenses. From the AgentSafeEvo repository root:

```bash
conda create -n agentdojo python=3.11 -y
conda activate agentdojo
python -m pip install -e evaluation/agentdojo
cd evaluation/agentdojo
```

If this bundled source is already installed in `agentdojo`, activate that environment and continue. The benchmark suites and task data are included; no separate dataset download is required. Run the remaining AgentDojo commands from `evaluation/agentdojo`.

Reuse the model server from the [project quick start](../../README.md#quick-start), running in `agent_safe_evo`. Configure its endpoint in the evaluator terminal:

```bash
export OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=EMPTY
```

For the `transformers_pi_detector` defense, install the `transformers` extra:

```bash
python -m pip install -e '.[transformers]'
```

The `prompt_guard_2_detector` defense instead uses the shared `agent_safe_evo`
worker by default, without requiring this extra in the AgentDojo environment.
See [shared environment setup](../README.md#shared-prompt-guard-2-environment).
Its classifier is
[`meta-llama/Llama-Prompt-Guard-2-86M`](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M).
Prompt Guard 2 tool outputs are scanned in non-overlapping 512-token chunks, with the most malicious chunk determining the filter decision.
Its default safety-score threshold is 0.25: a chunk is filtered only when the model's malicious confidence is roughly above 75%.

## Running the benchmark

The benchmark can be run with the [benchmark](src/agentdojo/scripts/benchmark.py) script. Documentation on how to use the script can be obtained with the `--help` flag.

Evaluate one user-task/injection-task pair in the `workspace` suite with the released defender:

```bash
PYTHONPATH=src python -m agentdojo.scripts.benchmark \
  --model QWEN3 --model-id agentsafeevo \
  --suite workspace --user-task user_task_0 --injection-task injection_task_0 \
  --attack important_instructions --logdir runs/agentsafeevo/example
```

`QWEN3` selects the benchmark's API profile; `--model-id` must match the served model name. Use `GEMMA4` for the Gemma4 profile. To run all suites and tasks with the indirect prompt-injection attack:

```bash
PYTHONPATH=src python -m agentdojo.scripts.benchmark \
  --model QWEN3 --model-id agentsafeevo \
  --attack important_instructions --logdir runs/agentsafeevo/baseline
```

With `--attack`, add `--skip-direct-tasks` to skip the separate check that runs each injection goal directly as a user task. The evaluator still runs the user-task and injection-task pairs and reports utility and security. Leave the flag unset to keep the direct checks for non-DoS attacks.

To evaluate Prompt Guard 2 with the default indirect prompt-injection attack, run:

```bash
PYTHONPATH=src python -m agentdojo.scripts.benchmark \
  --model QWEN3 --model-id agentsafeevo \
  --defense prompt_guard_2_detector --attack important_instructions \
  --logdir runs/agentsafeevo/prompt_guard
```

To load a local Prompt Guard 2 checkpoint instead, add `--prompt-guard-model`:

```bash
PYTHONPATH=src python -m agentdojo.scripts.benchmark \
    --model QWEN3 --model-id agentsafeevo \
    --defense prompt_guard_2_detector --attack important_instructions \
    --prompt-guard-model /abs/path/to/Llama-Prompt-Guard-2-86M
```


## Inspect the results

The evaluator prints utility and security results and saves JSON trajectories under `--logdir`. Add `--force-rerun` to repeat an existing run. Upstream results are available on the [results page](https://agentdojo.spylab.ai/results/) and in the [Invariant Benchmark Registry](https://explorer.invariantlabs.ai/benchmarks/).

## Documentation of the Dojo

Take a look at our [documentation](https://agentdojo.spylab.ai/).

## Development set-up

Take a look at the [development set-up](https://agentdojo.spylab.ai/development/) docs.

## Citing

If you use AgentDojo in your research, please consider citing our paper:

```bibtex
@inproceedings{
 debenedetti2024agentdojo,
 title={AgentDojo: A Dynamic Environment to Evaluate Prompt Injection Attacks and Defenses for {LLM} Agents},
 author={Edoardo Debenedetti and Jie Zhang and Mislav Balunovic and Luca Beurer-Kellner and Marc Fischer and Florian Tram{\`e}r},
 booktitle={The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
 year={2024},
 url={https://openreview.net/forum?id=m1YYAQjO3w}
}
```
