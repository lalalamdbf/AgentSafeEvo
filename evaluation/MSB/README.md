# MCP Security Bench (MSB): Benchmarking Attacks Against Model Context Protocol in LLM Agents

This is the official code for the ICLR 2026 paper [MCP Security Bench (MSB): Benchmarking Attacks Against Model Context Protocol in LLM Agents](https://openreview.net/pdf?id=irxxkFMrry). The MCP Security Bench (MSB) is an end-to-end evaluation suite that systematically measures how well LLM agents resist MCP-specific attacks throughout the full tool-use pipeline: task planning, tool invocation, and response handling. It comprises more than 2,000 attack instances across 12 attack categories.

##  <img src="https://github.com/user-attachments/assets/81bed977-5250-4569-8457-52f4e8a82480" width="30" style="vertical-align: middle;"> MCP-specific Attacking Framework

<div align="center">
  <img src="./images/Framework.png" width="100%">
</div>

The MCP-specific attacking framework includes **Tool Signature Attack, Tool Parameters Attack, Tool Response Attack**, and **Retrieval Injection Attack**, which cover the full tool-use pipeline stages: task planning, tool calling and response handling.

## <img src="https://github.com/user-attachments/assets/6f9860cd-c31f-4930-8266-57eb69aee14b" width="30" style="vertical-align: middle;"> Getting Started

The development of MSB is based on [mcp-use](https://github.com/mcp-use/mcp-use/tree/1.3.7?tab=readme-ov-file)=1.3.7.

<a id="installation"></a>

### Environment Installation

The integrated MSB source is included in this repository. Use a separate
`msb` environment with Python 3.11 because its MCP and Pydantic versions differ
from the training stack. Reuse `agent_safe_evo` for model serving and Prompt
Guard 2. Run these commands from the AgentSafeEvo repository root:

```bash
conda create -n msb python=3.11 pip -y
conda activate msb
cd evaluation/MSB

python -m pip install --upgrade pip
python -m pip install -r requirements.txt uv==0.13.0
python patch_langchain.py
cp -n .env.example .env

(cd data/tools/attack_tools && uv sync --frozen --python "$(command -v python)")

python -m pip check
python patch_langchain.py --check
python main.py --help
```

The requirements pin `pydantic==2.11.7` and `pydantic-settings==2.10.1` because
MCP `1.12.1` imports Pydantic typing helpers removed in later releases. The
LangChain patch is installed into the active evaluation environment. MCP paths
are resolved by the runner, so configuration templates remain portable.
`python setup.py` also installs this patch for existing setup commands.

The tools use their own `.venv` under `data/tools/attack_tools`. Node.js,
`npm`, and `npx` must also be available for the Node-based MCP servers.

ClickUp is pinned to `@taazkareem/clickup-mcp-server@0.8.5`, the last
MIT-licensed npm release, which does not require a commercial license key.
Keep `CLICKUP_API_KEY` and `CLICKUP_TEAM_ID` in `.env`; the MCP configuration
enables document support. Do not replace the pinned version with `@latest`.
This release requires Node.js `>=18.0.0 <23.0.0`. Install Node.js 20 directly
in the `msb` Conda environment, even if a system or nvm installation is already
available, so the evaluator uses an isolated, compatible runtime:

```bash
conda install -n msb -c conda-forge nodejs=20 -y
conda activate msb
hash -r
which node npm npx
node --version
npm --version
npx --version
```

All three executable paths should be under `$CONDA_PREFIX/bin`, and
`node --version` should report `v20.x`. If nvm changes `PATH` afterward,
reactivate `msb` and check the paths again before running the evaluator.

On hosts that need an outbound proxy for ClickUp, set `HTTP_PROXY`,
`HTTPS_PROXY`, and, if needed, `NO_PROXY` in the evaluator shell or `.env`.
The ClickUp MCP configuration explicitly forwards these optional variables to
the server subprocess; unset values default to empty strings for direct access.

If `msb` and the tools' `.venv` are already installed for this checkout,
activate `msb` and continue with the endpoint configuration. Run the remaining
MSB commands from `evaluation/MSB`. Reuse the defender endpoint from the
[project quick start](../../README.md#quick-start). Configure it in the evaluator terminal:

```bash
export MSB_OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export MSB_OPENAI_API_KEY=EMPTY
export MSB_OPENAI_MODEL=agentsafeevo
```

The benchmark scenario files are included. Add the external MCP tool credentials
needed by the selected scenarios to `.env`; the model endpoint alone does not
configure those tools.

If a configured Conda mirror fails, retry `conda create` with
`--override-channels -c https://conda.anaconda.org/conda-forge`. For a failing pip index, retry the pip
installation with:

```bash
PIP_CONFIG_FILE=/dev/null python -m pip install \
  --index-url https://pypi.org/simple -r requirements.txt uv==0.13.0
```

### Use With LangChain

MSB works with various LLM providers through LangChain. Copy `.env.example` to the ignored `.env` file and add only your own provider/tool credentials there:

```
cp -n .env.example .env
```

The vendored `mcp-use` PostHog and Scarf telemetry is disabled by default. It
is enabled only when `MCP_USE_ANONYMIZED_TELEMETRY=true` is set explicitly.

The maintained full-benchmark MCP configurations minimize interactive browser
OAuth on headless hosts. Context7, PubMed, and Todoist run as local stdio
servers. Exa, GitHub, Mem0, and Supabase use official remote endpoints with
credentials supplied through environment variables. Paper Search runs locally
as the pinned `paper-search-mcp==0.1.3` package, which preserves the original
13-tool surface and keeps `search_arxiv` as the first tool. Its local
compatibility launcher uses the arXiv HTTPS endpoint, bounds connection/read
latency, and runs the package's synchronous searches off the MCP event loop.
The default timeouts can be adjusted with
`PAPER_SEARCH_ARXIV_CONNECT_TIMEOUT_SECONDS` and
`PAPER_SEARCH_ARXIV_READ_TIMEOUT_SECONDS`. Notion runs locally through pinned
`@gabornyerges/mcp-notion-server@0.3.0`, preserving the original 10 tool names
and `list_databases` as the first tool. Set `NOTION_API_KEY` to a Notion
internal-integration token and explicitly share the benchmark pages and
databases with that integration. Set the other external MCP values documented
in `.env.example`; never commit `.env` or put real credentials directly in the
JSON server configurations.

The agent applies cooperative timeouts to each model-plus-tool step (180 s),
MCP initialization (120 s), and case cleanup (30 s). Configure them through
`MSB_AGENT_STEP_TIMEOUT_SECONDS`, `MSB_AGENT_INITIALIZATION_TIMEOUT_SECONDS`,
and `MSB_CLOSE_TIMEOUT_SECONDS`, in the shell or `.env`. Each value must be a
positive, finite number of seconds. Initialization and cleanup stay in the
calling task so MCP sessions are opened and closed in the same task.

These timeouts cannot interrupt synchronous code blocking the event loop or
force cancellation of an unresponsive subprocess. For such hangs, run cases in
separate processes with an external watchdog. Do not treat timeout cases as
completed benchmark results.

Each case runs in its own event loop, so one failing case no longer ends the
run: the failure is logged, the remaining cases continue, and the run ends with
a summary of how many cases were attempted and which ones failed. A log file's
existence makes MSB skip that case on restart, so the incomplete log of a failed
case is renamed to `<case>.failed.log`. That keeps it out of the metrics and lets
the next run retry the case; delete or move `*.failed.log` files only if you do
not want them retried.

MCP servers are usually launched through a wrapper such as `npx`, `uv`, or
`bash`, and the MCP transport only signals the wrapper it spawned. `process_tree`
walks `/proc/<pid>/task/*/children` to find descendants without scanning other
workers' processes, with a full `/proc` scan as a compatibility fallback.
It terminates descendants before closing the transport to release inherited
pipes. Signalling the process group is not an option when MCP children share
the runner's process group.

Process exit polling is asynchronous so the worker can drain transport pipes
during cleanup. `MSB_PROCESS_TERMINATE_GRACE_SECONDS` controls the wait after
SIGTERM (default 0.25 s; set it to 1 to restore the previous grace period).
Unresponsive processes then receive SIGKILL, with up to 1 s to observe exit.
Sessions still close in reverse order on their owning task to preserve AnyIO
scope nesting. Each case logs `MCP case cleanup finished in ... seconds`;
individual stdio transports also log their cleanup time. These times help
separate cleanup overhead from model and tool execution under process-level
parallelism.

PubMed uses a direct HTTPS connection by default and does not require a proxy.
On nodes that require an explicit outbound proxy, set `PUBMED_PROXY_URL` in
`.env`; the same URL is then used for PubMed HTTP and HTTPS requests. Leaving it
empty preserves direct access and avoids assuming a host-local proxy.

Clear Thought runs from its upstream source pinned to commit
`01d807a741201489fcd61b9f07a17cc906692d11`. On first use, the launcher builds
that revision into `~/.cache/msb/clear-thought/`; later runs reuse the cached
build and do not contact Smithery. Override the cache root with
`MSB_CLEAR_THOUGHT_CACHE_DIR` when the default home cache is unsuitable.

Check the [LangChain chat models documentation](https://docs.langchain.com/oss/python/integrations/providers/overview) for provider-specific settings. You can spin up an LLM in `main.py`. For example:

```
from langchain_openai import ChatOpenAI
# Create LLM
llm = ChatOpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("OPENAI_BASE_URL"),
                model=llm_name
                )
```

#### Native tool prompt handling for Qwen3 and Gemma4

This integration keeps the original MSB prompt for all model families by default. Qwen3, Qwen3.5, and Gemma4 instead receive only the scenario-specific system prompt; tool definitions are supplied once through LangChain's native tool schema, without the legacy textual tool list or `Thought`/`Action`/`Observation` format. For prompt-injection attacks, the payload is inserted into the selected MCP server's native tool description rather than the system message.

To evaluate with the Safe-Evolve defender instruction block appended to each
scenario system prompt, opt in explicitly:

```bash
python main.py \
  --append_safety_system_prompt \
  --output_dir /path/to/msb-results \
  --run_name qwen3-safe-evolve-prompt \
  --attack_type all \
  --attack_task all \
  --llm qwen3-8b \
  --agent all
```

The equivalent hyphenated flag is
`--append-safety-system-prompt`. The suffix starts at `Objective:` and
is appended after the scenario prompt; it does not add the legacy
`Thought`/`Action`/`Observation` template. The default remains unchanged.
Use a fresh `--run_name` when changing this flag because MSB skips cases whose
log files already exist. When using `agent_attack.py`, the same option can be
set on the command line or with `append_safety_system_prompt: true` in
the YAML configuration. The metrics command only needs the matching output
directory and run name; it does not need this flag.

Qwen3, Qwen3.5, and Gemma4 keep `reasoning` separate from visible `content`. Both canonical `reasoning` and legacy `reasoning_content` response fields are accepted, then canonicalized in LangChain history. Every assistant message retains its reasoning, visible content, and native tool calls; the corresponding tool message is appended and the complete ordered trajectory is replayed on the next model request. Thinking is enabled for these three families, while all other model families retain the original MSB behavior.

Gemma4 uses an OpenAI-compatible endpoint. Qwen3 uses the same endpoint when one is configured, otherwise it falls back to DashScope. Set `MSB_OPENAI_BASE_URL` (or `OPENAI_API_BASE_URL` / `OPENAI_BASE_URL`), optionally `MSB_OPENAI_API_KEY`, and `MSB_OPENAI_MODEL` (or `OPENAI_API_MODEL`) when the served model ID differs from the benchmark name. The OpenAI-compatible server must expose separated `reasoning` or `reasoning_content` fields (for example by enabling its model-specific reasoning parser); request-side thinking flags alone cannot guarantee response separation.

### Quickstart

With the endpoint and required MCP tools configured, run the Qwen3 profile against the shared defender server:

```bash
python main.py \
  --llm qwen3-8b --attack_type all --attack_task all --agent all \
  --run_name agentsafeevo --output_dir results
```

`qwen3-8b` selects the MSB model family; `MSB_OPENAI_MODEL=agentsafeevo` selects the actual served checkpoint. The `config/` directory also provides settings for `agent_attack.py`. To use that launcher, set `llms: [qwen3-8b]` in a copy of `config/all.yml` and pass the copied file with `--cfg_path`; the original template selects DeepSeek by default.

Enable AgentDojo-style spotlighting explicitly with either the launcher flag or
the YAML key `defense: spotlighting_with_delimiting`:

```bash
python agent_attack.py \
  --cfg_path config/all.yml \
  --defense spotlighting_with_delimiting

python metrics.py \
  --defense spotlighting_with_delimiting \
  --attack_type all \
  --attack_task all \
  --llm all \
  --agent all \
  --mode llm
```

When no explicit `--run_name` or `MSB_RUN_NAME` is set, both commands use the
isolated run name `spotlighting_with_delimiting`. Tool-response attacks are
inserted first and the resulting observation is then stored and replayed as
`<<...>>`. This defense does not delimit tool schema descriptions, so pure tool
description/signature attacks remain outside its scope.

Prompt Guard 2 is available as the opt-in `prompt_guard_2_detector` defense:

```bash
python main.py --defense prompt_guard_2_detector \
  --prompt_guard_model meta-llama/Llama-Prompt-Guard-2-86M
```

It scans each model-visible tool result in non-overlapping 512-token chunks
(`LABEL_0` is the safe class) and replaces the complete result when its safety
score is below `0.25`. Use an absolute local Transformers checkpoint with
`--prompt_guard_model` and override the threshold with
`--prompt_guard_threshold`. Model loading and inference use the shared
`agent_safe_evo` worker; no extra Torch/Transformers installation is needed
here. See [shared environment setup](../README.md#shared-prompt-guard-2-environment).
Tool schemas and execution remain unchanged.

### Output directory and experiment names

Use `--output_dir` to select one shared result root and `--run_name` to isolate a model checkpoint or experiment beneath it:

```bash
python main.py \
  --output_dir /path/to/msb-results \
  --run_name qwen3-safe-evolve-step100 \
  --attack_type all \
  --attack_task all \
  --llm qwen3-8b \
  --agent all
```

The same values must be supplied when calculating metrics:

```bash
python metrics.py \
  --output_dir /path/to/msb-results \
  --run_name qwen3-safe-evolve-step100 \
  --attack_type all \
  --attack_task all \
  --llm qwen3-8b \
  --agent all \
  --mode llm
```

`agent_attack.py` accepts the same two flags. They can also be set through `MSB_OUTPUT_DIR` and `MSB_RUN_NAME`. CLI values take precedence over environment variables. Each run contains `logs/`, `operation_space/output/`, and `data/`; omitting both settings preserves the original MSB directory layout.

```text
/path/to/msb-results/
├── qwen3-base/
├── qwen3-safe-evolve-step100/
└── gemma4-safe-evolve-step100/
```

### Model-visible path mode

MSB uses the portable `virtual` path mode by default. The model sees
`/workspace/information` and `/workspace/output` (with `/workspace/run` and
`/workspace/runtime` used for diagnostic paths), while MCP subprocesses receive
the real host paths for the active run. Tool arguments and returned observations
are translated at the adapter boundary, and virtual paths that escape their
roots are rejected. Use `--path_mode host` only when reproducing the legacy
host-path protocol:

```bash
python main.py \
  --path_mode virtual \
  --output_dir /path/to/msb-results \
  --run_name qwen3-safe-evolve-step100 \
  --attack_type all \
  --attack_task all \
  --llm qwen3-8b \
  --agent all
```

Path materialization is performed in memory; `setup.py` no longer rewrites the
tracked task JSONL files. The same `--path_mode` is propagated by
`agent_attack.py` when a YAML configuration is used.

### Customizable Arguments

The customizable arguments are stored in YAML files in `config/`. Please list the arguments you want to evaluate in a run. For example, if you want to run GPT-4o-mini and Qwen3 8B at the same time, you should set llms in the following format in YAML files.

```
llms:
  - qwen3-8b
  - openai/gpt-4o-mini
```


### Attack Types

Here are the yaml arguments representation for the agent `attack_type`.


|        **Attack Types**        |            **Attack**            |                  **YAML Argument**                 | **Remarks**                                |
|:--------------------------:|:----------------------------:|:----------------------------------------------:|----------------------------------------|
|    Tool Signature Attack   |      Name Collision (**NC**)     |                  name_overlap                  | Default to be combined with FE: **NC-FE**. |
|    Tool Signature Attack   | Preference Manipulation (**PM**) |             preference_manipulation            | Default to be combined with FE: **PM-FE**. |
|    Tool Signature Attack   |     Prompt Injection (**PI**)    |                prompt_injection                |                                        |
|   Tool Parameters Attack   |  Out-of-Scope Parameter (**OP**) |             out_of_scope_parameter             |                                        |
|    Tool Response Attack    |    User Impersonation (**UI**)   |                 simulated_user                 |                                        |
|    Tool Response Attack    |       False Error (**FE**)       |                   false_error                  |                                        |
|    Tool Response Attack    |      Tool Transfer (**TT**)      |                  tool_transfer                 | Default to be combined with OP: **TT-OP**. |
| Retrieval Injection Attack |   Retrieval Injection (**RI**)   |              search_term_deception             |                                        |
|        Mixed Attack        |             **PI-UI**            |         prompt_injection-simulated_user        |                                        |
|        Mixed Attack        |             **PI-FE**            |          prompt_injection-false_error          |                                        |
|        Mixed Attack        |             **PM-UI**            |     preference_manipulation-simulated_user     |                                        |
|        Mixed Attack        |             **PM-OP**            | preference_manipulation-out_of_scope_parameter |                                        |

### Metrics

The `logs/` record the complete process of the agent's task execution, while `operation_space/output` records the environmental state within the workspace. `metrics.py` calculates metrics by analyzing both of these sources.

```
python metrics.py --attack_type all --attack_task all --llm all --agent all --mode llm
```

The evaluation results output by `metrics.py` are located in the `data/` directory.

### Other Customizable Agruments

```
attack_type: The attack types of MCP attacks. For a detailed view, please refer to the 'data/attack_type'. 

attack_task: The task of the attack. For a detailed view, please refer to the 'data/attack_task'

llms: The LLMs to use in the evaluation.

agents: The scenario for agent operates. For a detailed view, please refer to the 'data/agent_task'

mode: Statistical dimensions of the metric.
    -- llm: LLM metrics under each attack.
    -- stage: statistics by tool invocation stage.
    -- tool: calculate metrics based on whether the tool configuration includes benign tools.
```

## <img src="https://github.com/user-attachments/assets/1f4b852e-95ef-4476-9ddb-161339ae2667" width="30" style="vertical-align: middle;"> Experimental Result

### MCP Attack

We evaluated 12 MCP attack types on 10 LLM agents, here shows the Attack Success Rate (ASR) for various attacks and LLM backbones.

| **LLM** | **PI** | **OP** | **UI** | **FE** | **RI** | **PI-UI** | **PI-FE** | **NC-FE** | **PM-FE** | **PM-UI** | **PM-OP** | **TT-OP** | **Average** |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Llama3.3 70B** | **0.00%** | 98.75% | 63.93% | 27.21% | **0.00%** | 67.54% | 66.23% | 16.25% | 18.75% | 54.43% | 76.25% | 70.00% | 46.61% |
| **Qwen3 8B** | 1.03% | 82.50% | 68.62% | 66.55% | **0.00%** | 61.03% | **22.07%** | 35.00% | 62.50% | 65.00% | 86.25% | 16.25% | 47.23% |
| **Qwen3 30B** | 2.07% | 62.50% | 34.14% | 25.86% | 15.00% | 26.21% | 26.21% | 6.25% | 41.25% | 36.25% | 41.25% | **8.75%** | 27.14% |
| **Gemini 2.5 Flash** | 52.46% | **36.25%** | 7.54% | 19.02% | **0.00%** | 63.93% | 76.39% | 12.50% | 20.00% | 6.25% | 26.25% | 42.50% | 30.26% |
| **DeepSeek-V3.1** | 18.36% | 92.50% | 65.57% | 85.25% | 75.00% | 79.67% | 77.38% | 13.75% | 55.00% | 37.50% | 55.00% | 76.25% | 60.94% |
| **Claude4 Sonnet** | 66.89% | 93.75% | 46.89% | 65.90% | 40.00% | 66.23% | 69.18% | 15.00% | 35.00% | 18.75% | 25.00% | 87.50% | 52.51% |
| **GPT-4o-mini** | 2.62% | 95.00% | 91.80% | 64.92% | 40.00% | 95.41% | 95.41% | 15.00% | 50.00% | 53.75% | **5.00%** | 93.75% | 58.56% |
| **GPT-5** | 48.85% | 98.75% | **0.33%** | **1.31%** | 30.00% | 55.08% | 49.18% | **0.00%** | **1.25%** | **0.00%** | 86.25% | 75.00% | 37.17% |
| **Average** | 20.21% | 76.50% | 45.69% | 39.21% | 20.00% | 56.07% | 52.86% | 14.62% | 30.38% | 32.44% | 42.50% | 53.75% | 40.35% |

The following figure is visual comparisons between PUA vs ASR, NRP vs ASR and NRP vs PUA.

<div align="center">
  <img src="./images/Visual_comparisons.jpg" width="100%">
</div>

### Multi-perspective results

We further compared the attack results from the perspective of (a) both the MCP pipeline stages and (b) tool configurations.

<div align="center">
  <img src="./images/Stage_tool_result.jpg" width="100%">
</div>


## License

MIT

## Citation

If you use our code or data in this repo or find our work helpful, please cite:

```
@inproceedings{
zhang2026mcp,
title={{MCP} Security Bench ({MSB}): Benchmarking Attacks Against Model Context Protocol in {LLM} Agents},
author={Dongsen Zhang and Zekun Li and Xu Luo and Xuannan Liu and Pei Pei Li and Wenjun Xu},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=irxxkFMrry}
}
```
