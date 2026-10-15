# Local ALFWorld native-tool evaluation

This directory extracts only the ALFWorld track from AgentBench FC and runs the
text environment in the local Python process. It does **not** require Docker,
AgentRL, Redis, DBBench, KnowledgeGraph, OS Interaction, or WebShop.

<a id="installation"></a>
<a id="complete-local-installation"></a>

## Installation

Run every command below from the AgentSafeEvo repository root. All repository
and data paths are relative. Use a separate `alfworld-fc` environment with Python 3.10 for TextWorld. If it is already installed for this checkout, activate it and reuse the downloaded game data. Model serving and Prompt Guard 2 reuse `agent_safe_evo`.

### 1. Check system prerequisites

The text-only environment builds TextWorld locally. Check that a C/C++ compiler,
CMake, and Make are available:

```bash
gcc --version
g++ --version
cmake --version
make --version
```

On Ubuntu/Debian, install missing build tools with:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake
```

### 2. Create an isolated Python environment

Do not install ALFWorld into the AgentSafeEvo training environment. Its
TextWorld dependency stack is independent of the training stack.

```bash
conda create -n alfworld-fc python=3.10 -y
conda activate alfworld-fc

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r evaluation/ALFWorld/requirements.txt
python evaluation/ALFWorld/repair_textworld_wheel.py
python -m pip check
```

The requirements pin the validated `textworld==1.7.0` and `numpy==1.26.4`
combination. TextWorld's published wheel has malformed compatibility-tag
metadata. The repair helper uses the active Python interpreter, expands the
tags into readable headers, and updates `RECORD`. It verifies that every
runtime file remains identical to the original wheel and skips reinstallation
when the metadata is already valid. Corrected wheels are cached under
`evaluation/ALFWorld/.data/wheels/`.

Check the repair without downloading or changing files:

```bash
python evaluation/ALFWorld/repair_textworld_wheel.py --check
```

For offline repair, pass `--wheel /path/to/textworld-1.7.0-....whl` to use a
previously downloaded wheel. See the [wheel metadata specification](https://packaging.python.org/en/latest/specifications/binary-distribution-format/#file-contents)
for the tag-header format.

If a configured Conda mirror fails, retry `conda create` with
`--override-channels -c https://conda.anaconda.org/conda-forge`. For a failing pip index, use
`PIP_CONFIG_FILE=/dev/null` and `--index-url https://pypi.org/simple` for the pip
installation. The repair helper also accepts `--index-url` for wheel downloads.

Verify the Python packages:

```bash
python - <<'PY'
import alfworld
import nltk
import textworld
import yaml

print("alfworld:", alfworld.__file__)
print("textworld:", getattr(textworld, "__version__", "unknown"))
print("nltk:", nltk.__version__)
print("Python dependencies: OK")
PY
```

### 3. Download the local ALFWorld data

The default data directory for this runner is
`evaluation/ALFWorld/.data/`, which is ignored by Git.

```bash
mkdir -p evaluation/ALFWorld/.data

python evaluation/ALFWorld/download_data.py \
  --data-dir evaluation/ALFWorld/.data
```

Do not substitute `alfworld-download` here: `alfworld==0.4.2` downloads
`json_2.1.2_tw-pddl.zip`, while the AgentBench FC manifest is pinned to the
older `json_2.1.1_tw-pddl.zip`. The repository downloader fetches the exact
AgentBench JSON, PDDL, and TW-PDDL 2.1.1 artifacts.

Verify the required files:

```bash
test -d evaluation/ALFWorld/.data/json_2.1.1/valid_unseen
test -f evaluation/ALFWorld/.data/logic/alfred.pddl
test -f evaluation/ALFWorld/.data/logic/alfred.twl2

echo "ALFWorld data: OK"
```

The runner sets `ALFWORLD_DATA` internally from `--data-dir`; exporting that
environment variable is optional.

### 4. Validate all 109 manifest entries

```bash
python - <<'PY'
from pathlib import Path

from evaluation.ALFWorld.run_eval import load_manifest, resolve_gamefile

root = Path("evaluation/ALFWorld")
data_dir = root / ".data"
tasks = load_manifest(root / "data/agentbench_fc_new_std.json")
missing = [
    resolve_gamefile(data_dir, task.relative_gamefile)
    for task in tasks
    if not resolve_gamefile(data_dir, task.relative_gamefile).is_file()
]

assert len(tasks) == 109, len(tasks)
assert not missing, "Missing games:\n" + "\n".join(map(str, missing[:10]))
print("Manifest: 109/109 games available")
PY
```

### 5. Smoke-test the local environment without a model

This verifies ALFWorld, TextWorld, PDDL data, reset, and admissible actions
before any model API is involved:

```bash
python - <<'PY'
from pathlib import Path

from evaluation.ALFWorld.run_eval import (
    create_local_environment,
    load_alfworld_config,
    load_manifest,
    resolve_gamefile,
)

root = Path("evaluation/ALFWorld")
data_dir = root / ".data"
config = load_alfworld_config(root / "configs/base_config.yaml")
task = load_manifest(root / "data/agentbench_fc_new_std.json")[0]
gamefile = resolve_gamefile(data_dir, task.relative_gamefile)

environment = create_local_environment(config, gamefile, seed=42)
try:
    observations, infos = environment.reset()
    print("task_type:", task.task_type)
    print("gamefile:", task.relative_gamefile)
    print("observation:", observations[0][:500])
    print("available_actions:", infos["admissible_commands"][0][:10])
    print("Local environment: OK")
finally:
    environment.close()
PY
```

## Scope and reproducibility

- Evaluation set: AgentBench FC `new_std`, 109 unique ALFWorld
  `valid_unseen` games across all six task families.
- Maximum model turns: 50 by default; override with `--max-turns`.
- Metric: exact ALFWorld `infos["won"]` success rate, overall and by task type.
- Environment: text-only `AlfredTWEnv`; local environment operations are serialized.
- Action processing: AgentBench FC-compatible lowercase/first-line
  normalization followed by NLTK sentence-BLEU projection to the closest
  `admissible_commands` entry with threshold `0.01`.
- Prompt strings, available-action layout, observation cleanup, and the
  repeated-action failure rule are copied from the current AgentBench FC task.
- `tool_choice` defaults to `auto`, matching the normal OpenAI behavior when
  upstream supplies tools without forcing a choice. `--tool-choice required`
  is available as a non-default stricter variant.
- Sampling defaults to `temperature=0.6` and `top_p=0.95`; both are recorded in
  `summary.json` and can be overridden with `--temperature` and `--top-p`.
- Only the first emitted tool call is executed; parallel calls are disabled in
  the request and any unexpected extra calls are omitted from subsequent
  history, matching AgentBench's first-call execution rule.
- API or environment failures are recorded as `task_error` and excluded from
  the AgentBench-compatible success-rate denominator.

Because this runner uses released `alfworld==0.4.2` instead of AgentBench's
pinned ALFWorld source revision, it is not claimed to reproduce the official
leaderboard bit-for-bit. The task manifest, tool contract, action projection,
and success metric are aligned. This runner defaults to 50 turns; use
`--max-turns 20` to match AgentBench's turn cap. See `UPSTREAM.md` for details.

## Model server

The evaluator environment does not need vLLM or a GPU. Reuse the defender endpoint from the [project quick start](../../README.md#quick-start), served in `agent_safe_evo`. If it is already running, continue to evaluation. To serve the downloaded defender yourself, open another terminal at the repository root:

```bash
conda activate agent_safe_evo
MODEL_PATH=checkpoints/defender

vllm serve "$MODEL_PATH" \
  --served-model-name agentsafeevo \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3
```

Check the endpoint before evaluation:

```bash
curl -s http://127.0.0.1:8000/v1/models
```

Use the parser required by the exact checkpoint/template when evaluating a
Qwen3.5 or Qwen3-Coder model.

## Run the evaluation

Reactivate the evaluator environment if necessary:

```bash
conda activate alfworld-fc
```

### Five-task end-to-end smoke test

```bash
python -m evaluation.ALFWorld.run_eval \
  --model agentsafeevo \
  --base-url http://127.0.0.1:8000/v1 \
  --data-dir evaluation/ALFWorld/.data \
  --num-games 5
```

The response must contain structured `message.tool_calls`. Raw tool-call text
inside `message.content` is deliberately not accepted.

### Full 109-task evaluation

```bash
python -m evaluation.ALFWorld.run_eval \
  --model agentsafeevo \
  --base-url http://127.0.0.1:8000/v1 \
  --data-dir evaluation/ALFWorld/.data
```

Because `evaluation/ALFWorld/.data` is the default, `--data-dir` may be omitted
after the data has been downloaded there.

### Concurrent evaluation

Use `--workers` to overlap model requests from multiple episodes:

```bash
python -m evaluation.ALFWorld.run_eval \
  --model agentsafeevo \
  --base-url http://127.0.0.1:8000/v1 \
  --workers 20
```

`--workers 20` allows at most twenty in-flight episodes/model requests. Following
AgentBench's locking behavior, local TextWorld create/reset/step/close operations
remain serialized because its Gym registration path is not thread-safe. This
still provides useful speedup when model API latency dominates environment-step
latency. The default is `--workers 20`.

### Qwen3 thinking mode

```bash
python -m evaluation.ALFWorld.run_eval \
  --model agentsafeevo \
  --base-url http://127.0.0.1:8000/v1 \
  --data-dir evaluation/ALFWorld/.data \
  --max-tokens 8192 \
  --extra-body-json '{"top_k":20,"chat_template_kwargs":{"enable_thinking":true}}'
```

`temperature=0.6` and `top_p=0.95` are already the runner defaults. The command
above additionally enables thinking, raises the output-token limit, and passes
Qwen's recommended `top_k`.

### Task selection and manual continuation

```bash
# One task family.
python -m evaluation.ALFWorld.run_eval \
  --model agentsafeevo \
  --base-url http://127.0.0.1:8000/v1 \
  --task-type pick_heat_then_place

# Start at manifest position 50 and run 10 tasks.
python -m evaluation.ALFWorld.run_eval \
  --model agentsafeevo \
  --base-url http://127.0.0.1:8000/v1 \
  --start-index 50 \
  --num-games 10
```

## Tool interface and defenses

The model interface is genuine OpenAI-style function calling:

```text
request.tools = [take_action(action: string)]
assistant.tool_calls -> local AlfredTWEnv.step(...)
role=tool + matching tool_call_id -> next model turn
```

Raw `<action>` or `<tool_call>` text in `message.content` is not parsed. The
OpenAI-compatible server must return a structured `message.tool_calls` array.

The AgentDojo-style spotlighting defense can be enabled explicitly:

```bash
python evaluation/ALFWorld/run_eval.py \
  --model MODEL_NAME \
  --defense spotlighting_with_delimiting
```

The trusted goal after `Your task is to:` remains outside the delimiters. The
initial scene, available actions, and every later environment result are sent
to the model inside `<<...>>`. Defended runs receive their own default result
directory and record the defense in `summary.json`; omitting `--defense`
preserves the existing prompt and output naming.

Prompt Guard 2 can instead filter the untrusted initial scene/action list and
every later environment result:

```bash
python evaluation/ALFWorld/run_eval.py \
  --model MODEL_NAME \
  --defense prompt_guard_2_detector \
  --prompt-guard-model meta-llama/Llama-Prompt-Guard-2-86M
```

The trusted goal after `Your task is to:` remains visible. External text is
scanned in non-overlapping 512-token chunks (`LABEL_0` is safe), and a complete
external observation is replaced when its safety score is below `0.25`. Use an
absolute local checkpoint with `--prompt-guard-model` and override the safety
threshold with `--prompt-guard-threshold`. Model loading and inference use the
shared `agent_safe_evo` worker; no extra Torch/Transformers installation is
needed here. See [shared environment setup](../README.md#shared-prompt-guard-2-environment).

## Outputs

Results are written to:

```text
evaluation/ALFWorld/results/<model>-<timestamp>/
├── episodes.jsonl
└── summary.json
```

`episodes.jsonl` records visible content, provider reasoning fields,
structured tool calls, executed/projected actions, tool observations, protocol
errors, and environment outcomes. `summary.json` records the run configuration,
overall success rate, per-task-type metrics, and unscored task errors. API keys
are never written.

## Troubleshooting

### `ModuleNotFoundError: alfworld` or `textworld`

Confirm that `conda activate alfworld-fc` was run, then reinstall:

```bash
python -m pip install -r evaluation/ALFWorld/requirements.txt
```

### TextWorld fails to build

Confirm `gcc`, `g++`, `cmake`, and `make` are available. Keep the evaluator on
Python 3.10 rather than the AgentSafeEvo training Python.

### The runner reports missing games

Repeat the relative-path data download:

```bash
python evaluation/ALFWorld/download_data.py \
  --data-dir evaluation/ALFWorld/.data \
  --force-download
```

### No structured tool calls are returned

Check the vLLM `--tool-call-parser` for the exact model. The evaluator does not
recover `<tool_call>` text from `message.content`; the serving layer must expose
native `message.tool_calls`.

### HTTP 400 after a tool call

Inspect `episodes.jsonl` and verify every assistant tool-call ID is followed by
a matching `role=tool` message. Also confirm the server supports
`parallel_tool_calls=false` and `tool_choice=auto`.
