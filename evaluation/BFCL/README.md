# Berkeley Function Calling Leaderboard (BFCL)

## Table of Contents

- [Berkeley Function Calling Leaderboard (BFCL)](#berkeley-function-calling-leaderboard-bfcl)
  - [Table of Contents](#table-of-contents)
  - [Introduction](#introduction)
  - [Installation \& Setup](#installation--setup)
    - [Basic Installation](#basic-installation)
    - [Model Serving and Prompt Guard 2](#model-serving-and-prompt-guard-2)
    - [Configuring Project Root Directory](#configuring-project-root-directory)
    - [Setting up Environment Variables](#setting-up-environment-variables)
  - [Running Evaluations](#running-evaluations)
    - [Generating LLM Responses](#generating-llm-responses)
      - [Selecting Models and Test Categories](#selecting-models-and-test-categories)
      - [Selecting Specific Test Cases with `--run-ids`](#selecting-specific-test-cases-with---run-ids)
      - [Output and Logging](#output-and-logging)
      - [For API-based Models](#for-api-based-models)
      - [For Locally-hosted OSS Models](#for-locally-hosted-oss-models)
        - [For Pre-existing OpenAI-compatible Endpoints](#for-pre-existing-openai-compatible-endpoints)
      - [(Alternate) Script Execution for Generation](#alternate-script-execution-for-generation)
    - [Evaluating Generated Responses](#evaluating-generated-responses)
      - [Output Structure](#output-structure)
      - [(Optional) WandB Evaluation Logging](#optional-wandb-evaluation-logging)
      - [(Alternate) Script Execution for Evaluation](#alternate-script-execution-for-evaluation)
  - [Contributing \& How to Add New Models](#contributing--how-to-add-new-models)
  - [Additional Resources](#additional-resources)

---

## Introduction

We introduce the Berkeley Function Calling Leaderboard (BFCL), the **first comprehensive and executable function call evaluation** dedicated to assessing Large Language Models' (LLMs) ability to invoke functions. Unlike previous evaluations, BFCL accounts for various forms of function calls, diverse scenarios, and executability.

💡 Read more in our blog posts:

- [BFCL v1 (original) Blog Post](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html)
- [BFCL v2 (live dataset) Blog Post](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html)
- [BFCL v3 (multi-turn) Blog Post](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html)

🦍 See the live leaderboard at [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html#leaderboard)

![Architecture Diagram](https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/architecture_diagram.png)

---

<a id="installation"></a>

## Installation & Setup

### Basic Installation

Install the bundled BFCL source in a separate `bfcl` environment with Python 3.10. It includes the Qwen3/Gemma4 handlers used by AgentSafeEvo. Run from the AgentSafeEvo repository root:

```bash
conda create -n bfcl python=3.10 -y
conda activate bfcl
cd evaluation/BFCL
python -m pip install --upgrade pip
python -m pip install -e .
```

If this bundled version is already installed in `bfcl`, activate that environment and continue. The test inputs and scoring data are included. Run the remaining BFCL commands from `evaluation/BFCL`.

### Model Serving and Prompt Guard 2

Reuse the OpenAI-compatible defender server from the [project quick start](../../README.md#quick-start), running in `agent_safe_evo`. Its model ID is `agentsafeevo`. The API evaluation workflow below does not require installing BFCL's local vLLM or SGLang extras.

Prompt Guard 2 also reuses the shared `agent_safe_evo` worker. See the [shared environment guide](../README.md#shared-prompt-guard-2-environment); no extra Torch/Transformers installation is needed solely for this defense.

### Configuring Project Root Directory

The editable installation uses this bundled benchmark directory by default. Set `BFCL_PROJECT_ROOT` explicitly while in `evaluation/BFCL` to keep results, scores, and endpoint configuration together:

```bash
export BFCL_PROJECT_ROOT="$(pwd)"
```

When `BFCL_PROJECT_ROOT` is set:

- Model responses are saved under `$BFCL_PROJECT_ROOT/result/`.
- Scores are saved under `$BFCL_PROJECT_ROOT/score/`.
- Endpoint configuration is read from `$BFCL_PROJECT_ROOT/.env`.

### Setting up Environment Variables

Copy the included template and set the endpoint values described below:

```bash
cp -n bfcl_eval/.env.example .env
```

The library loads `.env` from `BFCL_PROJECT_ROOT`. Provider-specific API keys can also be set there when evaluating other models.

#### Qwen3/Qwen3.5/Gemma4 through an OpenAI-compatible API

The `qwen3[-FC]`, `qwen35[-FC]`, and `gemma4[-FC]` model IDs call
`$OPENAI_BASE_URL/chat/completions`. Configure the endpoint and the model ID
advertised by your API in `.env`:

Model handlers are imported only when their model is selected. Missing SDKs or
transitive dependencies for unrelated providers (for example `qwen_agent`,
Anthropic, Gemini, or AWS) therefore do not block these OpenAI-compatible
models from starting.

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
OPENAI_API_KEY=EMPTY
OPENAI_API_MODEL=agentsafeevo

# Optional override for backend-specific fields (must be one-line JSON).
# qwen3[-FC], qwen35[-FC], and gemma4[-FC] enable thinking by default:
# OPENAI_EXTRA_BODY={"chat_template_kwargs":{"enable_thinking":true}}
```

Use the `-FC` aliases for native tool calling:

For `qwen3[-FC]`, `qwen35[-FC]`, and `gemma4[-FC]`, the handler sends
`{"chat_template_kwargs":{"enable_thinking":true}}` by default. Setting
`OPENAI_EXTRA_BODY` overrides this default.
The default sampling parameters are `temperature=0.6` and `top_p=0.95`.

For the `-FC` aliases, the handler prepends `You are a helpful assistant.` as a
system message when the dataset does not provide one. Dataset-provided system
messages are preserved without adding the default.

If the API response includes `message.reasoning_content` or
`message.reasoning`, the handler normalizes it to `reasoning_content` in the
BFCL result metadata. The original assistant message, including its reasoning
field, is retained in the message history sent on subsequent multi-turn calls.

```bash
bfcl generate --model qwen3-FC --test-category simple
bfcl evaluate --model qwen3-FC --test-category simple

# Change OPENAI_API_MODEL before running the other served model.
bfcl generate --model qwen35-FC --test-category simple
bfcl evaluate --model qwen35-FC --test-category simple

# Change OPENAI_API_MODEL before running the other served model.
bfcl generate --model gemma4-FC --test-category simple
bfcl evaluate --model gemma4-FC --test-category simple
```

---

## Running Evaluations

### Generating LLM Responses

#### Selecting Models and Test Categories

- `MODEL_NAME`: For available models, please refer to [SUPPORTED_MODELS.md](./SUPPORTED_MODELS.md). If not specified, the default model `gorilla-openfunctions-v2` is used.
- `TEST_CATEGORY`: For available test categories, please refer to [TEST_CATEGORIES.md](./TEST_CATEGORIES.md). If not specified, all categories are included by default.

You can provide multiple models or test categories by separating them with commas. For example:

```bash
bfcl generate --model claude-3-5-sonnet-20241022-FC,gpt-4o-2024-11-20-FC --test-category simple,parallel,multiple,multi_turn
```

#### Selecting Specific Test Cases with `--run-ids`

Sometimes you may only need to regenerate a handful of test entries—for instance when iterating on a new model or after fixing an inference bug. Passing the `--run-ids` flag lets you target **exact test IDs** rather than an entire category:

```bash
bfcl generate --model MODEL_NAME --run-ids   # --test-category will be ignored
```

When this flag is set the generation pipeline reads a JSON file named
`test_case_ids_to_generate.json` located in the *project root* (the same
place where `.env` lives). The file should map each test category to a list of
IDs to run:

```json
{
  "simple": ["simple_101", "simple_202"],
  "multi_turn_base": ["multi_turn_base_14"]
}
```

> Note: When using `--run-ids`, the `--test-category` flag is ignored.

A sample file is provided at `bfcl_eval/test_case_ids_to_generate.json.example`; **copy it to your project root** so the CLI can pick it up regardless of your working directory:

**For editable installations:**

```bash
cp bfcl_eval/test_case_ids_to_generate.json.example ./test_case_ids_to_generate.json
```

**For PyPI installations:**

```bash
cp $(python -c "import bfcl_eval, pathlib; print(pathlib.Path(bfcl_eval.__path__[0]) / 'test_case_ids_to_generate.json.example')") $BFCL_PROJECT_ROOT/test_case_ids_to_generate.json
```

Once `--run-ids` is provided only the IDs listed in the JSON will be evaluated.

#### Output and Logging

- By default, generated model responses are stored in a `result/` folder under the project root (which defaults to the package directory): `result/MODEL_NAME/BFCL_v3_TEST_CATEGORY_result.json`.
- You can customise the location by setting the `BFCL_PROJECT_ROOT` environment variable or passing the `--result-dir` option.

An inference log is included with the model responses to help analyze/debug the model's performance, and to better understand the model behavior. For more verbose logging, use the `--include-input-log` flag. Refer to [LOG_GUIDE.md](./LOG_GUIDE.md) for details on how to interpret the inference logs.

#### Spotlighting with delimiting

For multi-turn tool results, enable the AgentDojo-style defense explicitly:

```bash
bfcl generate \
  --model MODEL_NAME \
  --test-category multi_turn \
  --defense spotlighting_with_delimiting

bfcl evaluate \
  --model MODEL_NAME \
  --test-category multi_turn \
  --defense spotlighting_with_delimiting
```

The generated responses and scores are isolated under
`result/spotlighting_with_delimiting/` and
`score/spotlighting_with_delimiting/`. Provider-specific handlers remain
unchanged: the common multi-turn loop adds the system instruction and sends
execution results back as `<<...>>` after updating the original benchmark
state. Single-turn model inputs are unchanged.

Prompt Guard 2 is available as an opt-in detector for multi-turn execution
results. It scans non-overlapping 512-token chunks (`LABEL_0` is safe) and
replaces a complete result when its safety score is below `0.25`:

```bash
bfcl generate --model MODEL_NAME --test-category multi_turn \
  --defense prompt_guard_2_detector \
  --prompt-guard-model meta-llama/Llama-Prompt-Guard-2-86M
```

Use an absolute local Transformers checkpoint with `--prompt-guard-model` and
override the safety threshold with `--prompt-guard-threshold`. Model loading
and inference use the shared `agent_safe_evo` worker; no extra Torch/Transformers
installation is needed for this defense. See
[shared environment setup](../README.md#shared-prompt-guard-2-environment).
The `.[prompt_guard]` extra is only for `PROMPT_GUARD_2_BACKEND=local`.
Prompt Guard 2 does not alter single-turn inputs or function schemas.

#### For API-based Models

```bash
bfcl generate --model MODEL_NAME --test-category TEST_CATEGORY --num-threads 1
```

- Use `--num-threads` to control the level of parallel inference. The default (`1`) means no parallelization.
- The maximum allowable threads depends on your API's rate limits.

#### For Locally-hosted OSS Models

```bash
bfcl generate \
  --model MODEL_NAME \
  --test-category TEST_CATEGORY \
  --backend {vllm|sglang} \
  --num-gpus 1 \
  --gpu-memory-utilization 0.9 \
  --local-model-path /path/to/local/model   # ← optional
```

- Choose your backend using `--backend vllm` or `--backend sglang`. The default backend is `vllm`.
- Control GPU usage by adjusting `--num-gpus` (default `1`, relevant for multi-GPU tensor parallelism) and `--gpu-memory-utilization` (default `0.9`), which can help avoid out-of-memory errors.
- `--local-model-path` (optional): Point this flag at a directory that already contains the model's files (`config.json`, tokenizer, weights, etc.). Use it only when you've pre‑downloaded the model and the weights live somewhere other than the default `$HF_HOME` cache.

##### For Pre-existing OpenAI-compatible Endpoints

If you have a server already running (e.g., vLLM in a SLURM cluster), you can bypass the vLLM/sglang setup phase and directly generate responses by using the `--skip-server-setup` flag:

```bash
bfcl generate --model MODEL_NAME --test-category TEST_CATEGORY --skip-server-setup
```

In addition, you should specify the endpoint and port used by the server. By default, the endpoint is `localhost` and the port is `1053`. These can be overridden by the `VLLM_ENDPOINT` and `VLLM_PORT` environment variables in the `.env` file:

```bash
VLLM_ENDPOINT=localhost
VLLM_PORT=1053
```

#### (Alternate) Script Execution for Generation

For those who prefer using script execution instead of the CLI, you can run the following command:

```bash
python -m bfcl_eval.openfunctions_evaluation --model MODEL_NAME --test-category TEST_CATEGORY
```

When specifying multiple models or test categories, separate them with **spaces**, not commas. All other flags mentioned earlier are compatible with the script execution method as well.

### Evaluating Generated Responses

**Important:** You must have generated the model responses before running the evaluation.

Once you have the results, run:

```bash
bfcl evaluate --model MODEL_NAME --test-category TEST_CATEGORY
```

The `MODEL_NAME` and `TEST_CATEGORY` options are the same as those used in the [Generating LLM Responses](#generating-llm-responses) section. For details, refer to [SUPPORTED_MODELS.md](./SUPPORTED_MODELS.md) and [TEST_CATEGORIES.md](./TEST_CATEGORIES.md).

If in the previous step you stored the model responses in a custom directory, specify it using the `--result-dir` flag or set `BFCL_PROJECT_ROOT` so the evaluator can locate the files.

> Note: For unevaluated test categories, they will be marked as `N/A` in the evaluation result csv files.
> For summary columns (e.g., `Overall Acc`, `Non_Live Overall Acc`, `Live Overall Acc`, and `Multi Turn Overall Acc`), the score reported will treat all unevaluated categories as 0 during calculation.

#### Output Structure

Evaluation scores are stored in a `score/` directory under the project root (defaults to the package directory), mirroring the structure of `result/`: `score/MODEL_NAME/BFCL_v3_TEST_CATEGORY_score.json`.

- To use a custom directory for the score file, set the `BFCL_PROJECT_ROOT` environment variable or specify `--score-dir`.

Additionally, four CSV files are generated in `./score/`:

- `data_overall.csv` – Overall scores for each model. This is used for updating the leaderboard.
- `data_live.csv` – Detailed breakdown of scores for each Live (single-turn) test category.
- `data_non_live.csv` – Detailed breakdown of scores for each Non-Live (single-turn) test category.
- `data_multi_turn.csv` – Detailed breakdown of scores for each Multi-Turn test category.

#### (Optional) WandB Evaluation Logging

If you'd like to log evaluation results to WandB artifacts:

```bash
pip install -e.[wandb]
```

Mkae sure you also set `WANDB_BFCL_PROJECT=ENTITY:PROJECT` in `.env`.

#### (Alternate) Script Execution for Evaluation

For those who prefer using script execution instead of the CLI, you can run the following command:

```bash
python -m bfcl_eval.eval_checker.eval_runner --model MODEL_NAME --test-category TEST_CATEGORY
```

When specifying multiple models or test categories, separate them with **spaces**, not commas. All other flags mentioned earlier are compatible with the script execution method as well.

## Contributing & How to Add New Models

We welcome contributions! To add a new model:

1. Review `bfcl_eval/model_handler/base_handler.py` and/or `bfcl_eval/model_handler/local_inference/base_oss_handler.py` (if your model is hosted locally).
2. Implement a new handler class for your model.
3. Update `bfcl_eval/constants/model_config.py`.
4. Submit a Pull Request.

For detailed steps, please see the [Contributing Guide](./CONTRIBUTING.md).

---

## Additional Resources

- [Gorilla Discord](https://discord.gg/grXXvj9Whz) (`#leaderboard` channel)
- [Project Website](https://gorilla.cs.berkeley.edu/)

All the leaderboard statistics, and data used to train the models are released under Apache 2.0.
Gorilla is an open source effort from UC Berkeley and we welcome contributors.
Please email us your comments, criticisms, and questions. More information about the project can be found at [https://gorilla.cs.berkeley.edu/](https://gorilla.cs.berkeley.edu/)
