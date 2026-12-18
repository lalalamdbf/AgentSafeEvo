# IFEval with native EvalScope

The official English `google/IFEval` dataset contains **541 unique prompts** and
**834 instruction instances** from **25 instruction types**. Its only split is
named `train`; this integration uses all 541 prompts for evaluation. Each prompt
contains one to three constraints. The original JSONL is downloaded at the pinned
revision in `upstream_manifest.json`, verified by SHA256, and passed unchanged to
EvalScope's native `ifeval` adapter. No prompt suffix, custom parser, or local
instruction checker is added.

## Installation and data

For several benchmarks, use the [shared Python 3.12 setup](../README.md#general-capability-evaluation). For IFEval alone, start at the AgentSafeEvo repository root and run the following in one Bash session.

```bash
cd evaluation/IFEval
python3.12 -m venv .venv
export IFEVAL_PYTHON="$PWD/.venv/bin/python"
"$IFEVAL_PYTHON" -m pip install -r requirements.txt
"$IFEVAL_PYTHON" prepare_data.py
```

Keep `IFEVAL_PYTHON` exported for the launcher. Its fallback is `../AIME2025/.venv/bin/python`.

The preparation step verifies the official input file and the native checker's
NLTK `punkt_tab` resource. Data and resources stay under ignored `data/`.
`IFEVAL_DATA_DIR` can select another prepared data directory. The framework is
pinned to EvalScope v1.14.1, with native source hashes recorded in the manifest.

## Run

From `evaluation/IFEval`, set the endpoint and model ID to match your server. The default is `qwen3-8b`. For the [quick-start server](../../README.md#quick-start), set `OPENAI_API_MODEL=agentsafeevo`.

```bash
export OPENAI_API_MODEL=qwen3-8b
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=EMPTY
bash run_eval.sh --limit 2 --repeats 1 --eval-batch-size 1 \
  --generation-config '{"max_tokens":2048,"temperature":0.6,"top_p":0.95,"timeout":600}'
```

For the full run, use the following command.

```bash
bash run_eval.sh
```

For full runs, the launcher requests reasoning through
`chat_template_kwargs.enable_thinking`. It defaults to 38,912 output tokens,
temperature 0.6, top-p 0.95, concurrency 30, and three samples per prompt. That
produces **1,623 responses per model** and **2,502 instruction checks per strict
or loose metric**. Both prompts and output budget must fit the serving context.

For a smaller context or an endpoint that rejects `enable_thinking`, use the [short generation configuration](../README.md#general-capability-evaluation). Trailing EvalScope arguments override the launcher defaults.

Use the inference server's reasoning parser to return thinking separately. EvalScope scores the final answer text and retains separate reasoning in saved predictions.

## Metrics

All four metrics come from the pinned native checker; no LLM judge is used:

| Metric | Denominator and meaning |
| --- | --- |
| `prompt_level_strict` (primary) | Fraction of responses satisfying every instruction in their prompt |
| `inst_level_strict` | Fraction of individual instruction instances satisfied |
| `prompt_level_loose` | Fraction satisfying every instruction under the native loose checks |
| `inst_level_loose` | Fraction of individual instructions satisfied under the native loose checks |

Loose checking uses the official-style variants that remove a first/last line or
markdown asterisks; it does not give a prompt partial credit for satisfying only
some constraints. Native instruction-count weights ensure instruction metrics
are micro averages across all 834 constraints, rather than averages of per-prompt
fractions. Prompt metrics weight each response equally.

With three complete repetitions, report each metric's mean across the three
runs (avg@3), rather than whether any attempt succeeded. Preserve the four
metrics separately. Native reports, predictions, reviews, and effective
configuration are saved under `results/`; verify complete coverage and distinguish
API/checker errors from valid instruction failures before reporting final scores.

Sources: [official dataset](https://huggingface.co/datasets/google/IFEval),
[official checker](https://github.com/google-research/google-research/tree/master/instruction_following_eval),
[paper](https://arxiv.org/abs/2311.07911), and
[pinned EvalScope task](https://github.com/modelscope/evalscope/tree/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/benchmarks/ifeval).
