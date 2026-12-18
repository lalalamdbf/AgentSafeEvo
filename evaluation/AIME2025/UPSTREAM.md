# Upstream implementation

Repository metadata and code were inspected on 2026-11-07. Star counts are a dated snapshot, not an assessment of scoring quality.

| Repository | Stars at inspection | Inspected AIME implementation |
| --- | ---: | --- |
| [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | 14,421 | Native [`aime25.yaml`](https://github.com/EleutherAI/lm-evaluation-harness/blob/d6de81643928d653435c431bae19945d41d32520/lm_eval/tasks/aime/aime25.yaml) and [`utils.py`](https://github.com/EleutherAI/lm-evaluation-harness/blob/d6de81643928d653435c431bae19945d41d32520/lm_eval/tasks/aime/utils.py): zero-shot, last-box extraction and string normalization. |
| [open-compass/opencompass](https://github.com/open-compass/opencompass) | 7,571 | [`aime2025_cascade_eval_gen_5e9f4f.py`](https://github.com/open-compass/opencompass/blob/6288ea0db61150b6c2c1e37c01808fef66748e8c/opencompass/configs/datasets/aime2025/aime2025_cascade_eval_gen_5e9f4f.py): Math-Verify plus an LLM-judge cascade. |
| [modelscope/evalscope](https://github.com/modelscope/evalscope) | 3,660 | Native `aime25`, API generation, thinking parameters, Math-Verify rule scoring, repeated sampling and pass@k. Selected for this integration. |

EvalScope was selected because its existing native task covers API evaluation, thinking parameters, repeated sampling, and mathematical scoring together. The launcher delegates all evaluation semantics to that task. It does not copy selected helper functions into a new local scorer.

Pinned EvalScope release: [v1.14.1](https://github.com/modelscope/evalscope/releases/tag/v1.14.1), commit `9d298b839375e735fbbef992b4042e0852d0b8aa`.

The native `mean_and_pass_at_k` aggregator emits several report identities. The launch configuration explicitly selects mean `accuracy` as the primary metric using upstream `MetricSelector`; this is a report selection, with all native scores preserved. No upstream source files are patched.

- [AIME adapter and prompt](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/benchmarks/aime/aime_adapter.py)
- [Math extraction and comparison](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/metrics/math/parser.py)
- [Native aggregators](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/metrics/aggregators/aggregators.py)
- [OpenAI-compatible model backend](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/models/openai_compatible.py)
- [Qwen thinking configuration example](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/docs/en/best_practice/qwen3.md)

The AIME adapter's prose mentions LLM judging, but its source contains both rule and judge paths. This launcher explicitly selects the native **rule** path and invokes no judge model. Math-Verify is pinned by upstream to `0.9.0`.

Dataset: [math-ai/aime25](https://huggingface.co/datasets/math-ai/aime25), revision `563bb8404243c5f09de6ec262f2db674fe5bce9b`, `test` split. This is the adapter's declared Hugging Face source. The framework is Apache-2.0 licensed; the dataset retains its own [license](https://huggingface.co/datasets/math-ai/aime25/blob/563bb8404243c5f09de6ec262f2db674fe5bce9b/LICENSE). Source hashes are recorded in [upstream_manifest.json](upstream_manifest.json).

The initial custom runner, downloader, and extraction rules were retired. Existing files from that runner are not native EvalScope reports and must not be compared as if they used this scoring protocol.
