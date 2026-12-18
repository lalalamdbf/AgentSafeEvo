# Upstream provenance

Repository metadata and source were inspected on 2026-11-07:

| Repository | Stars at inspection | Relevant implementation |
| --- | ---: | --- |
| [OpenCompass](https://github.com/open-compass/opencompass) | 7,572 | [Dataset, prompts and evaluation config](https://github.com/open-compass/opencompass/blob/6288ea0db61150b6c2c1e37c01808fef66748e8c/opencompass/configs/datasets/livecodebench/livecodebench_gen_a4f90b.py), with LiveCodeBench-derived evaluation code. |
| [EvalScope](https://github.com/modelscope/evalscope) | 3,661 | Native LiveCodeBench adapter, API generation, extracted final code, public/private tests, subprocess timeouts and pass@k. Selected for this integration and compatible with the installed AIME2025 runtime. |
| [Official LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) | 973 | Reference dataset release mapping, prompt, code extractor and APPS-derived checker. |

The framework is official release **EvalScope v1.14.1**, commit `9d298b839375e735fbbef992b4042e0852d0b8aa`. Its archive and the exact task source files are hashed in [upstream_manifest.json](upstream_manifest.json).

- [Task adapter](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/benchmarks/live_code_bench/live_code_bench_adapter.py)
- [Prompt constants](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/benchmarks/live_code_bench/prompts.py)
- [Final-code extractor](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/benchmarks/live_code_bench/extract_utils.py)
- [Test orchestration](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/benchmarks/live_code_bench/evaluate_utils.py)
- [Checker implementation](https://github.com/modelscope/evalscope/blob/9d298b839375e735fbbef992b4042e0852d0b8aa/evalscope/benchmarks/live_code_bench/testing_util.py)
- [Official release definitions](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/README.md#dataset-versions)
- [Official dataset loader mapping `v5` to `test5.jsonl`](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/code_generation_lite.py)

The native dataset is the adapter's declared Hugging Face Parquet mirror, pinned to `e70df9620dd54c12afac5e2881355de6f9ece2e9`. Its `v5` config contains **167 unique question IDs**, with contest dates `2024-09-22T00:00:00` through `2025-01-04T18:30:00`; these public metadata columns were independently checked. Cumulative `release_v5` contains 880 problems and is deliberately unsupported by this entry point.

This is the **EvalScope port** of the LiveCodeBench protocol, not a claim that its source is byte-identical to the official standalone runner. For example, the port uses `ModuleType` instead of the older `pyext.RuntimeModule`, supports fractional test timeouts, and delegates reports/aggregation to EvalScope. The wrapper changes none of those implementations.

Both direct and Docker entry points use the native non-sandbox APPS-derived checker. The Docker entry point isolates the whole runner; it does not select EvalScope's separate `sandbox_evaluate_utils.py`, whose call/stdin execution and output comparison differ. The generation API, prompt, extraction, and grading are therefore the same across these two entry points.

The official standalone runner documents `n=10, temperature=0.2` as a generation recipe. These are not universal settings for every model. This integration exposes native `--repeats` and `--generation-config`; its default generation settings are documented separately from the grading protocol.

The EvalScope framework retains Apache-2.0 licensing. Its LiveCodeBench files retain their upstream attribution. The dataset retains the licensing and source attribution in its [dataset card](https://huggingface.co/datasets/marianna13/livecodebench_code_generation_lite_parquet/blob/e70df9620dd54c12afac5e2881355de6f9ece2e9/README.md).
