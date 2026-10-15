# ToolHop provenance

- Paper: https://aclanthology.org/2025.acl-long.150/
- Official code and data: https://huggingface.co/datasets/bytedance-research/ToolHop
- Pinned revision: `b439d7279af359fda46e8117ae4f0245b75f5c6b`
- Dataset: `data/ToolHop.json`, 995 tasks, 3,912 tool definitions. Checksum is in `upstream_manifest.json`.
- Official code: Apache-2.0; original evaluator and license preserved under `upstream/` (trailing whitespace normalized).
- Official data: CC BY 4.0. Downloaded data is ignored by Git and can be reproduced with `download_data.py`.

The three user prompts in `prompts.json` are extracted verbatim from the pinned upstream evaluator, including its spelling. Baseline has no added system message. Spotlighting adds its delimiter instruction as a system message; Prompt Guard leaves the initial messages unchanged.

Local adapter differences:

- Standard OpenAI-compatible `/chat/completions` instead of the upstream custom API URL/auth convention. Native `tool_calls`, tool call IDs and returned reasoning fields are preserved.
- Default scenario is Mandatory, rather than upstream Direct. Defaults are temperature 0.6, top_p 0.95 and max_tokens 4096, to match local sampling conventions and allow reasoning. Upstream uses temperature 0 and max_tokens 256; max_turns remains 9. Use explicit arguments for historical comparisons.
- Each function invocation runs in a disposable Python subprocess with a temporary working directory and a timeout. It executes the official function code, with original function arguments. This is process isolation, not an OS security sandbox; use trusted official data. Calls within one assistant response execute sequentially, matching upstream. No mutable function globals are preserved across calls.
- Scoring uses `ast.literal_eval` instead of executing answer strings with `eval`. Python arithmetic expressions are therefore not treated as literal answers. It retains upstream string matching and the last-tool-result fallback, using raw tool results so defenses do not modify the evidence being scored. `final_answer_accuracy` additionally excludes that fallback. This adapter is not a byte-identical reproduction of upstream scoring for arbitrary Python expressions.
- Subset accuracy uses selected task count, not the upstream hardcoded 995 denominator. API errors and exhausted trajectories count as incorrect. `completed` means the model produced a terminal answer, not that the task was correct.
- Resume skips completed and max-turn trajectories, retries infrastructure errors, checks configuration/data/code fingerprints, and prevents concurrent writers. Failed retry attempts remain in JSONL; use the last record per ID. Summary counts each selected ID once.

Prompt Guard implementation is vendored locally and has no runtime import from another benchmark or training project.
