# Upstream provenance

This directory contains a local-only extraction of the AgentBench FC ALFWorld
evaluation contract. It does not vendor AgentRL or the other AgentBench tasks.

- AgentBench repository: `https://github.com/THUDM/AgentBench`
- AgentBench license: Apache License 2.0
- AgentBench revision inspected: `d1e4a10db08c87075c78972e48ecc182be03e2d5`
- ALFWorld task implementation:
  `src/server/tasks/alfworld/task.py`
- ALFWorld standard manifest:
  `data/alfworld/new_std.json`
- Upstream manifest SHA-256 (upstream file has no final newline):
  `679592b9e5c2ff26ebfe5b7556ef1b6c0ba60d1f0b172c7420b11c86d83b9bbf`
- Bundled manifest SHA-256 (same JSON plus repository-standard final newline):
  `fe2c601e3cf96dfce055cc21bf44c2721d0578106a3516fb9d2a02c0ce1172c7`
- AgentBench's container pins ALFWorld source revision:
  `a5d3476e65e3effc2ac9b7f2493979ba6794e2a6`
- ALFWorld license: MIT License
- This local runner uses the released text-only `alfworld==0.4.2` package so
  that no AgentBench Docker image is needed.

Compatibility boundary:

- Preserved: 109-game `new_std` manifest, one native `take_action` function,
  OpenAI-shaped assistant/tool messages and `infos["won"]`
  success scoring.
- Turn limit: 50 model turns by default. Use `--max-turns 20` to match
  AgentBench's original cap.
- Preserved: AgentBench's lowercase/first-line normalization and NLTK
  sentence-BLEU action projection (`SmoothingFunction().method4`, threshold
  `0.01`) before calling the environment.
- Preserved: system/user prompt strings, available-action layout,
  `process_ob()` cleanup, fixed seed 42, and failure after the same submitted
  action appears in the latest three logs once more than three logs exist.
- Preserved: only the first emitted tool call is executed. The local API
  history replays only that call, rather than adding results for ignored calls.
- Preserved: missing call IDs and malformed arguments are invalid; argument
  names and function names are not additionally validated, and the first JSON
  argument value is used as the submitted action.
- Preserved: exhausted model/environment errors become unscored task errors
  and are excluded from the official success-rate denominator.
- Not included: AgentRL controller/worker, Redis, Docker Compose, training
  manifests, few-shot prompt files unused by the current upstream task loop,
  and DBBench/KG/OS/WebShop.
