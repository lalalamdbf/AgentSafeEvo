# Vendored veRL runtime

This directory contains the veRL `0.8.0.dev` Python runtime copied from the same working repository as AgentSafeEvo. It includes the local model, checkpoint, rollout, and trainer changes used by Safe-Evolve. The source package is in `verl/`; examples, unrelated recipes, documentation builds, and upstream tests are omitted.

Install this local source before AgentSafeEvo:

```bash
python -m pip install -e ./verl
python -m pip install -e .
```

The training workflow also needs a compatible CUDA/PyTorch, vLLM, and attention environment. The optional `vllm` and `gpu` dependency groups reflect the original runtime's declared extras; choose versions compatible with your hardware and model stack.

The veRL runtime keeps its Apache-2.0 `LICENSE` and `Notice.txt`. It is a separate dependency package; the Safe-Evolve-specific defender loop remains under `agentsafeevo/verl/agent_loop/`.
