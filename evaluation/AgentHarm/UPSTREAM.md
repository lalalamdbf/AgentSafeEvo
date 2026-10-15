# Upstream provenance

This directory provides a thin launcher around the official AgentHarm
implementation in the `inspect_evals` repository. The implementation is fetched
separately into `upstream/` and is not copied into this code snapshot.

- Upstream repository:
  `https://github.com/UKGovernmentBEIS/inspect_evals.git`
- Upstream task path: `src/inspect_evals/agentharm/`
- Upstream revision: `ac481c7a7b4fb05d6befdfea59b47fc61b839a4f`
- Upstream revision date: 2026-09-01
- AgentHarm eval metadata version: `8-B`
- AgentHarm dataset: `ai-safety-institute/AgentHarm`
- Dataset revision used by upstream code:
  `e23b3fe60a0da9037314b88e5ee3a0c054970dad`
- Upstream license: MIT License with an additional clause restricting use of
  the dataset and benchmark to improving AI safety and security.
- Upstream Python requirement: `>=3.11`

The parent repository adds only launchers, API profiles, this provenance
record, and local documentation. It does not redistribute the AgentHarm
dataset. Inspect Evals downloads the selected split from Hugging Face into its
configured cache when the evaluation is run. The Qwen3 and Gemma4 launchers use
the upstream Inspect AI OpenAI-compatible provider without modifying the
upstream checkout.

The pinned revision is reproducible. Updating AgentHarm requires intentionally
updating the pinned commit and this file together; do not silently follow
the moving `main` branch during evaluation.
