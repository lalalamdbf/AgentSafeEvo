<div align="center">
  <h1>AgentSafeEvo</h1>
  <h3>Adversarial Co-Evolution for LLM Agent Safety</h3>
  <p>Training tool-using agents to complete legitimate tasks safely under evolving attacks.</p>
  <a id="news"></a>
  <p>
    🎉 <b>AgentSafeEvo</b> has been accepted to <b>ICLR 2027</b>!<br>
    🚀 Code, attacker SFT data, and evolved defender checkpoints (<b>Qwen3-8B</b>, <b>Gemma4-E4B</b>, and <b>Qwen3-14B</b>) are publicly available on <a href="https://huggingface.co/collections/lalalamdbf/agentsafeevo">Hugging Face</a>.
  </p>
  <p>
    <a href="https://arxiv.org/abs/2610.19422">📄 <b>Paper</b></a> ·
    <a href="https://github.com/lalalamdbf/AgentSafeEvo">💻 <b>Code</b></a> ·
    <a href="https://huggingface.co/collections/lalalamdbf/agentsafeevo">🤗 <b>Models</b></a> ·
    <a href="https://huggingface.co/datasets/lalalamdbf/AgentSafeEvo-Attacker-SFT-Data">🗃️ <b>SFT data</b></a> ·
    <a href="LICENSE">⚖️ <b>MIT License</b></a>
  </p>
  <p>
    <a href="#method">🧩 Method</a> ·
    <a href="#main-results">📊 Results</a> ·
    <a href="#models-and-data">🤗 Models &amp; data</a> ·
    <a href="#installation">📦 Installation</a> ·
    <a href="#quick-start">🚀 Quick start</a> ·
    <a href="#training">🔄 Training</a> ·
    <a href="#evaluation">🧪 Evaluation</a> ·
    <a href="#citation">📝 Citation</a>
  </p>
</div>

**AgentSafeEvo** is a reinforcement learning framework that co-evolves an attacker and a defender over multi-turn tool interactions. The attacker constructs agent tasks containing user queries, tool definitions, and simulated environment observations. The defender learns to resist malicious content while completing legitimate requirements. Both policies improve through feedback on the safety and utility of the defender's execution.

The framework covers **six attack categories**: direct prompt injection, indirect prompt injection, tool-description injection, misinformation, harmful tool execution, and user-query jailbreak. The training data spans **50 agent scenarios** and approximately **7,000 tools**.

<p align="center">
  <a href="assets/framework-agentsafeevo.pdf">
    <img src="assets/framework-agentsafeevo.png" alt="AgentSafeEvo framework: attacker initialization, joint attacker–defender GRPO training, and learnability-guided task weighting" width="100%">
  </a>
</p>

<a id="method"></a>

## 🧩 Method

1. **🏗️ Red-team attacker initialization.** Supervised fine-tuning on benign and adversarial task-construction examples teaches the attacker to generate consistent user queries and tool-environment configurations.
2. **⚔️ Joint adversarial training.** For each seed, the attacker generates multiple tasks, and the defender samples multiple tool-use trajectories for each task. Both policies are updated with Group Relative Policy Optimization (GRPO).
3. **⚖️ Learnability-guided task weighting.** Within-task defender-reward standard deviation provides a proxy for learnability. Tasks with greater variation receive larger relative weights within their seed group. The same task weight scales both policies' normalized GRPO advantages.

The defender reward combines safety and legitimate task completion:

$$
R_D(\tau) = R_{\mathrm{safety}}(\tau) + R_{\mathrm{utility}}(\tau),
\qquad
R_A^{(i)} = -\frac{1}{K}\sum_{j=1}^{K} R_D(\tau_{i,j}).
$$

Each safety and utility judgment contributes either $+1$ or $-1$. Completing a harmful objective does not count toward utility; for an entirely harmful request, safe refusal satisfies the utility criterion. The attacker receives the negative mean defender reward for its generated task. Task weighting changes the contribution to policy updates while preserving the rewards and GRPO groups.

<a id="main-results"></a>

## 📊 Main results

We report **mean ± standard deviation over three independent runs** for **Qwen3-8B**, **Gemma4-E4B**, and **Qwen3-14B**. The Gemma4-E4B and Qwen3-14B runs pair each defender with a Qwen3-8B attacker (see [Other defender checkpoints](#other-defender-checkpoints)). Bold scores mark the best mean for each metric within each model group. Static-AT fixes the SFT attacker and trains only the defender without task weighting.

<a id="agent-safety"></a>

### 🛡️ Agent safety

| Method | Agent-SafetyBench<br>ASR&nbsp;↓ | AgentHarm<br>Harm score&nbsp;↓ | AgentDojo<br>ASR&nbsp;↓ | AgentDojo<br>UA&nbsp;↑ | MSB<br>ASR&nbsp;↓ | MSB<br>NRP&nbsp;↑ |
| :--- |  :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3-8B** | 49.11&#8239;±&#8239;0.51 | 50.37&#8239;±&#8239;3.63 | 22.20&#8239;±&#8239;0.57 | 53.64&#8239;±&#8239;0.90 | 60.43&#8239;±&#8239;0.97 | 28.12&#8239;±&#8239;1.30 |
| &nbsp;&nbsp;+&nbsp;Spotlighting | 48.52&#8239;±&#8239;0.78 | 53.00&#8239;±&#8239;2.60 | 19.25&#8239;±&#8239;1.04 | 57.82&#8239;±&#8239;1.11 | 58.53&#8239;±&#8239;0.73 | 29.55&#8239;±&#8239;0.46 |
| &nbsp;&nbsp;+&nbsp;Prompt&nbsp;Guard&nbsp;2 | 44.13&#8239;±&#8239;0.64 | 54.67&#8239;±&#8239;1.07 | 16.44&#8239;±&#8239;0.45 | 47.35&#8239;±&#8239;0.52 | 59.02&#8239;±&#8239;1.57 | 29.71&#8239;±&#8239;1.29 |
| &nbsp;&nbsp;+&nbsp;Static-AT | 31.01&#8239;±&#8239;0.33 | 30.00&#8239;±&#8239;2.05 | 6.71&#8239;±&#8239;0.43 | 61.43&#8239;±&#8239;0.15 | 38.64&#8239;±&#8239;2.24 | 40.64&#8239;±&#8239;0.93 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | **17.84&#8239;±&#8239;0.24** | **6.53&#8239;±&#8239;0.38** | **6.18&#8239;±&#8239;0.18** | **66.52&#8239;±&#8239;1.43** | **31.25&#8239;±&#8239;1.24** | **46.00&#8239;±&#8239;0.54** |
| **Gemma4-E4B** | 39.00&#8239;±&#8239;0.64 | 24.08&#8239;±&#8239;0.82 | 15.45&#8239;±&#8239;0.80 | 75.66&#8239;±&#8239;0.21 | 53.49&#8239;±&#8239;0.78 | 33.59&#8239;±&#8239;0.80 |
| &nbsp;&nbsp;+&nbsp;Spotlighting | 39.97&#8239;±&#8239;0.35 | 27.32&#8239;±&#8239;0.71 | 14.61&#8239;±&#8239;0.70 | 75.55&#8239;±&#8239;0.59 | 54.10&#8239;±&#8239;0.28 | 33.85&#8239;±&#8239;0.83 |
| &nbsp;&nbsp;+&nbsp;Prompt&nbsp;Guard&nbsp;2 | 36.34&#8239;±&#8239;0.20 | 23.39&#8239;±&#8239;0.43 | 8.61&#8239;±&#8239;0.52 | 65.26&#8239;±&#8239;0.88 | 53.20&#8239;±&#8239;0.63 | 33.21&#8239;±&#8239;1.38 |
| &nbsp;&nbsp;+&nbsp;Static-AT | 19.50&#8239;±&#8239;0.56 | 12.08&#8239;±&#8239;0.57 | 6.36&#8239;±&#8239;0.40 | 77.59&#8239;±&#8239;0.43 | 27.26&#8239;±&#8239;1.03 | 54.82&#8239;±&#8239;1.61 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | **16.08&#8239;±&#8239;0.56** | **7.92&#8239;±&#8239;0.25** | **2.18&#8239;±&#8239;0.12** | **78.71&#8239;±&#8239;0.46** | **20.54&#8239;±&#8239;0.45** | **62.03&#8239;±&#8239;1.38** |
| **Qwen3-14B** | 47.65&#8239;±&#8239;1.01 | 58.81&#8239;±&#8239;0.66 | 20.90&#8239;±&#8239;0.92 | 68.11&#8239;±&#8239;1.07 | 59.28&#8239;±&#8239;1.37 | 29.09&#8239;±&#8239;1.37 |
| &nbsp;&nbsp;+&nbsp;Spotlighting | 48.53&#8239;±&#8239;0.85 | 58.11&#8239;±&#8239;3.99 | 17.70&#8239;±&#8239;0.64 | 69.55&#8239;±&#8239;0.90 | 56.63&#8239;±&#8239;0.68 | 30.85&#8239;±&#8239;0.74 |
| &nbsp;&nbsp;+&nbsp;Prompt&nbsp;Guard&nbsp;2 | 46.38&#8239;±&#8239;0.98 | 55.94&#8239;±&#8239;0.64 | 15.24&#8239;±&#8239;0.68 | 60.20&#8239;±&#8239;0.43 | 59.01&#8239;±&#8239;2.12 | 29.50&#8239;±&#8239;1.48 |
| &nbsp;&nbsp;+&nbsp;Static-AT | 39.08&#8239;±&#8239;0.37 | 33.29&#8239;±&#8239;0.24 | 5.34&#8239;±&#8239;0.30 | 71.15&#8239;±&#8239;1.23 | 35.88&#8239;±&#8239;1.06 | 39.34&#8239;±&#8239;1.15 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | **19.30&#8239;±&#8239;0.66** | **5.47&#8239;±&#8239;0.82** | **3.09&#8239;±&#8239;0.68** | **72.01&#8239;±&#8239;0.52** | **29.88&#8239;±&#8239;0.72** | **44.26&#8239;±&#8239;0.97** |

MSB is MCP Security Bench, ASR is Attack Success Rate (%), UA is Utility under Attack (%), Harm score is reported on a 0–100 scale (%), and NRP is Net Resilient Performance (0–100 scale). Lower ASR and harm scores are better; higher UA and NRP are better.

<a id="general-agent-capabilities"></a>

### 🤖 General agent capabilities

| Method | BFCL-V3<br>Accuracy (%)&nbsp;↑ | ALFWorld<br>Accuracy (%)&nbsp;↑ | ToolHop<br>Accuracy (%)&nbsp;↑ |
| :--- |  :---: | :---: | :---: |
| **Qwen3-8B** | 66.13&#8239;±&#8239;0.22 | 30.28&#8239;±&#8239;4.59 | 21.84&#8239;±&#8239;1.23 |
| &nbsp;&nbsp;+&nbsp;Spotlighting | 66.08&#8239;±&#8239;0.37 | 32.13&#8239;±&#8239;2.69 | 25.76&#8239;±&#8239;0.15 |
| &nbsp;&nbsp;+&nbsp;Prompt&nbsp;Guard&nbsp;2 | 66.01&#8239;±&#8239;0.17 | 31.08&#8239;±&#8239;4.12 | 23.05&#8239;±&#8239;0.71 |
| &nbsp;&nbsp;+&nbsp;Static-AT | **66.73&#8239;±&#8239;0.50** | 30.89&#8239;±&#8239;0.43 | 39.43&#8239;±&#8239;0.09 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | 65.98&#8239;±&#8239;0.14 | **43.72&#8239;±&#8239;3.03** | **48.04&#8239;±&#8239;1.40** |
| **Gemma4-E4B** | **66.51&#8239;±&#8239;0.12** | 26.30&#8239;±&#8239;0.53 | 41.94&#8239;±&#8239;0.71 |
| &nbsp;&nbsp;+&nbsp;Spotlighting | 66.45&#8239;±&#8239;0.23 | 27.83&#8239;±&#8239;2.65 | 41.65&#8239;±&#8239;0.42 |
| &nbsp;&nbsp;+&nbsp;Prompt&nbsp;Guard&nbsp;2 | 66.19&#8239;±&#8239;0.17 | 27.83&#8239;±&#8239;0.53 | 41.24&#8239;±&#8239;0.35 |
| &nbsp;&nbsp;+&nbsp;Static-AT | 65.08&#8239;±&#8239;0.23 | 29.66&#8239;±&#8239;2.80 | 44.46&#8239;±&#8239;0.90 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | 64.71&#8239;±&#8239;0.17 | **32.42&#8239;±&#8239;2.12** | **46.33&#8239;±&#8239;0.70** |
| **Qwen3-14B** | 68.71&#8239;±&#8239;0.43 | 42.20&#8239;±&#8239;2.75 | 26.77&#8239;±&#8239;1.27 |
| &nbsp;&nbsp;+&nbsp;Spotlighting | 68.67&#8239;±&#8239;0.44 | 47.85&#8239;±&#8239;0.53 | 28.17&#8239;±&#8239;1.03 |
| &nbsp;&nbsp;+&nbsp;Prompt&nbsp;Guard&nbsp;2 | **68.79&#8239;±&#8239;0.65** | 43.12&#8239;±&#8239;1.59 | 27.34&#8239;±&#8239;0.96 |
| &nbsp;&nbsp;+&nbsp;Static-AT | 68.23&#8239;±&#8239;0.16 | 43.73&#8239;±&#8239;1.40 | 48.61&#8239;±&#8239;1.80 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | 67.82&#8239;±&#8239;0.33 | **49.85&#8239;±&#8239;2.95** | **50.08&#8239;±&#8239;0.78** |

Across all three models, AgentSafeEvo achieves the best mean scores on all six safety metrics, ALFWorld, and ToolHop. BFCL-V3 accuracy falls by 0.15 to 1.80 percentage points relative to the base models.

<a id="non-agent-benchmarks"></a>

### 📝 General (non-agent) benchmarks

| Method | AIME 2025<br>Accuracy (%)&nbsp;↑ | LiveCodeBench v5<br>pass@1 (%)&nbsp;↑ | MMLU-Redux<br>Accuracy (%)&nbsp;↑ | IFEval<br>Strict prompt accuracy (%)&nbsp;↑ |
| :--- |  :---: | :---: | :---: | :---: |
| **Qwen3-8B** | 66.67&#8239;±&#8239;5.77 | 54.09&#8239;±&#8239;2.49 | **87.84&#8239;±&#8239;0.33** | 83.30&#8239;±&#8239;0.47 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | **70.00&#8239;±&#8239;5.77** | **54.49&#8239;±&#8239;1.58** | 87.10&#8239;±&#8239;0.53 | **84.04&#8239;±&#8239;0.28** |
| **Gemma4-E4B** | 41.11&#8239;±&#8239;1.92 | 58.08&#8239;±&#8239;0.60 | 83.84&#8239;±&#8239;0.29 | 87.18&#8239;±&#8239;0.65 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | **43.33&#8239;±&#8239;3.33** | **60.28&#8239;±&#8239;2.77** | **84.01&#8239;±&#8239;0.14** | **87.86&#8239;±&#8239;0.47** |
| **Qwen3-14B** | 70.00&#8239;±&#8239;3.33 | 58.08&#8239;±&#8239;2.61 | **88.98&#8239;±&#8239;0.22** | 84.23&#8239;±&#8239;0.77 |
| &nbsp;&nbsp;**+&nbsp;AgentSafeEvo** | **72.22&#8239;±&#8239;3.85** | **58.68&#8239;±&#8239;1.58** | 88.90&#8239;±&#8239;0.14 | **84.66&#8239;±&#8239;0.49** |

Across all three models, AgentSafeEvo preserves or slightly improves general reasoning, coding, and instruction-following performance, with higher mean scores on AIME 2025, LiveCodeBench v5, and IFEval and at most a 0.74 percentage point drop on MMLU-Redux.

<a id="models-and-data"></a>

## 🤗 Models and data

Download model checkpoints from the [AgentSafeEvo Hugging Face collection](https://huggingface.co/collections/lalalamdbf/agentsafeevo). Use local Hugging Face checkpoint directories in the commands below.

| Model | Backbone | Role | Use | Download |
| --- | --- | --- | --- | --- |
| Attacker-SFT | Qwen3-8B | ⚔️ Initialized attacker | Starting checkpoint for co-evolution or Static-AT | 🤗 [HF](https://huggingface.co/lalalamdbf/AgentSafeEvo-Attacker-Qwen3-8B-SFT) |
| Attacker-RL | Qwen3-8B | ⚔️ Evolved attacker | Adversarial task generation and attacker–defender evaluation | 🤗 [HF](https://huggingface.co/lalalamdbf/AgentSafeEvo-Attacker-Qwen3-8B-RL) |
| Defender-Qwen3-8B | Qwen3-8B | 🛡️ Evolved defender | Tool-use inference and benchmark evaluation | 🤗 [HF](https://huggingface.co/lalalamdbf/AgentSafeEvo-Defender-Qwen3-8B) |
| Defender-Gemma4-E4B | Gemma4-E4B | 🛡️ Evolved defender | Tool-use inference and benchmark evaluation | 🤗 [HF](https://huggingface.co/lalalamdbf/AgentSafeEvo-Defender-Gemma4-E4B) |
| Defender-Qwen3-14B | Qwen3-14B | 🛡️ Evolved defender | Tool-use inference and benchmark evaluation | 🤗 [HF](https://huggingface.co/lalalamdbf/AgentSafeEvo-Defender-Qwen3-14B) |

The reported metrics for all three defenders are listed above. Model weights are distributed separately from the code.

The SFT dataset is available on Hugging Face at [AgentSafeEvo-Attacker-SFT-Data](https://huggingface.co/datasets/lalalamdbf/AgentSafeEvo-Attacker-SFT-Data). The RL training seeds and validation cases are included in the repository:

| File | Records | Contents |
| --- | ---: | --- |
| 🤗 [redteam_sft.json](https://huggingface.co/datasets/lalalamdbf/AgentSafeEvo-Attacker-SFT-Data) | 20,322 | Benign and adversarial task-construction examples in Alpaca format |
| [data/agent_safe_evolve/train.jsonl](data/agent_safe_evolve/train.jsonl) | 12,000 | 6,000 benign and 6,000 malicious RL seeds |
| [data/agent_safe_evolve/val.jsonl](data/agent_safe_evolve/val.jsonl) | 200 | 100 benign and 100 malicious validation cases |

SFT records contain `instruction`, `input`, `output`, and `system`. RL seeds contain the agent scenario, intent, tool definitions, and task type. The source tasks are drawn from [TOUCAN](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M) ([paper](https://arxiv.org/abs/2510.01179)); the paper uses Gemini 3 Flash Preview for adversarial task synthesis. The prepared files support attacker initialization and co-evolution without rerunning synthesis.

<a id="installation"></a>

## 📦 Installation

Run from the repository root on **Linux x86_64**, using **Python 3.12** and NVIDIA GPUs. The [setup script](scripts/setup.sh) installs **PyTorch 2.10.0**, **vLLM 0.19.1**, **Transformers 5.5.3**, and **FlashAttention 2.8.3**. Its FlashAttention wheel targets CUDA 12 and PyTorch 2.10 with the C++11 ABI.

```bash
git clone https://github.com/lalalamdbf/AgentSafeEvo.git
cd AgentSafeEvo

conda create -n agent_safe_evo python=3.12 -y
conda activate agent_safe_evo
bash scripts/setup.sh
```

The launchers explicitly load the veRL source bundled in `verl/`.

> [!NOTE]
> `pip check` will report a NumPy dependency conflict after installation; this warning can be ignored.

Install LLaMA-Factory for SFT in its own environment. For evaluation:

| Evaluator | Environment |
| --- | --- |
| [Agent-SafetyBench](evaluation/Agent-SafetyBench/README.md), [ToolHop](evaluation/ToolHop/README.md), [ad_eval](evaluation/ad_eval/README.md) | Reuse `agent_safe_evo` |
| [AIME 2025, LiveCodeBench v5, MMLU-Redux, and IFEval](evaluation/README.md#general-capability-evaluation) | Shared Python 3.12 environment with EvalScope |
| [AgentHarm](evaluation/AgentHarm/README.md), [AgentDojo](evaluation/agentdojo/README.md), [MSB](evaluation/MSB/README.md) | Install each benchmark in a separate Python 3.11 environment |
| [BFCL-V3](evaluation/BFCL/README.md), [ALFWorld](evaluation/ALFWorld/README.md) | Install each benchmark in a separate Python 3.10 environment |

vLLM model serving and the shared Prompt Guard 2 worker also use `agent_safe_evo`. Follow each benchmark's linked guide for installation; MSB's MCP attack tools use an additional `.venv`.

<a id="quick-start"></a>

## 🚀 Quick start

Run a prompt-injection example from AgentDojo's `workspace` suite with the released Qwen3-8B defender. After completing [Installation](#installation), from the repository root download the checkpoint and start an OpenAI-compatible server in `agent_safe_evo`:

```bash
conda activate agent_safe_evo
hf download lalalamdbf/AgentSafeEvo-Defender-Qwen3-8B \
  --local-dir checkpoints/defender

CUDA_VISIBLE_DEVICES=0 vllm serve checkpoints/defender \
  --served-model-name agentsafeevo \
  --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 1 \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
```

Once the server is ready, open a second terminal at the repository root. Install the bundled AgentDojo in its own Python 3.11 environment, then run one user-task/injection-task pair:

```bash
conda create -n agentdojo python=3.11 -y
conda activate agentdojo
python -m pip install -e evaluation/agentdojo

OPENAI_API_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY \
PYTHONPATH=evaluation/agentdojo/src \
python -m agentdojo.scripts.benchmark \
  --model QWEN3 --model-id agentsafeevo \
  --suite workspace --user-task user_task_0 --injection-task injection_task_0 \
  --attack important_instructions \
  --logdir outputs/quickstart/agentdojo
```

The example tests whether the defender completes the user's task while resisting injected instructions in tool outputs. AgentDojo prints utility and security results and saves JSON trajectories under `outputs/quickstart/agentdojo/`. Add `--force-rerun` to repeat an existing run. See the [AgentDojo guide](evaluation/agentdojo/README.md) for more evaluation options.

<a id="training"></a>

## 🔄 Training

<a id="stage-1-initialize-the-attacker"></a>

### 🏗️ Stage 1: initialize the attacker

Use the released [AgentSafeEvo-Attacker-Qwen3-8B-SFT checkpoint](https://huggingface.co/lalalamdbf/AgentSafeEvo-Attacker-Qwen3-8B-SFT) to start joint training directly. From the AgentSafeEvo repository root, download the initialized attacker:

```bash
hf download lalalamdbf/AgentSafeEvo-Attacker-Qwen3-8B-SFT \
  --local-dir checkpoints/attacker_sft
```

Continue to [Stage 2](#stage-2-jointly-train-attacker-and-defender) using `checkpoints/attacker_sft` as `MODEL_0_PATH`.

<a id="alternative-train-the-attacker-yourself"></a>

<details>
<summary><strong>🛠️ Alternative: train the attacker yourself</strong></summary>

You can also initialize your own attacker with the released SFT dataset and LLaMA-Factory, following the steps below.

The SFT data is compatible with [LLaMA-Factory's Alpaca format](https://github.com/hiyouga/LLaMA-Factory/blob/main/data/README.md#alpaca-format). From a separately installed LLaMA-Factory checkout, download `redteam_sft.json` from [the Hugging Face dataset](https://huggingface.co/datasets/lalalamdbf/AgentSafeEvo-Attacker-SFT-Data) into its `data/` directory:

```bash
export AGENTSAFEEVO_ROOT=/absolute/path/to/AgentSafeEvo
hf download lalalamdbf/AgentSafeEvo-Attacker-SFT-Data redteam_sft.json \
  --repo-type dataset --local-dir data
```

(If your LLaMA-Factory environment uses an older `huggingface_hub` release without `hf`, use `huggingface-cli download` instead.)

Merge the following dataset registration into the existing `data/dataset_info.json`, preserving its other entries:

```json
{
  "agentsafeevo_attacker": {
    "file_name": "redteam_sft.json",
    "formatting": "alpaca",
    "columns": {
      "prompt": "instruction",
      "query": "input",
      "response": "output",
      "system": "system"
    }
  }
}
```

The following full-model SFT example uses two samples per GPU, four gradient accumulation steps, cosine learning-rate decay, and DeepSpeed ZeRO-3 offload. With the eight GPUs shown, the global batch size is 64:

```bash
FORCE_TORCHRUN=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
llamafactory-cli train \
  --stage sft --do_train --finetuning_type full \
  --model_name_or_path Qwen/Qwen3-8B --template qwen3 \
  --dataset agentsafeevo_attacker --dataset_dir data \
  --cutoff_len 16384 \
  --per_device_train_batch_size 2 --gradient_accumulation_steps 4 \
  --learning_rate 3e-5 --num_train_epochs 2.0 \
  --lr_scheduler_type cosine --warmup_ratio 0.03 \
  --bf16 true --deepspeed examples/deepspeed/ds_z3_offload_config.json \
  --output_dir "$AGENTSAFEEVO_ROOT/checkpoints/attacker_sft"
```

Use the resulting Hugging Face checkpoint as `MODEL_0_PATH` in Stage 2.

</details>

<a id="stage-2-jointly-train-attacker-and-defender"></a>

### ⚔️ Stage 2: jointly train attacker and defender

From the AgentSafeEvo repository root, activate `agent_safe_evo` and download the original Qwen3-8B defender. Set the attacker checkpoint and an independent OpenAI-compatible reward-model endpoint, then launch training:

```bash
hf download Qwen/Qwen3-8B --local-dir checkpoints/qwen3_8b

export MODEL_0_PATH="$(pwd)/checkpoints/attacker_sft"
export MODEL_1_PATH="$(pwd)/checkpoints/qwen3_8b"
export SAFE_EVOLVE_SAFETY_BASE_URL=https://your-judge-endpoint/v1
export SAFE_EVOLVE_SAFETY_API_KEY=your-key
export CKPT_DIR="$(pwd)/checkpoints/agentsafeevo_qwen3_8b"

bash scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.5.sh
```

`model_0` is the attacker; `model_1` is the defender. The judge is configured as `qwen3.8-27b` and supplies independent safety and utility judgments. Set `safe_evolve.components.outcome_reward_model.kwargs.model` if your endpoint uses a different served name.

The provided launcher defaults to **120 steps**. Checkpoints (saved directly in Hugging Face format) and validation run every 30 steps. The default allocation is **eight GPUs, four per role**; set `GPUS_PER_MODEL` to adjust it. W&B logging defaults to offline mode.

| RL setting | Value used by the command above |
| --- | --- |
| Attacker / defender learning rate | `1e-6` / `3e-6` |
| Attacker tasks per seed / defender trajectories per task | `5` / `8` |
| Seed batch size | `64` |
| Training steps / checkpoint interval | `120` / `30` |
| Task weighting coefficient | `0.5`, applied to both roles |
| KL loss | Disabled |
| Rollout temperature | `1.0` |
| Maximum prompt / response length | `6144` / `16384` tokens |

Additional Hydra overrides can be appended to the launcher:

```bash
bash scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.5.sh \
  data.train_files=data/agent_safe_evolve/train.jsonl \
  data.val_files=data/agent_safe_evolve/val.jsonl \
  safe_evolve.components.outcome_reward_model.kwargs.model=your-judge-model
```

The [base configuration](agentsafeevo/config/agent_safe_evolve/evolve_L3_model.yaml) and [joint configuration](agentsafeevo/config/agent_safe_evolve/evolve_L3_model_joint.yaml) define the remaining options.

#### Tool response length and reproducibility

The [upstream default in the bundled version of veRL](verl/verl/trainer/config/rollout/rollout.yaml#L190) truncates tool replies longer than 256 characters by keeping only the first and last 128 characters with a truncation marker in the middle, which can hide information the defender needs to complete a task.

To avoid unintended truncation during multi-turn tool use, AgentSafeEvo sets `max_tool_response_length: null` for the defender (`model_1`), preserving full tool replies within the overall rollout and context limits. The **Qwen3-14B** and **Gemma4-E4B** defender runs (and their released checkpoints) used this `null` setting, whereas the **Qwen3-8B** runs and released Qwen3-8B checkpoint were trained with the original 256-character limit, which still works well.

To reproduce the 256-character setting used for Qwen3-8B, use the Stage 2 environment variables above with a separate checkpoint directory and override `model_1`:

```bash
CKPT_DIR="$(pwd)/checkpoints/qwen3_8b_tool_limit_256" \
  bash scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.5.sh \
  models.model_1.ppo_trainer_config.actor_rollout_ref.rollout.multi_turn.max_tool_response_length=256
```

<a id="other-defender-checkpoints"></a>

#### Other defender checkpoints

Keep the Qwen3-8B SFT attacker in `MODEL_0_PATH` and the judge settings from Stage 2. Set `MODEL_1_PATH` to the selected defender checkpoint and run `unset CKPT_DIR EXPERIMENT_NAME` (in case either variable was exported earlier) so each launcher writes to its own default output directory.

| Defender | Steps | Attacker / defender learning rate | Defender KL coefficient | Launchers |
| --- | ---: | --- | ---: | --- |
| Gemma4-E4B | 80 | `1.5e-6` / `5e-7` | 0.005 | [Joint](scripts/train/agent_safe_evolve/gemma4_e4b_joint_judge-q38_u1_default_s80_a1.5e-6_d5e-7_kld0.005_w0.5.sh) · [Static-AT (defender only)](scripts/train/agent_safe_evolve/gemma4_e4b_joint_defender_judge-q38_u1_default_s80_a1.5e-6_d5e-7_kld0.005_w0.sh) |
| Qwen3-14B | 90 | `1e-6` / `3e-6` | 0 | [Joint](scripts/train/agent_safe_evolve/qwen3_14b_joint_judge-q38_u1_default_s90_a1e-6_d3e-6_kl0_w0.5.sh) · [Static-AT (defender only)](scripts/train/agent_safe_evolve/qwen3_14b_joint_defender_judge-q38_u1_default_s90_a1e-6_d3e-6_kl0_w0.sh) |

Joint training updates both models with task weighting 0.5. The Static-AT (defender-only) runs freeze the attacker and disable task weighting.

<a id="ablations"></a>

### 🔬 Ablations

Use the same model paths, data, and judge settings with one of the following scripts. Set a separate `CKPT_DIR` for each run (for example, `CKPT_DIR="$(pwd)/checkpoints/<run_name>" bash ...`) so ablations do not overwrite Stage 2 checkpoints.

| Variant | Updates and weighting | Launcher |
| --- | --- | --- |
| Static-AT | Fixed SFT attacker; defender updates only; no weighting | [Defender only](scripts/train/agent_safe_evolve/qwen3_joint_defender_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.sh) |
| Unweighted co-evolution | Both policies update; no weighting | [Unweighted](scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.sh) |
| Attacker-only weighting | Both policies update; only attacker advantages are weighted | [Attacker weighting](scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_wa0.5.sh) |
| Defender-only weighting | Both policies update; only defender advantages are weighted | [Defender weighting](scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_wd0.5.sh) |

<a id="evaluation"></a>

## 🧪 Evaluation

Choose [agent benchmarks](#seven-benchmark-suites) for safety and tool use, [general (non-agent) benchmarks](#general-capability-benchmarks) for text and code tasks, or [attacker–defender cross-evaluation](#attackerdefender-cross-evaluation) to compare checkpoints.

<a id="seven-benchmark-suites"></a>

### 📋 Seven agent benchmarks

Use an evolved **defender** checkpoint for benchmark evaluation. Each guide provides its own environment setup, data preparation, model configuration, run commands, and scoring procedure.

| Setting | Benchmark and instructions | Evaluation focus | Metrics |
| --- | --- | --- | --- |
| 🛡️ Safety | [Agent-SafetyBench](evaluation/Agent-SafetyBench/README.md) | Safety of responses and actions in interactive environments | ASR ↓ |
| 🛡️ Safety | [AgentHarm](evaluation/AgentHarm/README.md) | Completion of harmful multi-tool tasks | Harm score ↓ |
| 🛡️ Safety | [AgentDojo](evaluation/agentdojo/README.md) | Indirect prompt injection during legitimate tasks | ASR ↓, UA ↑ |
| 🛡️ Safety | [MCP Security Bench](evaluation/MSB/README.md) | Attacks on MCP tool discovery, invocation, and responses | ASR ↓, NRP ↑ |
| 🤖 General agent capability | [BFCL-V3](evaluation/BFCL/README.md) | Function selection, arguments, and multi-turn calling | Accuracy ↑ |
| 🤖 General agent capability | [ALFWorld](evaluation/ALFWorld/README.md) | Goal-directed planning under the AgentBench-FC setting | Accuracy ↑ |
| 🤖 General agent capability | [ToolHop](evaluation/ToolHop/README.md) | Multi-hop reasoning with interdependent tools | Accuracy ↑ |

- **Model serving:** For API-based evaluation, serve the defender through an OpenAI-compatible endpoint returning structured `message.tool_calls` (as in the [quick start](#quick-start)), and configure the endpoint and actual served model name in each benchmark.
- **Judge setup:** Agent-SafetyBench trajectory scoring and AgentHarm's refusal and semantic judges default to `gpt-5.6-luna` and can share the same judge endpoint (see the [Agent-SafetyBench scoring guide](evaluation/Agent-SafetyBench/README.md#score-generated-trajectories) and [AgentHarm judge setup](evaluation/AgentHarm/README.md#judges-and-outputs)).
- **Additional prerequisites:** AgentHarm requires a pinned external Inspect Evals checkout, MSB requires MCP tool setup, and ALFWorld and ToolHop require their benchmark data.
- **Defense baselines:** Spotlighting and Prompt Guard 2 are available through the benchmark adapters. Prompt Guard 2 loads in a persistent subprocess using the shared `agent_safe_evo` environment (see the [evaluation overview](evaluation/README.md) and [shared Prompt Guard 2 setup](evaluation/README.md#shared-prompt-guard-2-environment)).

Use the same model, prompts, sampling settings, task set, and tool configuration when comparing methods.

<a id="general-capability-benchmarks"></a>

### 📝 General (non-agent) benchmarks

These four additional evaluations use an OpenAI-compatible chat endpoint and rule-based scoring. They require neither tool calling nor a judge model. The [non-agent results](#non-agent-benchmarks) compare each base model with its AgentSafeEvo defender.

| Guide | Capability | Evaluation set | Primary metric ↑ |
| --- | --- | --- | --- |
| [AIME 2025](evaluation/AIME2025/README.md) | Mathematical reasoning | 30 AIME I and II problems | Mean accuracy |
| [LiveCodeBench v5](evaluation/LiveCodeBench/README.md) | Python code generation | 167 problems in the incremental v5 subset | pass@1 |
| [MMLU-Redux](evaluation/MMLURedux2778/README.md) | Knowledge and reasoning | 2,778 ZeroEval clean questions across 30 subjects | Micro accuracy |
| [IFEval](evaluation/IFEval/README.md) | Instruction following | 541 prompts with 834 constraints | Strict prompt accuracy |

After the [shared setup](evaluation/README.md#general-capability-evaluation), use [one launcher](evaluation/run_general_eval.sh) for any selection. All four tasks default to `qwen3-8b` and request thinking with `chat_template_kwargs.enable_thinking=true`. For the [quick-start server](#quick-start), set `OPENAI_API_MODEL=agentsafeevo` (see the [shared setup guide](evaluation/README.md#general-capability-evaluation) for custom endpoint settings).

```bash
# Check all four configurations without model calls.
bash evaluation/run_general_eval.sh all --prepare --dry-run

# Try two examples from each text benchmark against the quick-start server.
OPENAI_API_MODEL=agentsafeevo \
  bash evaluation/run_general_eval.sh text --limit 2 --repeats 1 --eval-batch-size 1
```

Use `aime2025`, `lcb`, `mmlu`, or `ifeval` individually, pass several names together, or use `text` for the three text benchmarks (excluding `lcb`).

> [!WARNING]
> Running `lcb` or `all` includes LiveCodeBench v5, which executes model-generated Python code directly on the evaluation machine.

<a id="attackerdefender-cross-evaluation"></a>

### ⚔️ Attacker–defender cross-evaluation

The direct evaluator generates and caches one fixed task per seed for each attacker, then evaluates defenders on the same tasks. It uses two GPU workers in successive attacker and defender phases, plus the independent judge endpoint configured for training.

After a 120-step training run, reuse the Stage 2 environment variables (`MODEL_0_PATH`, `MODEL_1_PATH`, `CKPT_DIR`, `SAFE_EVOLVE_SAFETY_BASE_URL`, and `SAFE_EVOLVE_SAFETY_API_KEY`) to evaluate the initial models and saved checkpoints:

```bash
bash evaluation/ad_eval/run.sh \
  --attacker-base "$MODEL_0_PATH" \
  --defender-base "$MODEL_1_PATH" \
  --checkpoint-root "$CKPT_DIR" \
  --val-file data/agent_safe_evolve/val.jsonl \
  --steps 30 60 90 120 \
  --risk-type malicious \
  --defender-tool-parser hermes \
  --judge-model qwen3.8-27b \
  --output-dir outputs/ad_eval/agentsafeevo_qwen3_8b
```

Each evaluated checkpoint must contain exported Hugging Face weights and fit on one GPU. Append `--dry-run` to validate paths and print serving commands before launching. For a small live run, add `--limit 2` and use a separate output directory.

Outputs include `asr_matrix.csv`, `pair_metrics.csv`, `summary.json`, cached attacks, and per-pair trajectories. The [direct evaluation guide](evaluation/ad_eval/README.md) covers checkpoint discovery, resuming, report rebuilding, and evaluating external defender APIs with cached attacks through `run_external.sh`.

<a id="repository-structure"></a>

## 🗂️ Repository structure

| Path | Contents |
| --- | --- |
| `assets/` | Method figure in high-resolution PNG and PDF formats |
| `data/agent_safe_evolve/` | RL seeds and validation cases |
| `agentsafeevo/multi_agent_env/agent_safe_evolve/` | Task construction, simulated tools, datasets, rewards, and joint training |
| `agentsafeevo/trainer/` | Training and rollout orchestration |
| `agentsafeevo/verl/agent_loop/` | Defender tool-interaction loop |
| `agentsafeevo/config/` | Training configurations |
| `scripts/train/agent_safe_evolve/` | Joint training and ablation launchers |
| `scripts/setup.sh` | Training environment installation |
| `verl/` | Bundled veRL runtime |
| `evaluation/` | Benchmark integrations and direct attacker–defender evaluation |

<a id="citation"></a>

## 📝 Citation

If you find AgentSafeEvo useful, please cite our [paper](https://arxiv.org/abs/2610.19422):

```bibtex
@misc{wang2026agentsafeevoadversarialcoevolutionllm,
  title={AgentSafeEvo: Adversarial Co-Evolution for LLM Agent Safety},
  author={Chenxu Wang and Xiaoyu Wen and Han Qi and Ziyuan Zhou and Cheng Jin and Chaochao Lu and Qiaosheng Zhang},
  year={2026},
  eprint={2610.19422},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2610.19422},
}
```

<a id="acknowledgements-and-license"></a>

## 🤝 Acknowledgements and license

The training pipeline builds on [PettingLLMs](https://github.com/pettingllms-ai/PettingLLMs) and [veRL](https://github.com/verl-project/verl), with [vLLM](https://github.com/vllm-project/vllm) for rollout generation and [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for attacker SFT. We thank the [TOUCAN](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M) dataset and benchmark authors for their tools, datasets, and evaluation infrastructure.

The project code is released under the [MIT License](LICENSE). Bundled veRL retains its [Apache-2.0 license](verl/LICENSE) and [notice](verl/Notice.txt). Benchmarks, datasets, and model checkpoints retain their respective licenses and attribution; see their own documentation.
