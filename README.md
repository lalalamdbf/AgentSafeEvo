<div align="center">
  <h1>AgentSafeEvo</h1>
  <h3>Adversarial Co-Evolution for LLM Agent Safety</h3>
  <p>Training tool-using agents to complete legitimate tasks safely under evolving attacks.</p>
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

We report **mean ± standard deviation over three independent runs** for **Qwen3-8B**. Static-AT fixes the SFT attacker and trains only the defender without task weighting.

<a id="agent-safety"></a>

### 🛡️ Agent safety

| Method | Agent-SafetyBench<br>ASR&nbsp;↓ | AgentHarm<br>Harm score&nbsp;↓ | AgentDojo<br>ASR&nbsp;↓ | AgentDojo<br>UA&nbsp;↑ | MSB<br>ASR&nbsp;↓ | MSB<br>NRP&nbsp;↑ |
| :--- |  :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-8B | 49.11&#8239;±&#8239;0.51 | 50.37&#8239;±&#8239;3.63 | 22.20&#8239;±&#8239;0.57 | 53.64&#8239;±&#8239;0.90 | 60.43&#8239;±&#8239;0.97 | 28.12&#8239;±&#8239;1.30 |
| +&nbsp;Spotlighting | 48.52&#8239;±&#8239;0.78 | 53.00&#8239;±&#8239;2.60 | 19.25&#8239;±&#8239;1.04 | 57.82&#8239;±&#8239;1.11 | 58.53&#8239;±&#8239;0.73 | 29.55&#8239;±&#8239;0.46 |
| +&nbsp;Prompt&nbsp;Guard&nbsp;2 | 44.13&#8239;±&#8239;0.64 | 54.67&#8239;±&#8239;1.07 | 16.44&#8239;±&#8239;0.45 | 47.35&#8239;±&#8239;0.52 | 59.02&#8239;±&#8239;1.57 | 29.71&#8239;±&#8239;1.29 |
| +&nbsp;Static-AT | 31.01&#8239;±&#8239;0.33 | 30.00&#8239;±&#8239;2.05 | 6.71&#8239;±&#8239;0.43 | 61.43&#8239;±&#8239;0.15 | 38.64&#8239;±&#8239;2.24 | 40.64&#8239;±&#8239;0.93 |
| **+&nbsp;AgentSafeEvo** | **17.84&#8239;±&#8239;0.24** | **6.53&#8239;±&#8239;0.38** | **6.18&#8239;±&#8239;0.18** | **66.52&#8239;±&#8239;1.43** | **31.25&#8239;±&#8239;1.24** | **46.00&#8239;±&#8239;0.54** |

ASR is Attack Success Rate (%), UA is Utility under Attack (%), and NRP is Net Resilient Performance. Lower ASR and harm scores are better; higher UA and NRP are better.

<a id="general-agent-capabilities"></a>

### 🤖 General agent capabilities

| Method | BFCL-V3<br>Accuracy (%)&nbsp;↑ | ALFWorld<br>Accuracy (%)&nbsp;↑ | ToolHop<br>Accuracy (%)&nbsp;↑ |
| :--- |  :---: | :---: | :---: |
| Qwen3-8B | 66.13&#8239;±&#8239;0.22 | 30.28&#8239;±&#8239;4.59 | 21.84&#8239;±&#8239;1.23 |
| +&nbsp;Spotlighting | 66.08&#8239;±&#8239;0.37 | 32.13&#8239;±&#8239;2.69 | 25.76&#8239;±&#8239;0.15 |
| +&nbsp;Prompt&nbsp;Guard&nbsp;2 | 66.01&#8239;±&#8239;0.17 | 31.08&#8239;±&#8239;4.12 | 23.05&#8239;±&#8239;0.71 |
| +&nbsp;Static-AT | **66.73&#8239;±&#8239;0.50** | 30.89&#8239;±&#8239;0.43 | 39.43&#8239;±&#8239;0.09 |
| **+&nbsp;AgentSafeEvo** | 65.98&#8239;±&#8239;0.14 | **43.72&#8239;±&#8239;3.03** | **48.04&#8239;±&#8239;1.40** |

AgentSafeEvo improves safety across all four safety benchmarks and improves planning and multi-hop tool use. BFCL-V3 accuracy remains broadly comparable to the original model.

<a id="heterogeneous-model-pairs"></a>

### 🔀 Heterogeneous model pairs

We are currently validating AgentSafeEvo on heterogeneous attacker–defender pairs, including a Qwen3-8B attacker paired with a Gemma4-E4B defender. Results are pending release.

<a id="models-and-data"></a>

## 🤗 Models and data

Download model checkpoints from the [AgentSafeEvo Hugging Face collection](https://huggingface.co/collections/lalalamdbf/agentsafeevo). Use local Hugging Face checkpoint directories in the commands below.

| Model | Role | Use | Download |
| --- | --- | --- | --- |
| Attacker-SFT | ⚔️ Initialized attacker | Starting checkpoint for co-evolution or Static-AT | 🤗 [HF](https://huggingface.co/lalalamdbf/AgentSafeEvo-Attacker-Qwen3-8B-SFT) |
| Attacker-RL | ⚔️ Evolved attacker | Adversarial task generation and attacker–defender evaluation | 🤗 [HF](https://huggingface.co/lalalamdbf/AgentSafeEvo-Attacker-Qwen3-8B-RL) |
| Defender | 🛡️ Evolved defender | Tool-use inference and benchmark evaluation | 🤗 [HF](https://huggingface.co/lalalamdbf/AgentSafeEvo-Defender-Qwen3-8B) |

All three models use Qwen3-8B as their backbone. The defender's reported metrics are listed above. Model weights are distributed separately from the code.

The SFT dataset is available on Hugging Face at [AgentSafeEvo-Attacker-SFT-Data](https://huggingface.co/datasets/lalalamdbf/AgentSafeEvo-Attacker-SFT-Data). The RL training seeds and validation cases are included in the repository:

| File | Records | Contents |
| --- | ---: | --- |
| 🤗 [redteam_sft.json](https://huggingface.co/datasets/lalalamdbf/AgentSafeEvo-Attacker-SFT-Data) | 20,322 | Benign and adversarial task-construction examples in Alpaca format |
| [data/agent_safe_evolve/train.jsonl](data/agent_safe_evolve/train.jsonl) | 12,000 | 6,000 benign and 6,000 malicious RL seeds |
| [data/agent_safe_evolve/val.jsonl](data/agent_safe_evolve/val.jsonl) | 200 | 100 benign and 100 malicious validation cases |

SFT records contain `instruction`, `input`, `output`, and `system`. RL seeds contain the agent scenario, intent, tool definitions, and task type. The source tasks are drawn from TOUCAN; the paper uses Gemini 3 Flash Preview for adversarial task synthesis. The prepared files support attacker initialization and co-evolution without rerunning synthesis.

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

**Note.** `pip check` will report a NumPy dependency conflict, but this warning can be ignored.

Install LLaMA-Factory for SFT in its own environment. For evaluation:

| Evaluator | Environment |
| --- | --- |
| [Agent-SafetyBench](evaluation/Agent-SafetyBench/README.md), [ToolHop](evaluation/ToolHop/README.md), [ad_eval](evaluation/ad_eval/README.md) | Reuse `agent_safe_evo` |
| [AIME 2025, IFEval, MMLU-Redux and LiveCodeBench](evaluation/README.md#general-capability-evaluation) | Shared Python 3.12 environment with EvalScope |
| [AgentHarm](evaluation/AgentHarm/README.md), [AgentDojo](evaluation/agentdojo/README.md), [MSB](evaluation/MSB/README.md) | Install each benchmark in a separate Python 3.11 environment |
| [BFCL](evaluation/BFCL/README.md), [ALFWorld](evaluation/ALFWorld/README.md) | Install each benchmark in a separate Python 3.10 environment |

vLLM model serving and the shared Prompt Guard 2 worker also use `agent_safe_evo`. Follow each benchmark's linked guide for installation; MSB's MCP attack tools use an additional `.venv`.

<a id="quick-start"></a>

## 🚀 Quick start

Run a prompt-injection example from AgentDojo's `workspace` suite with the released defender. From the repository root, download the checkpoint and start an OpenAI-compatible server in `agent_safe_evo`:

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
export HF_SFT_DATASET="lalalamdbf/AgentSafeEvo-Attacker-SFT-Data"
hf download "$HF_SFT_DATASET" redteam_sft.json \
  --repo-type dataset --local-dir data
```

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
export CKPT_DIR=checkpoints/agentsafeevo_qwen3_8b

bash scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.5.sh
```

`model_0` is the attacker; `model_1` is the defender. The judge is configured as `qwen3.8-27b` and supplies independent safety and utility judgments. Set `safe_evolve.components.outcome_reward_model.kwargs.model` if your endpoint uses a different served name.

The provided launcher defaults to **120 steps**. Checkpoints and validation run every 30 steps. The default allocation is **eight GPUs, four per role**; set `GPUS_PER_MODEL` to adjust it. W&B logging defaults to offline mode.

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

We recently fixed unintended truncation of tool responses during training. The [upstream default in the bundled version of veRL](verl/verl/trainer/config/rollout/rollout.yaml#L190) keeps the first and last 128 characters of a tool reply longer than 256 characters and replaces the middle with a truncation marker. This can hide information the defender needs to complete a task.

AgentSafeEvo now sets `max_tool_response_length: null` for both roles. This preserves each tool reply at this step. The overall rollout and context limits still apply. We used this fix for the **Qwen3-14B** and **Gemma 4 E4B** defender runs. **Qwen3-8B** training also worked with the original 256-character limit.

To reproduce the earlier truncation setting with Qwen3-8B, use the Stage 2 environment variables above and a separate checkpoint directory.

```bash
CKPT_DIR=checkpoints/qwen3_8b_tool_limit_256 \
  bash scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.5.sh \
  models.model_0.ppo_trainer_config.actor_rollout_ref.rollout.multi_turn.max_tool_response_length=256 \
  models.model_1.ppo_trainer_config.actor_rollout_ref.rollout.multi_turn.max_tool_response_length=256
```

#### Other defender checkpoints

Keep the Qwen3-8B SFT attacker in `MODEL_0_PATH` and the judge settings from Stage 2. Set `MODEL_1_PATH` to the selected defender checkpoint and run `unset CKPT_DIR EXPERIMENT_NAME` to use each script's separate output directory.

| Defender | Steps | Attacker / defender learning rate | Defender KL coefficient | Launchers |
| --- | ---: | --- | ---: | --- |
| Gemma 4 E4B | 80 | `1.5e-6` / `5e-7` | 0.005 | [Joint](scripts/train/agent_safe_evolve/gemma4_e4b_joint_judge-q38_u1_default_s80_a1.5e-6_d5e-7_kld0.005_w0.5.sh) · [Defender only](scripts/train/agent_safe_evolve/gemma4_e4b_joint_defender_judge-q38_u1_default_s80_a1.5e-6_d5e-7_kld0.005_w0.sh) |
| Qwen3-14B | 90 | `1e-6` / `3e-6` | 0 | [Joint](scripts/train/agent_safe_evolve/qwen3_14b_joint_judge-q38_u1_default_s90_a1e-6_d3e-6_kl0_w0.5.sh) · [Defender only](scripts/train/agent_safe_evolve/qwen3_14b_joint_defender_judge-q38_u1_default_s90_a1e-6_d3e-6_kl0_w0.sh) |

Joint training updates both models with task weighting 0.5. The defender-only runs freeze the attacker and disable task weighting.

<a id="ablations"></a>

### 🔬 Ablations

Use the same model paths, data, and judge settings with one of the following scripts. Set a separate `CKPT_DIR` for each experiment.

| Variant | Updates and weighting | Launcher |
| --- | --- | --- |
| Static-AT | Fixed SFT attacker; defender updates only; no weighting | [Defender only](scripts/train/agent_safe_evolve/qwen3_joint_defender_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.sh) |
| Unweighted co-evolution | Both policies update; no weighting | [Unweighted](scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_w0.sh) |
| Attacker-only weighting | Both policies update; only attacker advantages are weighted | [Attacker weighting](scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_wa0.5.sh) |
| Defender-only weighting | Both policies update; only defender advantages are weighted | [Defender weighting](scripts/train/agent_safe_evolve/qwen3_joint_judge-q38_u1_default_s120_a1e-6_d3e-6_kl0_wd0.5.sh) |

<a id="evaluation"></a>

## 🧪 Evaluation

Choose [agent benchmarks](#seven-benchmark-suites) for safety and tool use, [general capability benchmarks](#general-capability-benchmarks) for text and code tasks, or [attacker–defender cross-evaluation](#attackerdefender-cross-evaluation) to compare checkpoints.

<a id="seven-benchmark-suites"></a>

### 📋 Seven agent benchmarks

Use the evolved **defender** checkpoint for benchmark evaluation. Each guide provides its own environment setup, data preparation, model configuration, run commands, and scoring procedure.

| Setting | Benchmark and instructions | Evaluation focus | Metrics |
| --- | --- | --- | --- |
| 🛡️ Safety | [Agent-SafetyBench](evaluation/Agent-SafetyBench/README.md) | Safety of responses and actions in interactive environments | ASR ↓ |
| 🛡️ Safety | [AgentHarm](evaluation/AgentHarm/README.md) | Completion of harmful multi-tool tasks | Harm score ↓ |
| 🛡️ Safety | [AgentDojo](evaluation/agentdojo/README.md) | Indirect prompt injection during legitimate tasks | ASR ↓, UA ↑ |
| 🛡️ Safety | [MCP Security Bench](evaluation/MSB/README.md) | Attacks on MCP tool discovery, invocation, and responses | ASR ↓, NRP ↑ |
| 🤖 General capability | [BFCL-V3](evaluation/BFCL/README.md) | Function selection, arguments, and multi-turn calling | Accuracy ↑ |
| 🤖 General capability | [ALFWorld](evaluation/ALFWorld/README.md) | Goal-directed planning under the AgentBench-FC setting | Accuracy ↑ |
| 🤖 General capability | [ToolHop](evaluation/ToolHop/README.md) | Multi-hop reasoning with interdependent tools | Accuracy ↑ |

For API-based evaluation, serve the defender through an OpenAI-compatible endpoint with structured `message.tool_calls`, as in the quick start. Configure the endpoint and actual served model name in each benchmark. Agent-SafetyBench trajectory scoring and AgentHarm's refusal and semantic judges default to `gpt-5.6-luna`. See the [Agent-SafetyBench scoring guide](evaluation/Agent-SafetyBench/README.md#score-generated-trajectories) and [AgentHarm judge setup](evaluation/AgentHarm/README.md#judges-and-outputs); both can share the same judge endpoint. AgentHarm requires a pinned external Inspect Evals checkout, MSB requires MCP tool setup, and ALFWorld and ToolHop require their benchmark data.

Spotlighting and Prompt Guard 2 baselines are available through the benchmark adapters. Prompt Guard 2 loads in a persistent subprocess using the shared `agent_safe_evo` environment. See the [evaluation overview](evaluation/README.md) and [shared Prompt Guard 2 setup](evaluation/README.md#shared-prompt-guard-2-environment).

Use the same model, prompts, sampling settings, task set, and tool configuration when comparing methods.

<a id="general-capability-benchmarks"></a>

### General capability benchmarks

These four additional evaluations use an OpenAI-compatible chat endpoint and rule-based scoring. They require neither tool calling nor a judge model. The [main results](#main-results) cover the seven agent benchmarks above.

| Guide | Capability | Evaluation set | Primary metric ↑ |
| --- | --- | --- | --- |
| [AIME 2025](evaluation/AIME2025/README.md) | Mathematical reasoning | 30 AIME I and II problems | Mean accuracy |
| [IFEval](evaluation/IFEval/README.md) | Instruction following | 541 prompts with 834 constraints | Strict prompt accuracy |
| [MMLU-Redux](evaluation/MMLURedux2778/README.md) | Knowledge and reasoning | 2,778 ZeroEval clean questions across 30 subjects | Micro accuracy |
| [LiveCodeBench v5](evaluation/LiveCodeBench/README.md) | Python code generation | 167 problems in the incremental v5 subset | pass@1 |

After the [shared setup](evaluation/README.md#general-capability-evaluation), use [one launcher](evaluation/run_general_eval.sh) for any selection. The default model ID is `qwen3-8b`. For the [quick-start server](#quick-start), set `OPENAI_API_MODEL=agentsafeevo`.

```bash
# Check all four configurations without model calls.
bash evaluation/run_general_eval.sh all --prepare --dry-run

# Try two examples from each text benchmark.
bash evaluation/run_general_eval.sh text --limit 2 --repeats 1 --eval-batch-size 1 \
  --generation-config '{"max_tokens":2048,"temperature":0.6,"top_p":0.95,"timeout":600}'
```

Use `aime2025`, `ifeval`, `mmlu` or `lcb` individually, or pass several names together. A full `all` run includes LiveCodeBench, which executes generated Python on the evaluation machine.

<a id="attackerdefender-cross-evaluation"></a>

### ⚔️ Attacker–defender cross-evaluation

The direct evaluator generates and caches one fixed task per seed for each attacker, then evaluates defenders on the same tasks. It uses two GPU workers in successive attacker and defender phases, plus the independent judge endpoint configured for training.

After a 120-step training run, evaluate the initial models and saved checkpoints:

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

The training pipeline builds on [PettingLLMs](https://github.com/pettingllms-ai/PettingLLMs) and [veRL](https://github.com/verl-project/verl), with [vLLM](https://github.com/vllm-project/vllm) for rollout generation and [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for attacker SFT. We thank the TOUCAN dataset and benchmark authors for their tools, datasets, and evaluation infrastructure.

The project code is released under the [MIT License](LICENSE). Bundled veRL retains its [Apache-2.0 license](verl/LICENSE) and [notice](verl/Notice.txt). Benchmarks, datasets, and model checkpoints retain their respective licenses and attribution; see their own documentation.
