# Introduction

Small language models (small LLMs) are attractive when small size enables on-device/edge deployment, low latency enables real-time inference, and easier fine-tuning enables domain-specific applications. The tradeoff is that small LLMs are often weaker than large LLMs (frontier-scale general-purpose models) on reasoning-heavy tasks such as math.

In this project (MathRL), we address this reasoning capability gap by improving GSM8K math accuracy for the small LLM `Qwen/Qwen2.5-3B-Instruct` through reinforcement learning (GRPO) plus reward shaping. We first reproduce an existing baseline reward design, then propose a staged reward shaping approach to achieve reliable accuracy improvements.

## Project Highlights

**1. Reproduced Baseline Reward Design**  
We first reproduced Will Brown's simple reward shaping approach, which successfully guides the model to produce well-formatted responses through RL. This baseline approach achieves **81.65%** accuracy, a **2.6%** improvement over the base model.

**2. Proposed Staged Reward Shaping (Main Contribution)**  
We propose a **staged reward structure** (format → reasoning → accuracy) that provides denser feedback to successfully guide the model through progressively harder objectives, with each reward group dominating at different training stages.
- **Sub-reward composition**: Partitioned the total reward into format rewards (easy), reasoning rewards (medium), and accuracy reward (hard), with a length reward as a guardrail against training collapse
- **Sub-reward weight tuning**: Used multi-seed runs (3 or 5 seeds) against single runs to tune reward weights based on average performance, avoiding lucky outliers that can mislead tuning decisions
- **Substantial accuracy improvement**: Our proposed design achieves **84.17%** average accuracy with **low variance (±0.35%)**, a **5%** improvement over the base model and a **2.52%** improvement over the baseline approach

## Project Structure

### 1) Baseline

We adopt an existing simple reward design to establish a reference baseline for math performance. This baseline approach produces well-formatted responses and achieves a slight accuracy improvement over the base model. For implementation details and experimental results, see the [baseline readme](./1_baseline/baseline_readme.md).

<img src="./assets/0.1_basemodel_vs_baseline.png" alt="Baseline Accuracy Over Training" style="width: auto; max-height: 360px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Baseline Accuracy Over Training**

### 2) Reward Shaping

We propose a denser, more informative reward design to guide GRPO training for higher accuracy and lower variance across runs. This approach achieves a substantial accuracy gain over the base model. For implementation details and experimental results, see the [reward shaping readme](./2_reward_shaping/reward_shaping_readme.md).

<img src="./assets/0.2_basemodel_vs_baseline_vs_reward_shaping.png" alt="Reward Shaping Accuracy Over Training" style="width: auto; max-height: 360px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Reward Shaping Accuracy Over Training**


## Project Settings
- **Base model:** `Qwen/Qwen2.5-3B-Instruct`
- **Dataset:** GSM8K
- **RL approach:** GRPO
- **Metric:** GSM8K accuracy (best checkpoint achieved during training)


## Getting Started

### 1. Create a RunPod instance
Go to [runpod](https://runpod.io/) and start a pod with:
- **GPU:** A100 (each training run uses 1× A100)
- **Image:** `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`

### 2. Set up the project
Place this project under `/workspace`, then:
```bash
cd /workspace/MathRL/

# Set your WandB API key (run once for a new pod)
Please edit .wandb/credentials by replacing "your_wandb_api_key" with your actual key

# Install packages (run once for a new pod)
bash setup.sh

# Note: env.sh sets up local package paths and configures WandB
# It is automatically sourced by the training scripts; you do not need to run it manually
```
### 3. Run experiments

#### Baseline

```bash
cd /workspace/MathRL/1_baseline/scripts
bash train_grpo_baseline.sh  # → calls train_grpo_baseline.py
```

#### Reward Shaping

```bash
cd /workspace/MathRL/2_reward_shaping/scripts
bash train_grpo_rs.sh  # → calls train_grpo_rs.py
```

## Acknowledgements
1. This work is inspired by Will Brown’s [GRPO Demo](https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb)

## References
1. Base model: [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
2. Base model accuracy: [Qwen 2.5 blog from the Qwen AI team](https://qwen.ai/blog?id=b69d0e1f2d53b9affc1b2b806ca97b6745093908&from=research.research-list)
3. Dataset: [GSM8K](https://huggingface.co/datasets/openai/gsm8k)
4. RL training library: Hugging Face [TRL](https://github.com/huggingface/trl) (GRPO)
5. Implementation and documentation were written with assistance from ChatGPT and Windsurf (Claude/GPT models)
