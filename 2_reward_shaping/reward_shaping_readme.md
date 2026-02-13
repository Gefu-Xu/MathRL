# Reward Shaping

## 1. Intuition

Reinforcement learning often suffers from **sparse rewards**. To address this, going beyond the baseline reward design, we propose a reward shaping design that partitions a single **total reward** into a series of **sub-rewards** with different difficulty levels. The goal is to provide the model with dense, informative feedback throughout training so that RL is steadily guided toward our final objective: **higher accuracy**.

As shown in Figure 2.1, different sub-rewards take turns being the **main contributors** to the total reward at different periods in training. Early in training, the **format** sub-rewards are the main contributors to total reward growth because they are the easiest to obtain. As training progresses and these rewards become saturated, more difficult **reasoning** sub-rewards — which encourage step-by-step logical thinking — become the main driver of further reward improvements. Once the reasoning sub-rewards also plateau, for the remaining training we rely on the **accuracy** sub-reward, which reflects the model's true math capability, to push the total reward toward its peak.

<img src="./assets/2.1_reward_shaping_design_for_guided_training.png" alt="Reward Shaping Design for Guided Training" style="width: auto; max-height: 400px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Figure 2.1 Reward Shaping Design for Guided Training**

## 2. Sub-Reward Composition Design

Our reward shaping design is more comprehensive than the reward design used in the [baseline](../1_baseline/baseline_readme.md). As shown in Figure 2.2, we compose the total reward from sub-rewards as follows:

❶ **Reserve nearly half of the total reward for accuracy**  
   We first allocate roughly 40–50% of the total reward budget to the **accuracy reward**. Accuracy is both our final goal and the hardest signal to obtain, so it must have enough weight to matter; otherwise training can lose focus and drift toward irrelevant goals.

❷ **Split the remaining total reward into format and reasoning**  
   The remaining total reward is split into two reward groups:
   - **Format rewards**, which focus on response formatting:
     - `tag_presence_reward`
     - `tag_structure_reward`
     - `answer_format_reward`
   - **Reasoning rewards**, which focus on reasoning quality:
     - `step_presence_reward`
     - `reasoning_content_reward`
     - `reasoning_consistency_reward`

❸ **Add a length reward as a guardrail to prevent training collapse**  
   Because RL training may settle into a local optimum (a low-entropy state) that yields short responses—often leading to training collapse—we apply a **length reward** to keep the model exploring and avoid such collapse. Based on empirical observations, we target an optimal response length of roughly 190–220 tokens, which helps prevent the model from collapsing into very short outputs or drifting into excessively long ones during training.

Below is a summary of the reward hierarchy and each sub-reward's difficulty to obtain:

- **Total reward**
  - **Format rewards**
    - tag_presence_reward (easy)
    - tag_structure_reward (medium)
    - answer_format_reward (medium)
  - **Reasoning rewards**
    - step_presence_reward (easy)
    - reasoning_content_reward (medium)
    - reasoning_consistency_reward (medium)
  - **length_reward** (medium)
  - **accuracy_reward** (hard)

<img src="./assets/2.2_subreward_composition_in_reward_shaping.png" alt="Sub-Reward Composition in Reward Shaping" style="width: auto; max-height: 300px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Figure 2.2 Sub-Reward Composition in Reward Shaping**

## 3. Reward Weight Tuning

When tuning **reward weights** from their initial values, the goal is **not** to chase a configuration that yields a single, unreproducible "lucky" best run. Instead, we prefer weight combinations that yield consistently high accuracy across runs — we value **reliability** over luck.

However, finding high-quality, reliable reward weights is challenging due to the inherent randomness in RL training. Sources of randomness include Python, NumPy, and PyTorch's stochastic behavior, data ordering variations, and token sampling randomness during rollouts. All of these cause training results to vary from run to run under identical settings, making it difficult to determine whether a given weight change is actually effective. To mitigate these randomness issues, we implement the following strategies:

1. **Use a global seed**  
   We set a single global seed, passed to Python, NumPy, PyTorch, and the GRPOConfig. This controls data shuffling and the random draws used for token sampling, making training runs as reproducible as possible.

2. **Lower the temperature while keeping top_k and top_p fixed**  
   We lower the sampling temperature (with `top_k` and `top_p` fixed) for more deterministic training. Note that low temperature also raises the risk of low-entropy collapse. The **length reward** is key to maintaining response length and preventing collapse.

3. **Evaluate every reward weight configuration with multi-seed runs**  
   For each reward weight configuration, we run 3 or 5 seed training runs and use the **average accuracy** to decide whether to keep or drop sub-rewards and adjust their weights. This is critical because randomness in RL training can misguide tuning decisions: one or two lucky runs may show improvement but fail to reproduce later, making it impossible to determine whether a setting change is truly effective and points to the right direction. Only by validating improvements across multiple seeds can we confirm that a configuration change is genuinely beneficial and reproducible, leading us to converge to a robust weight configuration.

## 4. Training Settings

Our reward shaping training setup is largely aligned with the baseline, with the following key differences:

- **Sampling temperature:** `temperature = 0.9` (slightly lower than the baseline) for more controlled and deterministic training.
- **Multi-seed runs:** We use **3 or 5 fixed seeds** to run multiple training runs for each reward weight configuration during tuning, using the **average accuracy** for tuning decisions. We pick seed `42` (a commonly used seed in ML research), along with several prime numbers spaced apart to avoid correlation:
  - 3-seed set: `[42, 3407, 104729]`
  - 5-seed set: `[42, 3407, 65537, 104729, 524287]`
- **Refined system prompt** (used for all rollouts):

  ```text
  Output format:
  <reasoning>
  [Work through the problem step-by-step. Show your calculations and logic.]
  </reasoning>
  <answer>
  [State only the final numerical answer]
  </answer>
  
  Begin your response with <reasoning>.
  ```

All other settings follow the baseline:
- **Model:** Qwen/Qwen2.5-3B-Instruct
- **Dataset:** GSM8K
- **Hardware:** 1× `A100` PCIe 80GB GPU from [RunPod](https://runpod.io)
- **Effective train batch size:** `64` (per-device batch size = 8, gradient accumulation steps = 8)
- **Rollouts:** `top_k = 50`, `top_p = 0.95`, `8 rollouts` per GSM8K question

For full implementation details, see the [reward shaping training script](./scripts/train_grpo_rs.py).

## 5. Results

After reward weight tuning, we propose the following weight configuration:  

- **Total reward** (`9.0`)
  - **Format rewards** (`1.5`)
    - tag_presence_reward (`0.5`, easy)
    - tag_structure_reward (`0.5`, medium)
    - answer_format_reward (`0.5`, medium)
  - **Reasoning rewards** (`2.5`)
    - step_presence_reward (`0.5`, easy)
    - reasoning_content_reward (`1.0`, medium)
    - reasoning_consistency_reward (`1.0`, medium)
  - **length_reward** (`1.0`, medium)
  - **accuracy_reward** (`4.0`, hard)

In this configuration, the accuracy reward accounts for `4.0/9.0` of the total reward (≈44%), matching the principle of reserving roughly 40–50% of the reward budget for accuracy.

Looking at the training metrics in Figure 2.3, the format sub-rewards guide the **early** part of training, the reasoning sub-rewards have the strongest effect in the **middle**, and the accuracy sub-reward dominates in the **late** stage.

<img src="./assets/2.3_reward_shaping_subrewards.png" alt="Reward Shaping Sub-Rewards" style="width: auto; max-height: 1000px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Figure 2.3 Reward Shaping Sub-Rewards**

For complete training metrics, see the W&B [MathRL Reward Shaping Report](https://wandb.ai/xugefu/MathRL/reports/MathRL-Reward-Shaping-Report--VmlldzoxNTkwMDU5OA).

As shown in Table 2.1 and Figure 2.4, our reward shaping design with the proposed reward weight configuration yields **high accuracy** with **low variance**. We run two independent runs for each of five seeds (10 runs total), achieving an average accuracy of **84.17% (±0.35%)**, a **5%** improvement over the base model.

| Seed | 42 | 3407 | 65537 | 104729 | 524287 | **Mean** | **Std** | **Worst** | **Best** |
|------|------|------|-------|--------|--------|----------|---------|-----------|----------|
| Accuracy (run1) | 83.85% | 84.46% | 84.23% | 83.85% | 84.23% | — | — | — | — |
| Accuracy (run2) | 83.70% | 84.69% | 84.69% | 83.93% | 84.08% | — | — | — | — |
| **Combined** | | | | | | **84.17%** | **±0.35%** | **83.70%** | **84.69%** |

**Table 2.1 Accuracy Across Seeds**

<img src="./assets/2.4_reward_shaping_accuracy.png" alt="Reward Shaping Accuracy" style="width: auto; max-height: 360px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Figure 2.4 Reward Shaping Accuracy**

In summary, our reward shaping design uses a staged reward structure (format → reasoning → accuracy) to provide denser feedback throughout GRPO training, and tunes reward weights using multi-seed runs so decisions are based on average performance rather than seed-specific randomness. Our experimental results show higher GSM8K accuracy with low variance across runs: on average **84.17% (±0.35%)**, a **5%** improvement over the base model and a **2.52%** improvement over the baseline approach.
