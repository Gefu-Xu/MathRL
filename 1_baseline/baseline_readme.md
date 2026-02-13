# Baseline

## 1. Background

Will Brown's [GRPO Demo](https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb) is a simple and clear example of using reward shaping for RL fine-tuning.

Our baseline experiment is inspired by his work and serves as a reference point for math performance. As illustrated in Figure 1.1, our reward design is nearly identical to Will Brown's, with the total reward decomposed into `soft_format_reward`, `int_reward`, `xmlcount_reward`, and `strict_format_reward`, with `correctness_reward` as the final goal.

The difference in our experiment is that we made `soft_format_reward` more lenient by using `re.search` instead of `re.match`, allowing XML tags to appear anywhere in the response rather than only at the beginning.

We noticed `strict_format_reward` is very sparse (barely activated) throughout training due to its stringent formatting requirements, but we still retain it in our reward function so that our design is a more complete reference to Will Brown's original design.

<img src="./assets/1.1_subreward_design_for_well_structured_output.png" alt="Sub-Reward Design for Well-Structured Output" style="width: auto; max-height: 400px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Figure 1.1 Sub-Reward Design for Well-Structured Output**

## 2. Training Settings

In our baseline experiments (full fine-tuning), we use:
- **Model:** Qwen/Qwen2.5-3B-Instruct
- **Dataset:** GSM8K
- **Hardware:** 1× `A100` PCIe 80GB GPU from [RunPod](https://runpod.io)
- **Effective train batch size:** `64` (per-device batch size = 8, gradient accumulation steps = 8)
- **Rollouts:** `temperature = 1.0`, `top_k = 50`, `top_p = 0.95`, `8 rollouts` per GSM8K question
- **System prompt** (used for all rollouts):

  ```text
  Respond in the following format:

  <reasoning>
  ...
  </reasoning>
  <answer>
  ...
  </answer>
  ```

For full implementation details, see the [baseline training script](./scripts/train_grpo_baseline.py).

## 3. Results

As shown in Figure 1.2, all sub-reward functions are triggered in sequence to successfully guide the RL process. At the start of training, the easy reward (`soft_format_reward`) activates first and quickly reaches its peak. Next, `int_reward` and `xmlcount_reward` rise quickly, reinforcing integer-form answers and cleaner XML structure. In the final stages of training, `correctness_reward`—the ultimate objective—becomes the dominant contributor and continues to rise as the model learns to solve problems accurately. 

<img src="./assets/1.2_baseline_subrewards.png" alt="Sub-Rewards During Training" style="width: auto; max-height: 1000px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Figure 1.2 Sub-Rewards During Training**

After 1 epoch of training, the RL process dramatically improves the model's ability to produce well-formatted responses. The `<answer>` tag reliably captures the correct answer in digit format. As shown in Figure 1.3, the maximum accuracy achieved is **81.65%**, a **2.6%** improvement over the base model performance of **79.1%** reported in the [Qwen 2.5 blog from the Qwen AI team](https://qwen.ai/blog?id=b69d0e1f2d53b9affc1b2b806ca97b6745093908&from=research.research-list) (see the GSM8K row in the results table under the "Qwen2.5-0.5B/1.5B/3B Performance" section).

<img src="./assets/1.3_baseline_accuracy.png" alt="Accuracy Over Training" style="width: auto; max-height: 360px; height: auto; border: 1px solid #ccc; padding: 5px; display: block;">

**Figure 1.3 Accuracy Over Training**

For complete training metrics, see the W&B [MathRL Baseline Report](https://api.wandb.ai/links/xugefu/fdwmgab9).

In the next section, we show how to further improve the model's math capabilities through our proposed [reward shaping](../2_reward_shaping/reward_shaping_readme.md).
