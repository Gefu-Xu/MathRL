import re
import random
import numpy as np
import torch
import wandb
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainerCallback
from trl import GRPOConfig, GRPOTrainer


#######################
# [1] Global Settings #
#######################

# Input/Output paths
OUTPUT_DIR = "./outputs"
CACHE_DIR = "../../.cache"

# Configuration
SEED = 524287  # Set seed for reproducibility
RUN_NAME = f"baseline_seed_{SEED}"
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# Training parameters (designed for A100 PCIe 80GB)
NUM_ROLLOUTS = 8
PER_DEVICE_BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 8
TRAIN_BATCH_SIZE = PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS  # = 64
VALIDATION_BATCH_SIZE = 660  # Eval test samples in 2 batches (1319 samples total)
MAX_TRAIN_STEPS = 117  # Total training steps (1 epoch, 7473 train samples): 7473 / 64 = 117
VALIDATION_INTERVAL = 6  # Validate every 5% training steps: 117 * 5% = 6

# Generation and sampling settings
MAX_PROMPT_LENGTH = 320   # Accommodate longest sample (316 tokens)
MAX_COMPLETION_LENGTH = 1000  # For both training and validation
TEMPERATURE = 1.0
TOP_K = 50
TOP_P = 0.95

# Set all random seeds for reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True  # Prevents GPU kernel nondeterminism
torch.backends.cudnn.benchmark = False

# System prompt 
SYSTEM_PROMPT = """
Respond in the following format:

<reasoning>
...
</reasoning>
<answer>
...
</answer>
"""

XML_COT_FORMAT = """\
<reasoning>
{reasoning}
</reasoning>
<answer>
{answer}
</answer>
"""


#########################
# [2] Utility Functions #
#########################

# [2.1] Extract answer key (ground truth) from GSM8K dataset
def parse_gsm8k_answer(text: str) -> str | None:
    """Parse GSM8K dataset ground truth (#### format) → answer string"""
    if "####" not in text:
        return None
    return text.split("####")[1].strip().replace(",", "").replace("$", "")

# [2.2] Load Dataset
def get_gsm8k_questions(split="train") -> Dataset:
    """Load and format GSM8K dataset for GRPO training"""
    data = load_dataset('openai/gsm8k', 'main', cache_dir=CACHE_DIR)[split]
    data = data.map(lambda x: {
        'prompt': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': x['question']}
        ],
        'answer': parse_gsm8k_answer(x['answer']),
        'reference_solution': x['answer'].split('####')[0].strip() if '####' in x['answer'] else x['answer']
    })
    return data

# [2.3] Process model-generated responses (XML format)
def extract_xml_answer(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()

########################
# [3] Reward Functions #
########################

# [3.1] Format rewards: int_reward_func(), strict_format_reward_func(), 
# soft_format_reward_func(), xmlcount_reward_func()
def int_reward_func(completions, **kwargs) -> list[float]:
    responses = [completion[0]['content'] for completion in completions]
    extracted_responses = [extract_xml_answer(r) for r in responses]
    return [0.5 if r.isdigit() else 0.0 for r in extracted_responses]

def strict_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r, flags=re.DOTALL) for r in responses] 
    return [0.5 if match else 0.0 for match in matches]

def soft_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.search(pattern, r, flags=re.DOTALL) for r in responses] 
    return [0.5 if match else 0.0 for match in matches]

def count_xml(text) -> float:
    count = 0.0
    if text.count("<reasoning>\n") == 1:
        count += 0.125
    if text.count("\n</reasoning>\n") == 1:
        count += 0.125
    if text.count("\n<answer>\n") == 1:
        count += 0.125
        count -= len(text.split("\n</answer>\n")[-1])*0.001
    if text.count("\n</answer>") == 1:
        count += 0.125
        count -= (len(text.split("\n</answer>")[-1]) - 1)*0.001
    return count

def xmlcount_reward_func(completions, **kwargs) -> list[float]:
    contents = [completion[0]["content"] for completion in completions]
    return [count_xml(c) for c in contents]

# [3.2] Final goal: correctness_reward_func()
def correctness_reward_func(prompts, completions, answer, **kwargs) -> list[float]:
    responses = [completion[0]['content'] for completion in completions]
    q = prompts[0][-1]['content']
    extracted_responses = [extract_xml_answer(r) for r in responses]
    # print('-'*20, f"Question:\n{q}", f"\nAnswer:\n{answer[0]}", f"\nResponse:\n{responses[0]}", f"\nExtracted:\n{extracted_responses[0]}")
    return [2.0 if r == a else 0.0 for r, a in zip(extracted_responses, answer)]


#################
# [4] Callbacks #
#################

# [4.1] Test dataset validation function
def run_validation(model, tokenizer, eval_dataset, batch_size):
    """Run greedy evaluation on dataset"""
    model.eval()
    correct = 0
    total = len(eval_dataset)
    num_batches = (total + batch_size - 1) // batch_size
    
    print(f"Evaluating {total} samples in {num_batches} batches (batch_size={batch_size})...")
    
    for i in range(0, total, batch_size):
        batch_indices = range(i, min(i + batch_size, total))
        batch = eval_dataset.select(batch_indices)
        
        prompts = batch['prompt']
        answers = batch['answer']
        
        texts = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_PROMPT_LENGTH).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_COMPLETION_LENGTH,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        responses = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        
        for response, answer in zip(responses, answers):
            extracted = extract_xml_answer(response)
            if extracted == answer and extracted != "":
                correct += 1
    
    accuracy = (correct / total) * 100
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")
    
    model.train()
    return accuracy, correct

# [4.2] Callback to trigger validation on intervals
class ValidationCallback(TrainerCallback):
    """Run validation every N steps on all validation samples"""
    
    def __init__(self, model, tokenizer, val_dataset, eval_steps, batch_size):
        self.model = model
        self.tokenizer = tokenizer
        self.val_dataset = val_dataset
        self.eval_steps = eval_steps  
        self.batch_size = batch_size  
        self.val_accuracies = []
    
    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.eval_steps == 0:
            print(f"\n{'='*80}")
            print(f"Validation at step {state.global_step}")
            print(f"{'='*80}")
            
            # Run evaluation using shared function
            accuracy, correct = run_validation(
                model=self.model,
                tokenizer=self.tokenizer,
                eval_dataset=self.val_dataset,
                batch_size=self.batch_size
            )
            
            # Track and log results
            self.val_accuracies.append(accuracy)
            val_acc_mean = np.mean(self.val_accuracies[-3:])  # Rolling mean of last 3
            
            print(f"Rolling Mean (last 3): {val_acc_mean:.2f}%")
            print(f"{'='*80}\n")
            
            # Log to WandB
            if args.report_to and 'wandb' in args.report_to:
                wandb.log({
                    'val_correct': correct,
                    'val_accuracy': accuracy,
                    'val_acc_mean': val_acc_mean,
                    'step': state.global_step
                })
        
        return control

# [4.3] Callback to estimate training time accuracy from accuracy reward
class TrainAccuracyCallback(TrainerCallback):
    """Estimate training time accuracy from accuracy reward"""
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'rewards/correctness_reward_func/mean' in logs:
            # Extract mean accuracy reward (max 2.0 for correct answer)
            correctness = logs['rewards/correctness_reward_func/mean']
            train_acc_estimate = (correctness / 2.0) * 100
            
            # Log to WandB
            if args.report_to and 'wandb' in args.report_to:
                wandb.log({'train_acc_estimate': train_acc_estimate, 'step': state.global_step})
        
        return control


#########################
# [5] Training Workflow #
#########################

# [5.1] Main training function
def train_grpo_baseline():
    print("="*80)
    print("GRPO Baseline Training: Qwen2.5-3B-Instruct on GSM8K")
    print("="*80)
    
    # Load datasets
    print(f"\nLoading GSM8K datasets...")
    train_dataset = get_gsm8k_questions(split="train")
    eval_dataset = get_gsm8k_questions(split="test")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(eval_dataset)}")
    
    # Print configuration
    print(f"\nSEED: {SEED}")
    print(f"RUN_NAME: {RUN_NAME}")
    print(f"\nTraining Configuration (A100 PCIe 80GB):")
    print(f"  Train batch size: {TRAIN_BATCH_SIZE}")
    print(f"  Per-device batch size: {PER_DEVICE_BATCH_SIZE}")
    print(f"  Gradient accumulation steps: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Train steps: {MAX_TRAIN_STEPS}")
    print(f"\nValidation Configuration (A100 PCIe 80GB):")
    print(f"  Validation batch size: {VALIDATION_BATCH_SIZE}")

    # GRPO Configuration
    training_args = GRPOConfig(
        output_dir=OUTPUT_DIR,
        run_name=RUN_NAME,
        
        # Learning rate and optimization
        learning_rate=5e-6,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.1,
        lr_scheduler_type='cosine',
        max_grad_norm=0.1,
        
        # Training dynamics
        max_steps=MAX_TRAIN_STEPS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        
        # Generation settings
        num_generations=NUM_ROLLOUTS,
        max_prompt_length=MAX_PROMPT_LENGTH,
        max_completion_length=MAX_COMPLETION_LENGTH,
        
        # Sampling (exploration)
        temperature=TEMPERATURE,
        top_k=TOP_K,
        top_p=TOP_P,
        
        # Evaluation
        eval_strategy="no",  # Disable built-in eval, use callback to trigger evaluation
        logging_steps=1,
        save_strategy="no",  # No checkpoint saving
        
        # Reproducibility
        seed=SEED,
        data_seed=SEED,  # Ensures same data shuffling order every run
        
        # Hardware
        bf16=True,
        gradient_checkpointing=True,
        
        # Reporting
        report_to="wandb",  # Enable wandb logging
        log_on_each_node=False,
    )
    
    # Load model
    print(f"\nLoading model: {MODEL_NAME}...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        cache_dir=CACHE_DIR,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto"
    )
    
    # Load tokenizer
    print(f"\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=CACHE_DIR)
    tokenizer.pad_token = tokenizer.eos_token

    # Create callbacks
    """
    Training step chain:
    → on_step_begin
    → forward pass (generation)
    → compute rewards
    → backward pass
    → optimizer.step
    → on_log (TrainAccuracyCallback: log train acc on every step)
    → on_step_end (ValidationCallback: run eval every 6 steps)
    """
    validation_callback = ValidationCallback(
        model=model,
        tokenizer=tokenizer,
        val_dataset=eval_dataset,
        eval_steps=VALIDATION_INTERVAL,
        batch_size=VALIDATION_BATCH_SIZE
    )
    train_accuracy_callback = TrainAccuracyCallback()
    
    # Initialize GRPO Trainer
    print("\nInitializing GRPO Trainer...")
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            # Format rewards
            xmlcount_reward_func,       # 0.5: Granular XML format
            soft_format_reward_func,    # 0.5: Soft format
            strict_format_reward_func,  # 0.5: Strict format
            int_reward_func,            # 0.5: Integer answer format
            # Final goal
            correctness_reward_func,    # 2.0: Answer correctness
        ],
        args=training_args,
        train_dataset=train_dataset,
        callbacks=[validation_callback, train_accuracy_callback],
    )
    
    # Start training
    print("\nStarting GRPO baseline training...\n")
    trainer.train()

    print("\n" + "="*80)
    print("GRPO Baseline Training completed!")
    print("="*80)


if __name__ == "__main__":
    train_grpo_baseline()
