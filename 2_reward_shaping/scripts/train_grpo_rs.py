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
RUN_NAME = f"reward_shaping_seed_{SEED}_run2"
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
MAX_COMPLETION_LENGTH = 1000
TEMPERATURE = 0.9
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
SYSTEM_PROMPT = """Output format:
<reasoning>
[Work through the problem step-by-step. Show your calculations and logic.]
</reasoning>
<answer>
[State only the final numerical answer]
</answer>

Begin your response with <reasoning>."""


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
def parse_model_response(text: str) -> tuple[str, str]:
    """Parse model's generated XML response → (reasoning, answer)"""
    reasoning = ""
    answer = ""
    
    if "<reasoning>" in text and "</reasoning>" in text:
        reasoning = text.split("<reasoning>")[-1].split("</reasoning>")[0].strip()
    
    if "<answer>" in text and "</answer>" in text:
        answer = text.split("<answer>")[-1].split("</answer>")[0].strip()
    
    return reasoning, answer


########################
# [3] Reward Functions #
########################

# [3.1] Format rewards: tag_presence_reward_func(), tag_structure_reward_func(), answer_format_reward_func()
def tag_presence_reward_func(completions, **kwargs) -> list[float]:
    """Basic tag presence check — both tag pairs must exist (max 0.5)"""
    responses = [c[0]["content"] for c in completions]
    rewards = []
    for r in responses:
        # Check if both tags exist (anywhere in response)
        has_reasoning = "<reasoning>" in r and "</reasoning>" in r
        has_answer = "<answer>" in r and "</answer>" in r
        rewards.append(0.5 if (has_reasoning and has_answer) else 0.0)
    return rewards

def tag_structure_reward_func(completions, **kwargs) -> list[float]:  
    """Progressive tag structure reward with penalties for violations (max 0.5, allows negative)"""
    contents = [c[0]["content"] for c in completions]
    rewards = []
    
    for text in contents:
        score = 0.0
        
        # TIER 1: Tag presence (0.2)
        if "<reasoning>" in text:
            score += 0.05
        if "</reasoning>" in text:
            score += 0.05
        if "<answer>" in text:
            score += 0.05
        if "</answer>" in text:
            score += 0.05
        
        # Find tag positions for ordering checks
        r_start = text.find("<reasoning>")
        r_end = text.find("</reasoning>")
        a_start = text.find("<answer>")
        a_end = text.find("</answer>")
        
        # TIER 2: Correct pairing (0.1)
        if r_start != -1 and r_end != -1 and r_start < r_end:
            score += 0.05
        if a_start != -1 and a_end != -1 and a_start < a_end:
            score += 0.05
        
        # TIER 3: Proper nesting (0.1)
        if r_end != -1 and a_start != -1 and r_end < a_start:
            score += 0.1
        
        # TIER 4: Clean formatting (0.1)
        if text.count("<reasoning>\n") == 1:
            score += 0.025
        if text.count("\n</reasoning>\n") == 1:
            score += 0.025
        if text.count("\n<answer>\n") == 1:
            score += 0.025
        if text.count("\n</answer>") == 1:
            score += 0.025
        
        # PENALTIES
        
        # Penalty 1: Text before <reasoning>
        if r_start > 0:
            before_reasoning = text[:r_start].strip()
            if before_reasoning:
                score -= min(0.1, len(before_reasoning) * 0.002)
        
        # Penalty 2: Text after </answer>
        if a_end != -1:
            after_answer = text[a_end + len("</answer>"):].strip()
            if after_answer:
                score -= min(0.15, len(after_answer) * 0.003)
        
        # Penalty 3: Multiple tag occurrences
        for tag in ["<reasoning>", "</reasoning>", "<answer>", "</answer>"]:
            if text.count(tag) > 1:
                score -= 0.1
        
        # Penalty 4: Missing required tags
        if "<reasoning>" not in text or "</reasoning>" not in text:
            score -= 0.2
        if "<answer>" not in text or "</answer>" not in text:
            score -= 0.2
        
        rewards.append(score)
    
    return rewards

def answer_format_reward_func(completions, **kwargs) -> list[float]:
    """Reward clean integer answers with tiered scoring (max 0.5)"""
    responses = [c[0]["content"] for c in completions]
    extracted_answers = [parse_model_response(r)[1] for r in responses]
    
    rewards = []
    for ans in extracted_answers:
        if ans.isdigit():
            # Pure digit (e.g., "42") - full reward
            rewards.append(0.5)
        else:
            # Try normalization: remove $, commas, spaces, periods
            normalized = ans.replace(',', '').replace('$', '').replace(' ', '').replace('.', '').strip()
            if normalized.isdigit():
                # Normalized digit (e.g., "$42" → "42") - half reward
                rewards.append(0.25)
            else:
                # Not a valid integer format - no reward
                rewards.append(0.0)
    
    return rewards

# [3.2] Reasoning rewards: step_presence_reward_func(), reasoning_content_reward_func(), reasoning_consistency_reward_func()
def step_presence_reward_func(completions, **kwargs) -> list[float]:
    """Reward presence of numbered steps in reasoning (max 0.5)
    
    Checks if reasoning contains step indicators with diminishing returns:
    - 1 step: 0.20 (40% of max)
    - 2 steps: 0.35 (70% of max)
    - 3 steps: 0.45 (90% of max)
    - 4+ steps: 0.50 (100%, no additional gain)
    - 0 steps: 0.0 (no reward)
    """
    responses = [c[0]["content"] for c in completions]
    rewards = []
    
    for response in responses:
        reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL)
        if not reasoning_match:
            rewards.append(0.0)  # No reasoning section - no reward
            continue
        
        reasoning_text = reasoning_match.group(1)
        
        # Count step indicators (numbered, labeled, or sequential words)
        step_patterns = [
            r'\d+\.',  # "1. ", "2. "
            r'Step \d+',  # "Step 1", "Step 2"
            r'First,|Second,|Third,|Finally,',  # Sequential words
        ]
        
        step_count = sum(len(re.findall(pattern, reasoning_text, re.IGNORECASE)) 
                         for pattern in step_patterns)
        
        # Diminishing returns: reward presence but discourage excessive steps
        if step_count == 0:
            reward = 0.0  # No steps - no reward
        elif step_count == 1:
            reward = 0.20
        elif step_count == 2:
            reward = 0.35
        elif step_count == 3:
            reward = 0.45
        elif step_count >= 4:
            reward = 0.50  # Cap at 4 steps
        
        rewards.append(reward)
    
    return rewards

def reasoning_content_reward_func(prompts, completions, reference_solution, **kwargs) -> list[float]:
    """Reward reasoning content matching reference solution (max 1.0)
    
    Compares model reasoning against reference solution across 5 components:
    1. structural_similarity (0.15) - Similar equation count (via '=' signs)
    2. intermediate_values (0.35) - Intermediate numbers match reference
    3. numeric_overlap (0.15) - Problem numbers appear in reasoning
    4. operation_presence (0.15) - Similar operations used (+, -, *, /)
    5. calc_order (0.05) - Operations in similar sequence
    
    Threshold: 0.32 
    Below threshold: consider as noise (reward = 0)
    Above threshold: rescale raw score from [0.32, 0.85] to [0, 1.0]
    """
    responses = [c[0]["content"] for c in completions]
    rewards = []
    
    for i, (response, ref_sol) in enumerate(zip(responses, reference_solution)):
        # Extract model's reasoning section
        reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL)
        if not reasoning_match:
            rewards.append(0.0)  # No reasoning - no reward
            continue
        
        model_reasoning = reasoning_match.group(1).strip()
        ref_solution_text = ref_sol if ref_sol else ""
        
        raw_score = 0.0
        
        # Component 1: Structural similarity (0.15) - equation count via '=' signs
        model_equals = model_reasoning.count('=')
        ref_equals = ref_solution_text.count('=')
        
        comp1_score = 0.0
        if ref_equals > 0:
            step_diff = abs(model_equals - ref_equals)
            if step_diff == 0:
                comp1_score = 0.15  # Exact match
            elif step_diff <= 1:
                comp1_score = 0.11  # Off by 1 (70%)
            elif step_diff <= 2:
                comp1_score = 0.06  # Off by 2 (40%)
            raw_score += comp1_score
        
        # Component 2: Intermediate values (0.35) - reference numbers in model reasoning
        ref_numbers = set(re.findall(r'\b\d+(?:\.\d+)?\b', ref_solution_text))
        model_numbers = set(re.findall(r'\b\d+(?:\.\d+)?\b', model_reasoning))
        
        comp2_score = 0.0
        if ref_numbers:
            overlap = len(ref_numbers & model_numbers) / len(ref_numbers)
            if overlap >= 0.8:
                comp2_score = 0.35  # 80%+ overlap
            elif overlap >= 0.6:
                comp2_score = 0.26  # 60-80% (75%)
            elif overlap >= 0.4:
                comp2_score = 0.18  # 40-60% (50%)
            elif overlap >= 0.2:
                comp2_score = 0.09  # 20-40% (25%)
            if comp2_score > 0:
                raw_score += comp2_score
        
        # Component 3: Numeric overlap (0.15) - problem numbers appear in reasoning
        problem_text = prompts[i][1]['content']  # User turn (problem statement)
        problem_numbers = set(re.findall(r'\b\d+(?:\.\d+)?\b', problem_text))
        comp3_score = 0.0
        if problem_numbers:
            num_overlap = len(model_numbers & problem_numbers) / len(problem_numbers) if model_numbers else 0
            comp3_score = 0.15 * num_overlap  # Proportional to overlap
            raw_score += comp3_score
        
        # Component 4: Operation presence (0.15) - similar operations used
        model_text_normalized = model_reasoning.replace(' x ', ' * ')  # Normalize 'x' to '*'
        ref_text_normalized = ref_solution_text.replace(' x ', ' * ')
        
        operations = ['+', '-', '*', '/', '=']
        model_ops = [op for op in operations if op in model_text_normalized]
        ref_ops = [op for op in operations if op in ref_text_normalized]
        
        comp4_score = 0.0
        if ref_ops:
            op_overlap = len(set(model_ops) & set(ref_ops)) / len(set(ref_ops))
            comp4_score = 0.15 * op_overlap  # Proportional to overlap
            raw_score += comp4_score
        
        # Component 5: Calc order (0.05) - operations in similar sequence
        model_op_sequence = re.findall(r'[+\-*/]', model_text_normalized)
        ref_op_sequence = re.findall(r'[+\-*/]', ref_text_normalized)
        
        comp5_score = 0.0
        if ref_op_sequence and model_op_sequence:
            min_len = min(len(model_op_sequence), len(ref_op_sequence), 3)  # Check first 3 ops
            matches = sum(1 for i in range(min_len) if i < len(model_op_sequence) and 
                         i < len(ref_op_sequence) and 
                         model_op_sequence[i] == ref_op_sequence[i])
            if min_len > 0:
                comp5_score = 0.05 * (matches / min_len)  # Proportional to matches
                raw_score += comp5_score
        
        # Apply threshold and normalize to [0, 1]
        threshold = 0.32
        max_raw = 0.85
        if raw_score < threshold:
            final_score = 0.0  # Below threshold - filter as noise
        else:
            # Map [0.32, 0.85] → [0, 1.0]
            final_score = (raw_score - threshold) / (max_raw - threshold)
        
        final_score = min(1.0, final_score)
        rewards.append(final_score)
    
    return rewards

def reasoning_consistency_reward_func(prompts, completions, **kwargs) -> list[float]:
    """Reward internal mathematical consistency and validity (max 1.0)
    
    Checks if reasoning is self-consistent across 4 components:
    1. equation_correctness (0.50) - All equations compute correctly
    2. answer_consistency (0.35) - Answer matches last reasoning number
    3. negative_sanity (0.15) - No inappropriate negative results
    4. magnitude_sanity (0.15) - Intermediate results have reasonable magnitudes
    
    Threshold: 0.3
    Below threshold: consider as noise (reward = 0)
    Above threshold: rescale raw score from [0.3, 1.15] to [0, 1.0]
    """
    responses = [c[0]["content"] for c in completions]
    rewards = []
    
    for response in responses:
        # Extract reasoning and answer sections
        reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', response, re.DOTALL)
        answer_match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
        
        if not reasoning_match or not answer_match:
            rewards.append(0.0)  # Missing sections - no reward
            continue
        
        reasoning_text = reasoning_match.group(1).strip()
        stated_answer = answer_match.group(1).strip()
        
        raw_score = 0.0
        
        # Component 1: Equation correctness (0.50) - all equations must compute correctly
        equation_pattern = r'(\d+(?:\.\d+)?)\s*([+\-*/])\s*(\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)'
        equations = re.findall(equation_pattern, reasoning_text)  # Pattern: "num1 op num2 = result"
        
        if equations:
            correct_equations = 0
            for num1, op, num2, result in equations:
                try:
                    n1, n2, res = float(num1), float(num2), float(result)
                    
                    # Compute expected result
                    if op == '+':
                        expected = n1 + n2
                    elif op == '-':
                        expected = n1 - n2
                    elif op == '*':
                        expected = n1 * n2
                    elif op == '/':
                        expected = n1 / n2 if n2 != 0 else None
                    else:
                        expected = None
                    
                    # Check if result matches (tolerance 0.01 for floating point)
                    if expected is not None and abs(res - expected) < 0.01:
                        correct_equations += 1
                except:
                    pass  # Skip malformed equations
            
            # All-or-nothing: must get ALL equations correct for full credit
            if len(equations) > 0 and correct_equations == len(equations):
                raw_score += 0.50  # 100% correct
            elif len(equations) > 0 and correct_equations / len(equations) >= 0.8:
                raw_score += 0.25  # Partial credit for 80%+
        
        # Component 2: Answer consistency (0.35) - answer must be last number in reasoning
        try:
            numbers_in_reasoning = re.findall(r'\b(\d+(?:\.\d+)?)\b', reasoning_text)
            if numbers_in_reasoning:
                last_number = numbers_in_reasoning[-1]  # Last number before </reasoning>
                stated_answer_clean = re.sub(r'[^\d.]', '', stated_answer)
                
                if stated_answer_clean and stated_answer_clean == last_number:
                    raw_score += 0.35  # Answer matches last computation
        except:
            pass
        
        # Component 3: Negative sanity (0.15) - avoid inappropriate negative results
        negative_pattern = r'=\s*-\d+'
        negative_results = re.findall(negative_pattern, reasoning_text)
        
        # Most GSM8K problems shouldn't have negative results
        if len(negative_results) == 0:
            raw_score += 0.15  # No negatives (ideal)
        elif len(negative_results) <= 1:
            raw_score += 0.10  # One negative might be valid
        # else: 0 points (multiple negatives likely errors)
        
        # Component 4: Magnitude sanity (0.15) - results have reasonable magnitudes
        try:
            if equations:
                magnitude_ok = True
                for num1, op, num2, result in equations:
                    n1, n2, res = float(num1), float(num2), float(result)
                    
                    # Basic sanity checks per operation
                    if op == '*':
                        if n1 > 1 and n2 > 1 and res < max(n1, n2):  # Product should be larger
                            magnitude_ok = False
                    elif op == '/':
                        if n2 > 1 and res > n1:  # Quotient should be smaller
                            magnitude_ok = False
                    elif op == '+':
                        if res < max(n1, n2):  # Sum should be larger
                            magnitude_ok = False
                    elif op == '-':
                        if res > n1:  # Difference should be smaller
                            magnitude_ok = False
                
                if magnitude_ok:
                    raw_score += 0.15  # All magnitudes reasonable
        except:
            pass
        
        # Apply threshold and normalize to [0, 1]
        threshold = 0.30
        max_raw = 1.15  # 0.50 + 0.35 + 0.15 + 0.15
        if raw_score < threshold:
            final_score = 0.0  # Below threshold - filter as noise
        else:
            # Map [0.30, 1.15] → [0, 1.0]
            final_score = (raw_score - threshold) / (max_raw - threshold)
        
        final_score = min(1.0, final_score)
        rewards.append(final_score)
    
    return rewards

# [3.3] Length guardrail: length_reward_func()
def length_reward_func(completions, **kwargs) -> list[float]:
    """Reward optimal response length with tiered scoring (max 1.0, allows negative)
    
    Buckets (from empirical results):
    - 0-100: 0.0 (too short)
    - 100-130: 0.25
    - 130-160: 0.5
    - 160-190: 0.75
    - 190-220: 1.0 (optimal, full reward)
    - 220+: -0.2 per 10 tokens (decay)
    - 270+: goes negative
    """
    responses = [c[0]["content"] for c in completions]
    rewards = []
    
    for response in responses:
        total_tokens = len(response.split())
        
        if total_tokens < 100:
            reward = 0.0  # Too short
        elif total_tokens < 130:
            reward = 0.25
        elif total_tokens < 160:
            reward = 0.50
        elif total_tokens < 190:
            reward = 0.75
        elif total_tokens <= 220:
            reward = 1.0  # Optimal range
        else:
            # Decay beyond optimal: -0.2 per 10 tokens
            excess_tokens = total_tokens - 220
            penalty_units = excess_tokens / 10.0
            reward = 1.0 - (0.2 * penalty_units)
        
        rewards.append(reward)
    
    return rewards

# [3.4] Final goal: accuracy_reward_func()
def accuracy_reward_func(prompts, completions, answer, **kwargs) -> list[float]:
    """Reward final answer accuracy (max 4.0)
    
    Strict exact match - no normalization or partial credit:
    - Correct answer: 4.0 (ultimate goal)
    - Wrong or empty answer: 0.0 (no reward)
    """
    responses = [c[0]["content"] for c in completions]
    
    # Extract predicted and gold answers
    pred_answers = [parse_model_response(r)[1] for r in responses]
    gold_answers = [a if a is not None else "" for a in answer]
    
    # Strict exact match: 4.0 if correct, 0.0 otherwise
    return [4.0 if p == g and p != "" else 0.0 for p, g in zip(pred_answers, gold_answers)]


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
            _, extracted = parse_model_response(response)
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
        if logs and 'rewards/accuracy_reward_func/mean' in logs:
            # Extract mean accuracy reward (max 4.0 for correct answer)
            correctness = logs['rewards/accuracy_reward_func/mean']
            train_acc_estimate = (correctness / 4.0) * 100
            
            # Log to WandB
            if args.report_to and 'wandb' in args.report_to:
                wandb.log({'train_acc_estimate': train_acc_estimate, 'step': state.global_step})
        
        return control


#########################
# [5] Training Workflow #
#########################

# [5.1] Main training function
def train_grpo_rs():
    print("="*80)
    print("GRPO Reward Shaping Training: Qwen2.5-3B-Instruct on GSM8K")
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
            tag_presence_reward_func,          # 0.5: Basic tag presence
            tag_structure_reward_func,         # 0.5: Tag structure (pairing, nesting, formatting)
            answer_format_reward_func,         # 0.5: Answer format (pure digit preferred)
            # Reasoning rewards
            step_presence_reward_func,         # 0.5: Step presence (numbered steps)
            reasoning_content_reward_func,     # 1.0: Reasoning content (matches reference)
            reasoning_consistency_reward_func, # 1.0: Reasoning consistency (internal validity)
            # Length guardrail (prevent train collapse)
            length_reward_func,                # 1.0: Response length (190-220 tokens optimal)
            # Final goal
            accuracy_reward_func,              # 4.0: Final answer accuracy
        ],
        args=training_args,
        train_dataset=train_dataset,
        callbacks=[validation_callback, train_accuracy_callback],
    )
    
    # Start training
    print("\nStarting GRPO reward shaping training...\n")
    trainer.train()

    print("\n" + "="*80)
    print("GRPO Reward Shaping Training completed!")
    print("="*80)


if __name__ == "__main__":
    train_grpo_rs()
