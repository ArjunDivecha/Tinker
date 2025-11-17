# Tinker: Fine-Tuning Language Models Made Simple

A comprehensive training SDK and API for researchers and developers to fine-tune large language models with full control over the training loop.

## Table of Contents
- [What is Tinker?](#what-is-tinker)
- [Key Features](#key-features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Core Concepts](#core-concepts)
- [Fine-Tuning Approaches](#fine-tuning-approaches)
- [Available Models](#available-models)
- [API Primitives](#api-primitives)
- [Advanced Topics](#advanced-topics)
- [Contributing](#contributing)
- [Citation](#citation)

## What is Tinker?

Tinker is a training API that lets you focus on what matters in LLM fine-tuning – your data and algorithms – while handling the complexities of distributed training. You write simple Python scripts that run on CPU-only machines, and Tinker executes the heavy GPU work (LoRA fine-tuning, sampling, checkpointing) on synchronized worker pools.

**Key Philosophy:**
- You control: datasets, training logic, loss functions, and evaluations
- We handle: efficient distributed training, hardware failures, and infrastructure
- Clean abstraction: shields you from distributed training complexity while preserving control

### Division of Responsibilities

| **You Focus On** | **You Write** | **We Handle** |
|---|---|---|
| 📊 **Datasets and RL environments**<br />Your custom training data | 💻 **Simple Python script**<br />Runs on your CPU | ⚡ **Efficient distributed training**<br />Llama, Qwen, and more |
| 🎯 **Training logic**<br />Loss functions, training loop, evals | 🔧 **API calls**<br />`forward_backward()`<br />`optim_step()`<br />`sample()` | 🛡️ **Reliability**<br />Hardware failures handled transparently |

## Key Features

- **LoRA Fine-Tuning**: Implements low-rank adaptation (LoRA) for efficient fine-tuning
- **Wide Model Support**: Fine-tune open-weight models from Qwen and Llama series, including large MoEs like Qwen3-235B-A22B
- **Flexible Training**: Full control over training loops, loss functions, and evaluation
- **Multiple Training Paradigms**: Supervised learning, reinforcement learning, preference learning, and more
- **Exportable Weights**: Download trained model weights for use with any inference provider
- **Built-in Loss Functions**: Cross-entropy, importance sampling, PPO, and custom loss support

## Installation

### Prerequisites
- Python ≥3.11
- Tinker API access (sign up through the waitlist)

### Setup Steps

1. **Join the waitlist**:
   ```bash
   # Visit https://thinkingmachines.ai/tinker
   ```

2. **Generate API key**:
   - Create an API key from the [console](https://tinker-console.thinkingmachines.ai)
   - Export it as an environment variable:
   ```bash
   export TINKER_API_KEY=sk-...
   ```

3. **Install Tinker**:
   ```bash
   pip install tinker
   ```

4. **Install Tinker Cookbook** (optional but recommended):
   ```bash
   git clone https://github.com/thinking-machines-lab/tinker-cookbook.git
   cd tinker-cookbook
   pip install -e .

   # For development:
   pip install -e .[dev]

   # Optional extras:
   pip install -e .[vector-search]  # For tool use examples
   pip install -e .[wandb]          # For Weights & Biases logging
   pip install -e .[verifiers]      # For verification tasks
   ```

## Quick Start

### Basic Supervised Fine-Tuning

```python
import tinker

# Create service client
service_client = tinker.ServiceClient()

# Create LoRA training client
training_client = service_client.create_lora_training_client(
    base_model="meta-llama/Llama-3.2-1B",
    rank=32,
)

# Training loop
training_client.forward_backward(...)
training_client.optim_step(...)
training_client.save_state(...)

# Get sampling client
sampling_client = training_client.save_weights_and_get_sampling_client(
    name="my_model"
)
sampling_client.sample(...)
```

### Running Example Recipes

**Supervised Learning (Basic)**:
```bash
python -m tinker_cookbook.recipes.sl_basic \
    model_name=meta-llama/Llama-3.2-1B \
    log_path=/tmp/tinker-examples/sl_basic
```

**Reinforcement Learning (Basic)**:
```bash
python -m tinker_cookbook.recipes.rl_basic \
    model_name=meta-llama/Llama-3.1-8B \
    log_path=/tmp/tinker-examples/rl_basic
```

**Custom Dataset SFT**:
```bash
python -m tinker_cookbook.recipes.sl_basic \
    dataset_path=/path/to/conversations.jsonl \
    renderer_name=role_colon \
    train_on_what=all_assistant_messages \
    log_path=/tmp/tinker-examples/sl_jsonl
```

## Core Concepts

### 1. LoRA (Low-Rank Adaptation)

Tinker implements LoRA fine-tuning, which is efficient and gives similar performance to full fine-tuning for many use cases, especially in RL scenarios.

**Key Points**:
- LoRA learning rates are typically 10-100x higher than full fine-tuning
- Use `hyperparam_utils.get_lr(model_name)` for recommended learning rates
- LoRA rank does NOT affect optimal learning rate

### 2. Renderers

Renderers bridge chat-style data and token sequences. They handle:
- Converting conversations to token sequences
- Managing BOS/EOS tokens and stop sequences
- Controlling which tokens are trained on (`TrainOnWhat`)

**Available Renderers**:
- `role_colon`: Generic format with role prefixes
- `llama3`: Llama 3 specific format
- `qwen3`: Qwen 3 specific format

### 3. Training Clients

- **TrainingClient**: Handles forward/backward passes, optimization, and state management
- **SamplingClient**: Handles inference and generation
- **RestClient**: Downloads model checkpoints

### 4. Loss Functions

**Built-in Loss Functions**:
- `cross_entropy`: Supervised learning (SFT)
- `importance_sampling`: Reinforcement learning with off-policy correction
- `ppo`: Proximal Policy Optimization for RL

**Custom Loss Functions**:
Use `forward_backward_custom` for arbitrary differentiable objectives (e.g., DPO, Bradley-Terry).

## Fine-Tuning Approaches

### 1. Supervised Learning (SFT)

Fine-tune on conversational datasets or custom data.

**Example - Chat SFT on Tulu3**:
```bash
python -m tinker_cookbook.recipes.chat_sl.train \
    model_name=Qwen/Qwen3-8B-Base \
    dataset=tulu3 \
    learning_rate=5e-4 \
    batch_size=128 \
    lora_rank=64 \
    eval_every=500 \
    save_every=500 \
    wandb_project=cookbook_sl
```

**Loading Custom Data**:
- `SupervisedDatasetFromHFDataset`: Load from HuggingFace Hub
- `StreamingSupervisedDatasetFromHFDataset`: Streaming datasets
- `FromConversationFileBuilder`: Load from JSONL files

**Expected Results**:
- NoRobots dataset: test/nll decreases to ~1.788 after 140 steps
- Tulu3 dataset: test/nll decreases to ~0.50 after 1740 steps

### 2. Reinforcement Learning (RL)

Improve model capabilities through reward-based training.

**Math Reasoning Example**:
```bash
# Train on MATH dataset
python -m tinker_cookbook.recipes.math_rl.train \
    env=math \
    model_name="Qwen/Qwen3-8B" \
    group_size=16 \
    groups_per_batch=64 \
    learning_rate=2e-5 \
    max_tokens=512
```

**GSM8K Example**:
```bash
python -m tinker_cookbook.recipes.math_rl.train \
    env=gsm8k \
    model_name="meta-llama/Llama-3.1-8B-Instruct" \
    group_size=64 \
    groups_per_batch=32 \
    learning_rate=8e-5 \
    max_tokens=1024
```

**Expected Results**:
- MATH dataset: ~76.8% accuracy after 180 steps
- GSM8K: ~90.9% accuracy after 220 steps, training reward >0.8 within a few steps

**RL Key Concepts**:
- **Environments**: Define tasks and reward functions
- **Groups**: Rollouts sharing metadata for advantage centering
- **Advantages**: Computed within groups for variance reduction
- **Hyperparameters**: `group_size`, `groups_per_batch`, `num_substeps`

### 3. Preference Learning (RLHF, DPO)

Learn from human preferences and comparisons.

**Direct Preference Optimization (DPO)**:
```bash
python -m tinker_cookbook.recipes.preference.train \
    log_path=/tmp/dpo-run \
    model_name=meta-llama/Llama-3.2-1B \
    dataset=<preference_dataset> \
    renderer_name=role_colon \
    learning_rate=1e-5 \
    dpo_beta=0.1
```

**Three-Stage RLHF Pipeline**:
1. Supervised fine-tuning (warm-start)
2. Reward model learning
3. RL against reward model

**Key Metrics**:
- `dpo_loss`: Training loss
- `accuracy`: Preference accuracy
- `margin`: Difference between chosen/rejected rewards
- `chosen/rejected_reward`: Implicit reward values

### 4. Tool Use

Train models to effectively use external tools like retrieval systems.

**Search-R1 Replication**:
```bash
# Setup Chroma DB for vector search first
python -m tinker_cookbook.recipes.tool_use.search.train
```

**Requirements**:
```bash
pip install -e .[vector-search]
```

**Expected Results** (Qwen3-4B-Instruct-2507):
- Natural Questions: 51.8%
- Trivia QA: 70.2%
- HotpotQA: 52.0%
- 2WikiMultihopQA: 47.7%

Multi-turn search typically develops within 10-25 steps (monitor `env/all/turns_per_episode` > 2).

### 5. Prompt Distillation

Internalize long, complex prompts into model parameters.

**Two-Stage Process**:
1. **Generate Data**: Teacher model with prompt generates responses
   ```bash
   python -m tinker_cookbook.recipes.prompt_distillation.create_data \
       output_file=/tmp/tinker-datasets/prompt_distillation_lang.jsonl
   ```

2. **Train Student**: Student learns to mimic behavior without prompt
   ```bash
   python -m tinker_cookbook.recipes.prompt_distillation.train
   ```

**Use Cases**:
- Language classification
- Style transfer
- Complex instruction internalization
- Context compression

### 6. Multi-Agent Training

Train models through competitive or cooperative interactions.

**Available Examples**:
1. **Guess the Number**: Simple policy learning with feedback
2. **Twenty Questions**: Yes/no question strategy
3. **Tic-Tac-Toe**: Self-play competitive training

**Environment Abstraction**:
- Single-use `Env` objects (no reset)
- `EnvGroupBuilder` creates correlated environments
- Supports pairwise comparisons and multi-agent scenarios

### 7. Model Distillation

Transfer knowledge from teacher to student models.

**Approaches**:
- On-policy distillation
- Supervised fine-tuning on teacher outputs
- Knowledge compression

## Available Models

Tinker supports a broad selection of open-source models:

**Compact Models**:
- Llama-3.2-1B
- Llama-3.2-3B

**Mid-Size Models**:
- Llama-3.1-8B-Instruct
- Qwen3-8B-Base
- Qwen/Qwen3-4B-Instruct-2507

**Large Models**:
- Llama-3.1-70B
- Qwen3-30B

**Mixture-of-Experts**:
- Qwen3-235B-A22B-Instruct (large MoE)

For the complete and up-to-date model lineup, visit the [Available Models documentation](https://tinker-docs.thinkingmachines.ai/model-lineup).

## API Primitives

### Core Functions

**Forward/Backward Pass**:
```python
# Synchronous
fwd_bwd_result = training_client.forward_backward(
    data,
    loss_fn="cross_entropy"  # or "importance_sampling", "ppo"
)

# Asynchronous (recommended)
fwd_bwd_future = await training_client.forward_backward_async(
    data,
    loss_fn="cross_entropy"
)
fwd_bwd_result = await fwd_bwd_future.result_async()
```

**Optimization Step**:
```python
# Synchronous
training_client.optim_step()

# Asynchronous (recommended)
optim_future = await training_client.optim_step_async()
await optim_future.result_async()
```

**Save/Load State**:
```python
# Save training state
training_client.save_state(path="checkpoint_001")

# Load training state
training_client.load_state(path="checkpoint_001")
```

**Sampling**:
```python
# Create sampling client
sampling_client = training_client.save_weights_and_get_sampling_client(
    name="my_model"
)

# Generate outputs
outputs = sampling_client.sample(
    prompts=["What is machine learning?"],
    max_tokens=100,
    temperature=0.7
)
```

**Download Weights**:
```python
rest_client = service_client.create_rest_client()
future = rest_client.download_checkpoint_archive_from_tinker_path(
    sampling_client.model_path
)
with open("model-checkpoint.tar.gz", "wb") as f:
    f.write(future.result())
```

### Custom Loss Functions

For specialized objectives beyond built-in losses:

```python
def my_custom_loss(
    data: list[Datum],
    logprobs: list[torch.Tensor]
) -> tuple[torch.Tensor, dict[str, float]]:
    """Custom loss function"""
    loss = compute_my_loss(logprobs)
    metrics = {"my_loss": loss.item()}
    return loss, metrics

# Use custom loss
loss, metrics = training_client.forward_backward_custom(
    data,
    my_custom_loss
)
```

## Advanced Topics

### Asynchronous Training

Worker pools advance in ~10s clock cycles. For optimal performance:

```python
# Pipeline batches for maximum throughput
async def train_step(batch):
    # Submit both operations immediately
    fwd_future = await training_client.forward_backward_async(batch)
    opt_future = await training_client.optim_step_async()

    # Then await results
    fwd_result = await fwd_future.result_async()
    await opt_future.result_async()
```

**Best Practices**:
- Submit `forward_backward_async` and `optim_step_async` back-to-back
- Enqueue next batch before awaiting previous results
- Avoid gaps to keep work available for each clock cycle

### Hyperparameter Tuning

**LoRA-Specific Considerations**:
```python
from tinker_cookbook import hyperparam_utils

# Get recommended learning rate
lr = hyperparam_utils.get_lr(model_name)

# Common ranges:
# - Learning rate: 1e-5 to 5e-4 (LoRA), 1e-6 to 1e-5 (DPO)
# - LoRA rank: 8, 16, 32, 64, 128
# - Batch size: 32, 64, 128, 256
# - DPO beta: 0.1 to 0.5
```

**Important Notes**:
- LoRA LR is typically 10-100x higher than full fine-tuning
- LoRA rank does NOT affect optimal LR
- Monitor KL divergence in RL to track policy drift

### Logging and Recovery

**Logging Options**:
```bash
# Local logging only
python -m tinker_cookbook.recipes.sl_basic \
    log_path=/tmp/my-run

# With Weights & Biases
python -m tinker_cookbook.recipes.sl_basic \
    log_path=/tmp/my-run \
    wandb_project=my_project
```

**Output Files**:
- `{log_path}/metrics.jsonl`: Training metrics
- `{log_path}/checkpoints.jsonl`: Checkpoint records

**Resuming Training**:
- Reuse same `log_path` to resume from interruptions
- Choose to overwrite or continue previous run

### Evaluation

**Inline Evaluators**:
```python
from tinker_cookbook.eval.evaluators import MyEvaluatorBuilder

evaluator_builders = [
    MyEvaluatorBuilder(...),
]

# During training
for evaluator in evaluators:
    metrics = evaluator.evaluate(sampling_client)
```

**Inspect AI Integration**:
```bash
python -m tinker_cookbook.eval.run_inspect_evals \
    model_path=tinker://YOUR_MODEL \
    model_name=meta-llama/Llama-3.2-1B \
    tasks=<inspect_task_id> \
    renderer_name=role_colon
```

### Advanced RL Configurations

**Stream Minibatch Config**:
- Overlaps sampling with training
- Still maintains on-policy learning
- Improves throughput

**Async Config**:
- Enables bounded off-policy lag ("off-by-K")
- Monitor KL metrics: `compute_kl_sample_train`, `compute_post_kl`
- Watch reward trends to manage drift

**Key Metrics to Track**:
- Reward (training and test)
- Entropy
- `ac_tokens_per_turn`
- Format rate
- KL divergence
- Progress/time tokens

## Common Pitfalls

### LoRA Learning Rate Mismatch
**Problem**: Using learning rates suitable for full fine-tuning
**Solution**: Use `hyperparam_utils.get_lr()` or multiply by 10-100x

### Renderer/Tokenizer Mismatch
**Problem**: Wrong BOS/EOS tokens, incorrect stop sequences
**Solution**: Match `renderer_name` with tokenizer family (llama3, qwen3, etc.)

### Async Gaps
**Problem**: Wasting clock cycles by awaiting before submitting
**Solution**: Submit both `forward_backward` and `optim_step`, then await

### Sampler Desync
**Problem**: Evaluations using outdated weights
**Solution**: Always request new sampling client via `save_weights_and_get_sampling_client`

### DPO Beta/LR Too Large
**Problem**: Policy collapse, poor training dynamics
**Solution**: Start with `dpo_beta=0.1`, LR≈1e-5, monitor accuracy and margin

## Contributing

This project is built in the spirit of open science and collaborative development.

**Current Status**: Private beta (contributions welcome after public release)

**Feedback**: Please email us at tinker@thinkingmachines.ai

## Resources

- **Homepage**: https://thinkingmachines.ai/tinker
- **Documentation**: https://tinker-docs.thinkingmachines.ai
- **Cookbook Repository**: https://github.com/thinking-machines-lab/tinker-cookbook
- **Console**: https://tinker-console.thinkingmachines.ai
- **Email**: tinker@thinkingmachines.ai

## Citation

If you use Tinker for your research, please cite it as:

```
Thinking Machines Lab, 2025. Tinker. https://thinkingmachines.ai/tinker/.
```

Or use this BibTeX citation:
```bibtex
@misc{tml2025tinker,
  author = {Thinking Machines Lab},
  title = {Tinker},
  year = {2025},
  url = {https://thinkingmachines.ai/tinker/},
}
```

## License

Please refer to the [LICENSE](tinker-cookbook/LICENSE) file in the tinker-cookbook repository for licensing information.

---

**Note**: Tinker is currently in private beta. Join the [waitlist](https://thinkingmachines.ai/tinker) to get access.
