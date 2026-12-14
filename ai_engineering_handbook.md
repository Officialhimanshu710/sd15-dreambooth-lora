# AI Engineering Handbook: Building Diffusion Models, Transformers & Fine-Tuning

A practical engineering reference for understanding how to design, implement, train, debug, and reuse deep-learning models with PyTorch and the Hugging Face ecosystem.

The goal is not to memorize code. The goal is to understand **what problem each component solves, what function is useful at that moment, what shape of data it expects, and how it connects to the next component.**

---

# Part 1 — Building Diffusion Models from Scratch

## 1.1 First, understand the problem

A diffusion model learns to generate data by reversing a gradual noising process.

Instead of directly learning to create an image from nothing, a basic DDPM learns a more manageable task:

> Given a noisy image and its timestep, predict the noise that was added to it.

There are two processes:

- **Forward process:** Gradually add Gaussian noise to a clean image. This is fixed mathematics; it does not require a neural network.
- **Reverse process:** Use a neural network to estimate and remove noise step by step. This is the learned part.

<pre>
CLEAN IMAGE x₀
      |
      | Add a little noise
      v
    x₁ → x₂ → x₃ → ... → xT
                           |
                           | Start generation from random noise
                           v
                         xT
                           |
                           | Denoiser predicts noise
                           v
                     xT-1 → ... → x₀
                           |
                           v
                    GENERATED IMAGE
</pre>

Keep this distinction clear: **the forward process creates training examples; the reverse process generates new samples.**

## 1.2 How to think before writing code

Build the model in this order:

1. **Understand the data:** What is one training example? For image diffusion, it is normally a tensor shaped `(B, C, H, W)`.
2. **Choose the noise schedule:** Decide how noise increases across timesteps.
3. **Create noisy training inputs:** Select a random timestep and add the corresponding amount of noise.
4. **Build a denoiser:** Give it the noisy image and timestep; ask it to predict the added noise.
5. **Choose a loss:** Compare predicted noise with the exact noise used to create the input.
6. **Train:** Update the denoiser's parameters.
7. **Sample:** Start with random noise and repeatedly apply the learned reverse update.

Do not begin with a complicated U-Net. First verify that the mathematics, tensor shapes, and training loop work with a small model.

## 1.3 Component-to-code map

| Stage | Why it is needed | Useful PyTorch function / code |
|---|---|---|
| Load image data | Converts images into tensors and batches | `torchvision.datasets`, `DataLoader` |
| Normalize | Puts pixel values on a suitable scale | `transforms.ToTensor()`, `transforms.Normalize()` |
| Noise schedule | Controls how much noise is added at each timestep | `torch.linspace()`, `torch.cumprod()` |
| Sample noise | Creates Gaussian noise with the same shape as an image | `torch.randn_like(x0)` |
| Sample timestep | Gives each training example a random noise level | `torch.randint()` |
| Add noise | Creates the noisy input directly at timestep `t` | Tensor arithmetic |
| Time embedding | Tells the network which timestep it is processing | `nn.Embedding`, sinusoidal embedding |
| Denoiser | Predicts the noise in the input | `nn.Module`, `nn.Conv2d`, residual blocks |
| Loss | Measures noise-prediction error | `F.mse_loss()` |
| Optimization | Updates model parameters | `AdamW`, `zero_grad`, `backward`, `step` |
| Sampling | Generates images without calculating gradients | `model.eval()`, `torch.no_grad()` |

## 1.4 Data preparation: what to use and why

For a grayscale image dataset, a common starting point is:

```python
from torchvision import transforms
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True
)
```

**How to decide:**

- Use `transforms.ToTensor()` to convert an image into a channel-first tensor and scale standard image values to `[0, 1]`.
- Use `transforms.Normalize()` when you want to shift and scale the data. With mean and standard deviation both `0.5`, `[0, 1]` becomes approximately `[-1, 1]`.
- Use `DataLoader` to create batches and shuffle training examples.

The number of normalization channels must match the image channels. For RGB images, provide three means and three standard deviations.

## 1.5 Noise schedule: the mathematics behind the code

A basic DDPM defines:

- `betas`: how much noise is introduced at each step.
- `alphas = 1 - betas`.
- `alphas_cumprod`: cumulative product of alpha values, commonly written as `alpha_bar`.

```python
T = 1000

betas = torch.linspace(1e-4, 0.02, T)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
```

**Why these functions?**

- `torch.linspace(start, end, steps)` creates a sequence of beta values.
- `torch.cumprod(..., dim=0)` multiplies values cumulatively. It gives the total signal-retention factor up to each timestep.
- `alphas_cumprod[t]` lets you calculate the noisy image at timestep `t` directly. You do not need to add noise one thousand times to reach that timestep.

Move schedule tensors to the same device as the model and input tensors before using them.

## 1.6 Forward process: create a noisy training example

The forward equation is:

\[
x_t = \sqrt{\bar{\alpha}_t}x_0 +
\sqrt{1-\bar{\alpha}_t}\epsilon
\]

Here:

- `x0` is the clean image.
- `t` is the selected timestep.
- `epsilon` is the actual Gaussian noise.
- `xt` is the noisy image given to the model.

```python
noise = torch.randn_like(x0)
t = torch.randint(0, T, (x0.shape[0],), device=x0.device)

alpha_bar_t = alphas_cumprod[t].view(-1, 1, 1, 1)

xt = (
    torch.sqrt(alpha_bar_t) * x0
    + torch.sqrt(1 - alpha_bar_t) * noise
)
```

**Important implementation detail:** `alphas_cumprod[t]` initially has one value per batch item. The `.view(-1, 1, 1, 1)` reshapes it so broadcasting works across channels, height, and width.

### How to think at this point

You need two things for every training example:

1. `xt`: the noisy image that the network receives.
2. `noise`: the exact noise target that the network should predict.

Do not accidentally use the clean image as the target when training a standard noise-prediction DDPM.

## 1.7 Timestep embedding: tell the model how noisy the image is

The same-looking image can require different denoising behavior depending on its timestep. The network therefore needs timestep information.

A simple learned embedding:

```python
self.time_embed = nn.Embedding(T, time_dim)
time_features = self.time_embed(t)
```

- `nn.Embedding(num_embeddings, embedding_dim)` maps integer timestep IDs to trainable vectors.
- Use sinusoidal timestep embeddings when you want a fixed, structured representation rather than a learned lookup table.
- The embedding is usually projected and injected into the denoiser's feature blocks.

A basic embedding alone does not make a good denoiser. The model architecture must actually use this information.

## 1.8 Build the denoiser

Start with a small convolutional model to verify the complete training pipeline. For larger image-generation tasks, U-Net-style architectures are common.

Useful building blocks:

| Function / layer | When to use it |
|---|---|
| `nn.Conv2d()` | Extracts local image features |
| `nn.GroupNorm()` | Normalizes feature maps; often works well with small batches |
| `nn.SiLU()` | Smooth activation function commonly used in diffusion networks |
| `nn.Linear()` | Projects timestep embeddings into feature dimensions |
| Residual block | Helps information and gradients pass through deeper networks |
| `nn.ConvTranspose2d()` or interpolation + convolution | Upsamples feature maps |
| `torch.cat()` | Combines encoder and decoder features through U-Net skip connections |

The denoiser commonly receives `(xt, t)` and returns a tensor with the same shape as `xt` when predicting noise.

```python
predicted_noise = model(xt, t)
```

Before training, test the shape:

```python
x = torch.randn(4, 1, 28, 28, device=device)
t = torch.randint(0, T, (4,), device=device)

prediction = model(x, t)
print(prediction.shape)  # Expected: (4, 1, 28, 28)
```

## 1.9 Loss and training loop

For the standard noise-prediction objective:

```python
import torch.nn.functional as F

predicted_noise = model(xt, t)
loss = F.mse_loss(predicted_noise, noise)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

**What each line does:**

- `F.mse_loss(predicted_noise, noise)`: measures the difference between predicted and actual noise.
- `optimizer.zero_grad()`: clears gradients from the previous update.
- `loss.backward()`: calculates gradients through the model.
- `optimizer.step()`: updates trainable parameters.

A minimal loop:

```python
model.train()

for images, _ in loader:
    images = images.to(device)

    noise = torch.randn_like(images)
    t = torch.randint(0, T, (images.shape[0],), device=device)

    alpha_bar_t = alphas_cumprod[t].view(-1, 1, 1, 1)
    noisy_images = (
        torch.sqrt(alpha_bar_t) * images
        + torch.sqrt(1 - alpha_bar_t) * noise
    )

    predicted_noise = model(noisy_images, t)
    loss = F.mse_loss(predicted_noise, noise)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

In a real implementation, make sure the schedule tensors are on the correct device and that the model receives timestep information in the format it expects.

## 1.10 Reverse process: generate a new image

Generation starts with random noise:

```python
x = torch.randn(num_images, channels, height, width, device=device)
```

Then the sampler moves backward through timesteps, using the model's predicted noise to estimate a less noisy sample.

A DDPM reverse step uses the current noisy sample, the predicted noise, and schedule values such as `beta_t`, `alpha_t`, and `alpha_bar_t`. The final step is handled differently because no additional random noise should be added after reaching timestep zero.

Important tools:

- `model.eval()` switches layers such as dropout and batch normalization into evaluation behavior.
- `torch.no_grad()` disables gradient tracking during inference.
- `torch.randn_like(x)` creates random noise for the stochastic reverse update.
- `reversed(range(T))` iterates from the last timestep to the first.

**Do not confuse the model with the sampler.** The model predicts noise; the sampler applies the reverse-process mathematics. Different schedulers can use the same denoiser weights.

## 1.11 Debugging checklist

| Symptom | What to inspect |
|---|---|
| Loss becomes `NaN` | Learning rate, input range, schedule values, device and dtype |
| Output shape is wrong | Convolution dimensions, downsampling/upsampling, skip connections |
| Generated image stays noisy | Reverse-step equation, timestep order, model prediction |
| Output is blurry | Training duration, model capacity, data quality and sampling configuration |
| CUDA device error | Ensure model, inputs, schedule tensors and noise share a compatible device |
| Model ignores timestep | Check embedding dimensions and where time features enter the network |

**First rule:** test shapes and one forward pass before starting a long training run. Then overfit a tiny batch to check whether the model can learn at all.

---

# Part 2 — Building Transformers from Scratch

## 2.1 First, understand the problem

A Transformer processes a sequence of vectors called tokens. It uses attention to let each token gather information from other tokens.

Examples:

- **Language model:** Tokens represent words or subwords.
- **Vision Transformer (ViT):** Tokens represent image patches.
- **Diffusion Transformer (DiT):** Tokens represent image patches, while timestep and possibly class/text information condition the network.

A Transformer is not one single layer. A typical block contains:

1. Attention: mixes information between tokens.
2. Feed-forward network (MLP): processes each token's representation.
3. Residual connections: preserve information and help optimization.
4. Normalization: stabilizes training.

<pre>
INPUT TOKENS
     |
POSITION INFORMATION
     |
     v
+---------------------------+
| Transformer Block         |
|                           |
| Normalization             |
|      ↓                    |
| Self-Attention            |
|      ↓                    |
| Residual Connection       |
|      ↓                    |
| Normalization             |
|      ↓                    |
| Feed-Forward Network      |
|      ↓                    |
| Residual Connection       |
+---------------------------+
     |
OUTPUT TOKENS
</pre>

## 2.2 How to think before writing code

Ask these questions in order:

1. **What is a token?** Decide what one sequence element represents.
2. **What is the embedding dimension?** Every token must become a vector of a consistent size, `D`.
3. **How does the model know token position?** Add positional information.
4. **Which attention is required?** Bidirectional attention for an encoder; causal attention for an autoregressive decoder.
5. **How many heads and blocks?** Choose model width, number of heads and depth.
6. **What should the output represent?** Class scores, next-token logits, reconstructed patches, or another target.
7. **What is the training objective?** Classification loss, next-token cross-entropy, diffusion noise loss, etc.

Do not choose architecture dimensions randomly. Make sure `D` is divisible by the number of attention heads.

## 2.3 Component-to-code map

| Stage | Why it is needed | Useful function / class |
|---|---|---|
| Tokenization | Converts raw text into token IDs | Hugging Face tokenizer |
| Token embedding | Converts IDs into vectors | `nn.Embedding()` |
| Image patch embedding | Converts image patches into vectors | `nn.Conv2d()` or `unfold()` + `nn.Linear()` |
| Position information | Gives sequence order or patch location | Learned `nn.Parameter`, sinusoidal encoding |
| Attention | Mixes information across tokens | `nn.MultiheadAttention()` or `F.scaled_dot_product_attention()` |
| Feed-forward network | Processes each token after attention | `nn.Linear()`, `nn.GELU()` |
| Normalization | Stabilizes hidden representations | `nn.LayerNorm()` |
| Residual connection | Adds a block's input to its output | `x = x + block(x)` |
| Transformer stack | Repeats the same block structure | `nn.TransformerEncoder()` or custom blocks |
| Output head | Converts hidden states into task outputs | `nn.Linear()` |
| Training objective | Compares output with target | `F.cross_entropy()` or task-specific loss |

## 2.4 Token embeddings and positional information

For text, token IDs are mapped to vectors:

```python
self.token_embedding = nn.Embedding(vocab_size, dim)
x = self.token_embedding(input_ids)
```

If `input_ids` has shape `(B, L)`, the output has shape `(B, L, D)`.

- `B`: batch size.
- `L`: sequence length.
- `D`: embedding dimension.

Attention alone does not inherently know the original order of tokens. Positional information gives the model information about where each token occurs.

A simple learned positional embedding:

```python
self.pos_embedding = nn.Parameter(
    torch.randn(1, max_seq_len, dim) * 0.02
)

x = x + self.pos_embedding[:, :x.size(1), :]
```

Use the same embedding dimension for token and positional vectors so they can be added.

Modern language models may use positional methods such as RoPE instead of learned absolute embeddings. Choose the method that matches the architecture you are implementing.

## 2.5 Self-attention: the core operation

Each token creates three representations:

- **Query (Q):** What information is this token looking for?
- **Key (K):** What information does this token offer?
- **Value (V):** What information should be passed along?

Attention compares queries with keys, converts the scores into weights, and uses those weights to combine values.

\[
Attention(Q,K,V)=softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
\]

The scaling factor prevents dot products from becoming excessively large as the key dimension increases.

A practical PyTorch option:

```python
attention = nn.MultiheadAttention(
    embed_dim=dim,
    num_heads=num_heads,
    batch_first=True
)

output, weights = attention(x, x, x)
```

When to use it:

- Use `nn.MultiheadAttention()` to build a standard attention layer without manually implementing Q, K and V.
- Use `F.scaled_dot_product_attention()` when implementing custom attention or when you want PyTorch's optimized attention kernels.
- Use a causal mask for autoregressive language-model training so a token cannot look at future tokens.
- Do not apply a causal mask to a standard bidirectional encoder unless the task requires it.

## 2.6 Multi-head attention: why multiple heads?

Instead of performing one attention operation, the model splits the representation into multiple heads. Each head can learn different relationships between tokens.

For `D = 512` and `8` heads, each head works with `64` dimensions.

Typical shape flow:

```text
Input:       (B, L, D)
Q, K, V:     (B, heads, L, head_dim)
Attention:   (B, heads, L, head_dim)
Merge heads: (B, L, D)
```

The dimensions must line up:

```python
assert dim % num_heads == 0
head_dim = dim // num_heads
```

## 2.7 Feed-forward network, normalization and residuals

A standard feed-forward network expands the hidden dimension, applies an activation, and projects back:

```python
self.mlp = nn.Sequential(
    nn.Linear(dim, 4 * dim),
    nn.GELU(),
    nn.Linear(4 * dim, dim)
)
```

- `nn.Linear()` performs learned projections.
- `nn.GELU()` adds non-linearity.
- `nn.LayerNorm(dim)` normalizes the feature dimension.
- Residual addition keeps the original representation available.

A pre-normalization block follows this general pattern:

```python
x = x + self.attention(self.norm1(x))
x = x + self.mlp(self.norm2(x))
```

This is a conceptual sketch. A complete block must also define the attention projections, masks, dropout if used, and the correct tensor shapes.

## 2.8 Build the Transformer stack

For a basic encoder, PyTorch provides:

```python
layer = nn.TransformerEncoderLayer(
    d_model=dim,
    nhead=num_heads,
    batch_first=True,
    norm_first=True
)

self.transformer = nn.TransformerEncoder(
    layer,
    num_layers=depth
)
```

Use `nn.TransformerEncoderLayer()` when a standard encoder block is sufficient. Build a custom block when you need architecture-specific behavior such as custom normalization, RoPE, gated MLPs, or special conditioning.

A decoder-only language model needs causal self-attention. A standard encoder stack is not a drop-in replacement for a causal decoder.

## 2.9 Output head and training objective

The output head depends on the task.

**Classification:** Convert a selected hidden representation into class logits.

```python
self.head = nn.Linear(dim, num_classes)
logits = self.head(pooled_output)
loss = F.cross_entropy(logits, labels)
```

**Next-token prediction:** Convert each sequence position into vocabulary logits.

```python
self.lm_head = nn.Linear(dim, vocab_size)
logits = self.lm_head(hidden_states)
```

For language modeling, shift the targets so each position predicts the next token. `F.cross_entropy()` is commonly used on the vocabulary logits and target token IDs.

**Important:** logits are raw scores. Do not apply `softmax()` before `F.cross_entropy()`; the loss function handles the required normalization internally.

## 2.10 Building a Vision Transformer (ViT)

A ViT converts an image into a sequence of patch tokens.

For an image `(B, C, H, W)`, a convolution with `kernel_size=patch_size` and `stride=patch_size` can create non-overlapping patches and project them into the embedding dimension.

```python
self.patch_embed = nn.Conv2d(
    in_channels=channels,
    out_channels=dim,
    kernel_size=patch_size,
    stride=patch_size
)

x = self.patch_embed(images)
x = x.flatten(2).transpose(1, 2)
```

Shape flow:

```text
Image:          (B, C, H, W)
Conv2d:         (B, D, H/P, W/P)
Flatten:        (B, D, number_of_patches)
Transpose:      (B, number_of_patches, D)
```

For a `28 × 28` image with `4 × 4` patches, the image dimensions are not divisible by four, so padding or a different patch size is required. For a `28 × 28` image with `7 × 7` patches, there are `16` patches.

After patch embedding, add positional information and pass the tokens through Transformer blocks.

## 2.11 Building a Diffusion Transformer (DiT)

A DiT uses Transformer blocks as the denoising network inside a diffusion process.

It combines the two ideas:

- Diffusion supplies the noisy image and timestep.
- The Transformer processes image patches as tokens.
- Conditioning can provide timestep and class or text information.
- The output is projected back into image-space patches.

Typical flow:

```text
Noisy image (xt) + timestep (t) + optional class/text
                     |
                     v
               Patch embedding
                     |
              Position information
                     |
              Transformer blocks
                     |
                Output projection
                     |
                Unpatchify
                     |
              Predicted noise
```

Useful components:

| Component | Typical implementation |
|---|---|
| Patch embedding | `nn.Conv2d()` with kernel and stride equal to patch size |
| Time embedding | Sinusoidal embedding + `nn.Linear()` or `nn.Embedding()` |
| Class embedding | `nn.Embedding(num_classes, dim)` |
| Text conditioning | Text encoder output + cross-attention or another conditioning mechanism |
| Transformer blocks | Custom attention + MLP blocks |
| Output projection | `nn.Linear(dim, patch_output_dim)` |
| Unpatchify | `view()`, `permute()`, `reshape()` |

A simple additive conditioning sketch:

```python
time_features = self.time_mlp(time_embedding(t))
class_features = self.class_embedding(labels)

condition = time_features + class_features
tokens = tokens + condition.unsqueeze(1)
```

This is one simple conditioning design, not a universal DiT implementation. More advanced DiT architectures use adaptive normalization and modulation rather than only adding one vector to every token.

## 2.12 Transformer debugging checklist

| Symptom | What to inspect |
|---|---|
| Attention dimension error | `dim % num_heads == 0` and Q/K/V shapes |
| Positional embedding mismatch | Sequence length and embedding dimension |
| Model sees future tokens | Causal mask direction and mask convention |
| Loss does not decrease | Target shift, labels, learning rate and data pipeline |
| Image patch output has wrong shape | Patch count, patch size and unpatchify ordering |
| CUDA memory grows quickly | Sequence length, batch size, attention implementation |
| Training is unstable | Normalization, initialization, learning rate and gradient scale |

**First rule:** print the shape after every major transformation: embedding, position addition, attention, MLP and output head.

---

# Part 3 — Fine-Tuning Pretrained Models

## 3.1 First, understand the problem

Pretraining gives a model broad knowledge. Fine-tuning adapts that model to a narrower task, dataset, style, or subject.

You usually do not need to train every parameter again. Full fine-tuning can be expensive, and aggressive training on a small dataset can cause overfitting or reduce general capabilities.

Parameter-efficient fine-tuning (PEFT) updates a small number of additional parameters while keeping most of the base model frozen.

Main approaches:

| Method | Main idea | Typical use |
|---|---|---|
| Full fine-tuning | Updates all or most model parameters | When compute and data justify it |
| LoRA | Adds trainable low-rank matrices to selected layers | Efficient LLM or diffusion adaptation |
| QLoRA | Loads the base model in low-bit precision and trains LoRA adapters | Large LLMs on limited GPU memory |
| DreamBooth | Teaches a diffusion model a specific subject or concept | Personalized image generation |
| Textual inversion | Learns an embedding for a new concept token | Lightweight concept personalization |

Do not treat LoRA, QLoRA and DreamBooth as interchangeable. LoRA and QLoRA describe parameter-efficient adaptation techniques; DreamBooth describes a subject-personalization training approach that can also be combined with LoRA.

## 3.2 How to think before fine-tuning

Before opening a training script, answer these questions:

1. **What should change?** Knowledge, response format, behavior, writing style, or visual identity?
2. **Is fine-tuning necessary?** If the model only needs access to changing documents, RAG may be a better solution.
3. **Which base model?** Choose one compatible with your task, license, hardware and framework.
4. **What data is available?** Check quality, quantity, duplicates, formatting and permissions.
5. **Which training method?** Full fine-tuning, LoRA, QLoRA, or a diffusion-specific approach.
6. **What hardware limit exists?** Decide precision, batch size, sequence length and memory optimizations.
7. **How will success be measured?** Define a baseline and evaluation examples before training.

Fine-tuning is not a substitute for fixing poor data or unclear task requirements.

## 3.3 LLM fine-tuning: component-to-code map

| Stage | Why it is needed | Useful function / class |
|---|---|---|
| Load tokenizer | Converts text to token IDs | `AutoTokenizer.from_pretrained()` |
| Load base model | Loads pretrained weights | `AutoModelForCausalLM.from_pretrained()` |
| Prepare dataset | Creates consistent training examples | `datasets.load_dataset()` or custom dataset |
| Format prompts | Creates the expected instruction/response structure | Dataset mapping function, chat template |
| Tokenize | Converts formatted text into model inputs | `tokenizer()` |
| Configure LoRA | Defines trainable low-rank adapters | `LoraConfig()` |
| Attach adapters | Applies PEFT to the base model | `get_peft_model()` |
| Train | Optimizes the selected parameters | `Trainer`, `SFTTrainer`, or custom loop |
| Evaluate | Checks whether adaptation improved the task | Evaluation dataset and task metrics |
| Save adapter | Stores the fine-tuned parameters | `model.save_pretrained()` |
| Reload adapter | Reuses the adapter with a compatible base model | `PeftModel.from_pretrained()` |

## 3.4 Step 1: load the tokenizer and base model

For a causal language model:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "your-base-model"

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto"
)
```

**How to choose:**

- Use `AutoTokenizer` to load the tokenizer associated with the base model.
- Use `AutoModelForCausalLM` for next-token generation models.
- Use `AutoModelForSequenceClassification` for classification tasks.
- Use `AutoModel` when you need hidden representations rather than a task-specific output head.
- `device_map="auto"` can distribute model layers across available devices when supported by the environment.

Check the model card for the correct architecture, tokenizer, license, context length and recommended loading method. Do not assume every model supports the same settings.

## 3.5 Step 2: prepare and format the dataset

For supervised instruction fine-tuning, each example normally contains an instruction and an expected response.

Example:

```python
{
    "instruction": "Explain what an API is.",
    "input": "",
    "output": "An API is an interface that allows software systems to communicate."
}
```

A formatting function converts examples into the text structure expected by the model:

```python
def format_example(example):
    return (
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Response:\n{example['output']}"
    )
```

For chat models, use the model's expected chat template when available:

```python
messages = [
    {"role": "user", "content": "Explain what an API is."},
    {"role": "assistant", "content": "An API allows software systems to communicate."}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False
)
```

**How to think about data quality:**

- Keep examples relevant to the task.
- Remove duplicates and malformed records.
- Ensure responses are accurate and consistent.
- Split training and evaluation data before training.
- Avoid placing evaluation examples in the training set.
- Decide whether loss should be calculated on the whole sequence or only on assistant responses. For instruction tuning, assistant-only loss is often useful.

## 3.6 Step 3: configure LoRA

LoRA freezes the original model weights and adds trainable low-rank matrices to selected layers.

Conceptually, a pretrained weight matrix receives a small trainable update:

\[
W' = W + \Delta W
\]

LoRA represents the update using two smaller matrices rather than training the full weight matrix.

Typical configuration:

```python
from peft import LoraConfig, TaskType, get_peft_model

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"]
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

What to understand:

- `r`: rank of the low-rank update. Higher rank means more adapter capacity and more trainable parameters.
- `lora_alpha`: scaling factor for the adapter update.
- `lora_dropout`: regularization applied to the LoRA path.
- `target_modules`: layers where adapters are inserted. Names depend on the base model architecture.
- `get_peft_model()`: wraps the model with PEFT adapters.

**Important:** `q_proj` and `v_proj` are common names, not universal names. Inspect the model's module names before choosing `target_modules`.

## 3.7 Step 4: QLoRA and memory management

QLoRA reduces the memory needed to load the base model by quantizing it, while training LoRA adapters.

A common 4-bit loading configuration:

```python
import torch
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
```

Pass this configuration when loading a compatible model:

```python
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)
```

Other memory tools:

| Setting / function | Why to use it |
|---|---|
| `load_in_4bit=True` | Reduces base-model weight memory |
| `bnb_4bit_quant_type="nf4"` | Uses a quantization format designed for normally distributed weights |
| `gradient_checkpointing_enable()` | Trades extra computation for lower activation memory |
| `gradient_accumulation_steps` | Simulates a larger effective batch across smaller batches |
| `fp16` / `bf16` | Uses lower-precision computation where supported |
| 8-bit optimizer | Can reduce optimizer-state memory |

For quantized training, follow the PEFT preparation steps supported by your library version, commonly including `prepare_model_for_kbit_training()`. Hardware and library support matter; do not copy a configuration without checking compatibility.

## 3.8 Step 5: train the model

A common Hugging Face workflow uses a trainer rather than writing every training-loop detail manually.

Typical training arguments include:

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=10,
    save_steps=100,
    fp16=True,
    gradient_checkpointing=True
)
```

Then use a compatible trainer, dataset and data collator:

```python
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator
)

trainer.train()
```

This is a workflow sketch. The dataset must already contain correctly tokenized inputs and labels, and the collator must pad and batch them correctly. For supervised fine-tuning, `trl.SFTTrainer` is another common option.

**How to think about training settings:**

- Start with a small batch that fits in memory.
- Use gradient accumulation if the desired effective batch is larger.
- Choose a learning rate appropriate for adapter training; do not assume one value fits every model and dataset.
- Monitor training and evaluation loss.
- Save checkpoints so a failed run does not erase all progress.
- Evaluate generations, not only loss.

## 3.9 Step 6: evaluate and save the adapter

Evaluation should answer whether the model actually performs the target task better.

Check:

- Does it follow the expected format?
- Are answers factually correct?
- Did it learn the desired behavior?
- Did it become repetitive or overly narrow?
- Does it still handle general examples reasonably well?

Save a PEFT adapter:

```python
model.save_pretrained("./my_adapter")
tokenizer.save_pretrained("./my_adapter")
```

Reload it with a compatible base model:

```python
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto"
)

model = PeftModel.from_pretrained(
    base_model,
    "./my_adapter"
)
```

An adapter is not usually a complete standalone model. Keep track of the exact base-model ID and revision used to train it.

## 3.10 Common LLM fine-tuning problems

| Symptom | What to inspect |
|---|---|
| CUDA out-of-memory | Quantization, sequence length, batch size, gradient checkpointing |
| Loss does not decrease | Labels, tokenization, learning rate, data formatting |
| Model repeats responses | Dataset quality, epochs, decoding settings and overfitting |
| Model ignores instructions | Prompt template, target formatting and training examples |
| Adapter has no effect | Correct base model, target modules and adapter loading |
| Evaluation is suspiciously good | Data leakage or overlap between train and evaluation sets |

---

# Part 4 — Fine-Tuning Diffusion Models

## 4.1 Understand the difference from LLM fine-tuning

Diffusion fine-tuning adapts an image-generation model. The training objective still depends on the diffusion model's prediction target, but the dataset and conditioning are image-generation specific.

Common goals:

- **Subject personalization:** Generate a particular person, object or character.
- **Style adaptation:** Learn a visual style.
- **Concept learning:** Associate a token or prompt with a visual concept.
- **Domain adaptation:** Adapt generation to a particular type of image.

For Stable Diffusion-style models, the pipeline commonly contains a text encoder, tokenizer, VAE, denoising network (often a U-Net), and scheduler.

## 4.2 Component-to-code map

| Component | Why it is needed | Common class / function |
|---|---|---|
| Load pipeline | Loads the pretrained generation components | `StableDiffusionPipeline.from_pretrained()` |
| Load images | Reads and transforms training images | `Dataset`, `DataLoader`, image transforms |
| VAE encoder | Converts images into latent representations | `pipe.vae.encode()` |
| Add noise | Creates noisy latent training inputs | `scheduler.add_noise()` |
| Text conditioning | Converts prompts into conditioning vectors | `pipe.tokenizer`, `pipe.text_encoder` |
| Denoiser | Predicts noise or another configured target | `pipe.unet()` |
| Training loss | Compares prediction with the configured target | `F.mse_loss()` or scheduler-specific objective |
| LoRA | Adds trainable adapters to selected layers | Diffusers/PEFT LoRA utilities |
| Scheduler | Controls the reverse sampling process | `DPMSolverMultistepScheduler` |
| Save adapter | Stores learned adapter weights | Diffusers LoRA save utilities |

## 4.3 How to think before training

1. Decide what the model must learn: a subject, style, or broader domain.
2. Choose a compatible pretrained checkpoint.
3. Curate images and captions. Quality, variety and accurate captions matter.
4. Decide whether to train the full denoiser or use LoRA.
5. Understand the model's latent representation and scheduler prediction type.
6. Set memory controls based on available hardware.
7. Evaluate with prompts that were not simply copied from training captions.

## 4.4 Load a pretrained diffusion pipeline

A typical inference pipeline:

```python
import torch
from diffusers import StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
).to("cuda")
```

Use `from_pretrained()` to load compatible pretrained components. Half precision can reduce memory use, but the GPU and model components must support the selected dtype.

Do not assume every diffusion checkpoint uses the same pipeline class. Some models require different pipeline classes or loading options.

## 4.5 Understand the latent training flow

Stable Diffusion-style models generally train the denoiser in latent space rather than directly on full-resolution RGB pixels.

Conceptual flow:

```text
Training image
     |
     v
VAE encoder
     |
     v
Clean latent
     |
Add scheduler noise at timestep t
     |
     v
Noisy latent + timestep + text conditioning
     |
     v
Denoiser (U-Net)
     |
     v
Predicted noise / configured prediction target
     |
Compare with target using training loss
```

The VAE reduces spatial dimensions, making denoising more computationally efficient.

Typical components:

- `pipe.vae.encode(images)` encodes images into a latent distribution.
- Sampling from the latent distribution gives the training latent.
- Apply the model's expected latent scaling factor.
- `scheduler.add_noise(latents, noise, timesteps)` adds noise according to the scheduler's training schedule.
- The text encoder creates prompt conditioning.
- `pipe.unet(noisy_latents, timesteps, encoder_hidden_states=...)` predicts the configured target.

**Important:** the correct target depends on the scheduler's prediction type. It may be epsilon/noise, velocity (`v_prediction`), or another parameterization. Match the target calculation to the model configuration.

## 4.6 DreamBooth: subject personalization

DreamBooth teaches a pretrained diffusion model to associate a subject with a unique identifier in a prompt.

Example prompt:

```text
a photo of sks person
```

- `sks` is an example identifier token.
- The class word, such as `person`, describes the broad category.
- Instance images show the specific subject.
- Class images can be used for prior preservation to reduce language drift and overfitting.

How to think:

- Use varied, clear images of the same subject.
- Avoid making every image nearly identical.
- Use prompts that identify the subject consistently.
- Consider prior-preservation loss when the training method supports it.
- Evaluate with different poses, backgrounds and lighting.

DreamBooth is a training approach, not a single PyTorch function.

## 4.7 Diffusion LoRA

Diffusion LoRA adds small trainable matrices to selected layers of the denoiser and sometimes other components, depending on the training setup.

The exact target modules depend on the model architecture and the Diffusers training script. Do not copy LLM target module names such as `q_proj` into a diffusion model without inspecting its modules.

After training, save the adapter and load it into a compatible pipeline using the appropriate Diffusers LoRA loading utilities.

```python
pipe.load_lora_weights(
    "./adapter_folder",
    weight_name="pytorch_lora_weights.safetensors"
)
```

The adapter must be compatible with the base model architecture and component configuration.

## 4.8 Sampling scheduler versus training scheduler

A scheduler controls how noise is added during training and/or how the reverse sampling process is performed.

For inference, a different scheduler can sometimes be configured from the existing scheduler settings:

```python
from diffusers import DPMSolverMultistepScheduler

pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config
)
```

Do not assume a scheduler change will improve every model or every output. Sampling quality depends on model compatibility, step count, guidance scale, scheduler settings and prompt.

## 4.9 Diffusion fine-tuning debugging

| Symptom | What to inspect |
|---|---|
| Subject is not recognizable | Image variety, captions, training duration and adapter strength |
| Outputs all look alike | Repetitive dataset, too many steps or overfitting |
| Style is too strong | Reduce adapter influence at inference |
| Training runs out of memory | Resolution, batch size, precision, checkpointing and optimizer |
| Generated image quality drops | Base checkpoint, latent scaling, prediction type and training configuration |
| Adapter does not load | Base-model compatibility, component names and adapter format |

Keep private training images and sensitive weights out of public repositories unless you have permission and have deliberately chosen to publish them.

---

# Part 5 — Practical Engineering Workflow

## 5.1 Before training any model

Use this checklist before spending GPU time:

- [ ] Confirm the dataset loads correctly.
- [ ] Print one batch and inspect its shape, dtype and value range.
- [ ] Confirm the model accepts the input.
- [ ] Run a forward pass and inspect the output shape.
- [ ] Calculate one loss value.
- [ ] Run one backward pass.
- [ ] Confirm gradients exist for the parameters that should train.
- [ ] Run a tiny overfit test.
- [ ] Save and reload a checkpoint or adapter.
- [ ] Run inference after training.

## 5.2 Tensor debugging functions worth knowing

| Function | What it helps you inspect or do |
|---|---|
| `tensor.shape` | Check dimensions |
| `tensor.dtype` | Check data type |
| `tensor.device` | Check CPU/GPU placement |
| `tensor.min()` / `tensor.max()` | Inspect value range |
| `tensor.mean()` / `tensor.std()` | Inspect distribution |
| `.view()` | Reshape when the memory layout permits |
| `.reshape()` | Reshape with a copy if required |
| `.flatten()` | Collapse dimensions |
| `.transpose()` | Swap two dimensions |
| `.permute()` | Reorder multiple dimensions |
| `torch.cat()` | Concatenate tensors along an existing dimension |
| `torch.stack()` | Add a new dimension and stack tensors |
| `.to(device)` | Move tensor or model to a device |
| `.contiguous()` | Make memory layout contiguous when required |

## 5.3 Training and inference modes

These are not interchangeable:

```python
model.train()       # Training behavior
model.eval()        # Evaluation/inference behavior

with torch.no_grad():
    output = model(inputs)
```

- `model.train()` enables training behavior for modules such as dropout.
- `model.eval()` switches modules such as dropout and batch normalization to evaluation behavior.
- `torch.no_grad()` prevents gradient tracking and reduces inference memory use.
- `torch.inference_mode()` can provide additional inference optimizations when its restrictions are suitable.

Use `optimizer.zero_grad()`, `loss.backward()` and `optimizer.step()` in the training update. Do not run normal inference with gradient tracking unless you specifically need gradients.

## 5.4 How to choose the right tool at the right moment

| Your immediate problem | Start with |
|---|---|
| Need to load and batch image data | `Dataset`, `DataLoader`, `torchvision.transforms` |
| Need random Gaussian noise | `torch.randn_like()` |
| Need random integer timesteps | `torch.randint()` |
| Need cumulative schedule values | `torch.cumprod()` |
| Need to compare predictions | `torch.nn.functional.mse_loss()` |
| Need token IDs to vectors | `nn.Embedding()` |
| Need image patches to vectors | `nn.Conv2d()` |
| Need attention | `nn.MultiheadAttention()` or `F.scaled_dot_product_attention()` |
| Need a standard Transformer encoder | `nn.TransformerEncoderLayer()` |
| Need model optimization | `torch.optim.AdamW()` |
| Need pretrained LLM loading | `AutoModelForCausalLM.from_pretrained()` |
| Need low-rank adapters | `LoraConfig()`, `get_peft_model()` |
| Need low-bit model loading | `BitsAndBytesConfig()` |
| Need diffusion inference | Diffusers pipeline and scheduler |
| Need to inspect tensor mismatch | `.shape`, `.dtype`, `.device` |

## 5.5 The engineering mindset

When building a model, do not ask only, "Which code should I copy?"

Ask:

1. What enters this component?
2. What should come out?
3. What shape should the output have?
4. Which parameters should be trainable?
5. What target or objective tells the model whether it is correct?
6. How can I test this component independently?
7. If the output is wrong, which stage could have caused it?

**Build one component at a time. Verify its input and output. Then connect it to the next component.**

That is how you move from following tutorials to building deep-learning systems independently.

---

# Quick Reference — Important Distinctions

| Concept | Remember |
|---|---|
| Diffusion model | Learns a denoising task and uses a sampler to generate data |
| Transformer | Processes token sequences using attention and feed-forward blocks |
| ViT | Uses image patches as Transformer tokens |
| DiT | Uses Transformer blocks as the denoiser in a diffusion model |
| LoRA | Trains small low-rank adapters while freezing most base weights |
| QLoRA | Combines quantized base-model loading with LoRA training |
| DreamBooth | Personalizes a diffusion model around a subject or concept |
| Training scheduler | Defines the noise process / training parameterization |
| Sampling scheduler | Defines how inference steps move through the reverse process |
| Model | Learns the prediction |
| Loss | Measures prediction error |
| Optimizer | Updates trainable parameters |
| Evaluation | Checks whether the trained model actually performs the task |

