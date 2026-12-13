# Photorealistic Subject Personalization with DreamBooth LoRA (SD 1.5)

An end-to-end diffusion fine-tuning pipeline that personalizes a photorealistic **Stable Diffusion 1.5** checkpoint (`Realistic_Vision_V5.1_noVAE`) using **DreamBooth + LoRA** on a single 15 GB Google Colab T4 GPU. From just 6 reference images, the pipeline produces a lightweight (~3–15 MB) `.safetensors` adapter capable of generating sharp, photorealistic portraits across different scenes, lighting conditions, and even different SD 1.5 base models.

---

## Key Engineering Highlights

* **Low-VRAM Training (~8–9 GB VRAM):** Combined `fp16` mixed precision, `8-bit Adam` (`bitsandbytes`), and `gradient_checkpointing` to fine-tune Stable Diffusion cleanly within a free T4 GPU memory budget without OOM errors.
* **Lightweight, Portable Adapter:** Saves only the low-rank adaptation weights (`pytorch_lora_weights.safetensors`) rather than duplicating the ~4 GB base checkpoint.
* **Cross-Checkpoint Transferability:** Verified plug-and-play inference by loading the trained LoRA onto a different SD 1.5 base model (`emilianJR/epiCRealism`) and tuning `cross_attention_kwargs={"scale": 1.05}` to balance facial likeness against the new model's lighting and texture style.
* **Inference & Scheduler Tuning:** Configured `DPMSolverMultistepScheduler` (`dpmsolver++` with Karras sigmas) and `512×768` portrait aspect ratios to maximize facial pixel density and sharpness.

---

## How It Works (Key Concepts)

* **Instance vs. Class:** In DreamBooth, the **instance** is the specific, unique subject being taught to the model, while the **class** is the general category (`man`).
* **Rare Trigger Token (`sks`):** The training prompt `"a photo of sks man"` binds the rare single token `sks` to the specific subject instance. Because `sks` carries minimal prior visual bias in CLIP's text encoder, the LoRA can cleanly associate it with the subject's features without overwriting the general concept of `man`.
* **LoRA Scaling (`cross_attention_kwargs`):** Controls how strongly the adapter influences the base UNet during inference (`0.85–0.95` on the original base model; `1.05–1.1` when transferring to a different SD 1.5 checkpoint).

---

## Tech Stack & Hardware

| Component | Details |
| :--- | :--- |
| **Frameworks** | PyTorch, Hugging Face `diffusers`, `peft`, `accelerate`, `transformers`, `bitsandbytes` |
| **Training Base Model** | `SG161222/Realistic_Vision_V5.1_noVAE` |
| **Cross-Model Test** | `emilianJR/epiCRealism` |
| **Hardware** | Google Colab NVIDIA T4 GPU (15 GB VRAM) |
| **Training Time** | ~10–12 minutes (500 steps) |

---

## Training Configuration

* **Dataset:** 6 curated images with varied angles, outfits, and lighting conditions.
* **Instance Prompt:** `"a photo of sks man"`
* **Resolution:** `512×512`
* **Steps & Optimizer:** `500` steps, constant learning rate `1e-4`, batch size `1`, `8-bit Adam`, `fp16` mixed precision.

```bash
accelerate launch train_dreambooth_lora.py \
  --pretrained_model_name_or_path="SG161222/Realistic_Vision_V5.1_noVAE" \
  --instance_data_dir="/content/my_photos" \
  --output_dir="/content/my_lora_output" \
  --instance_prompt="a photo of sks man" \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=1 \
  --checkpointing_steps=250 \
  --learning_rate=1e-4 \
  --lr_scheduler="constant" \
  --lr_warmup_steps=0 \
  --max_train_steps=500 \
  --mixed_precision="fp16" \
  --use_8bit_adam \
  --gradient_checkpointing \
  --seed=42
```

---

## Reusing the Trained `.safetensors` File (Inference)

Once trained, no retraining is required. Load any compatible SD 1.5 checkpoint and attach the saved `.safetensors` weights:

```python
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# 1. Load base model (Realistic Vision for best likeness, or epiCRealism for candid lighting)
pipe = StableDiffusionPipeline.from_pretrained(
    "SG161222/Realistic_Vision_V5.1_noVAE",
    torch_dtype=torch.float16,
    safety_checker=None
).to("cuda")

# 2. Configure DPM++ Karras scheduler
pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    use_karras_sigmas=True,
    algorithm_type="dpmsolver++"
)

# 3. Attach trained LoRA weights
pipe.load_lora_weights(".", weight_name="pytorch_lora_weights.safetensors")

# 4. Generate
prompt = "RAW photo, close-up portrait of sks man wearing a black leather jacket, mountain road at sunset, 85mm lens, f/1.8, sharp focus, natural lighting"
negative_prompt = "cartoon, anime, 3d render, blurry, deformed, bad anatomy, low quality, plastic skin"

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    width=512,
    height=768,
    num_inference_steps=35,
    guidance_scale=7.0,
    cross_attention_kwargs={"scale": 0.95}
).images[0]

image.save("output.png")
```

---

## Key Observations & Troubleshooting

* **Facial Sharpness in SD 1.5:** Wide `512×512` shots allocate too few pixels to the face, causing soft or distorted features. Switching to `512×768` close-up portrait framing dramatically improves eye and skin detail.
* **Scheduler Compatibility:** `Realistic_Vision_V5.1_noVAE` defaults to `algorithm_type="deis"`, which raises a `ValueError` with `DPMSolverMultistepScheduler` unless `algorithm_type="dpmsolver++"` is explicitly passed.
* **Cross-Model Trade-off:** Loading the LoRA on `epiCRealism` produces rawer film grain and night lighting, but requires increasing `scale` from `0.9` to `1.05` to preserve facial likeness.

---

## Privacy Note

Personal training images (`my_photos/`) and trained adapter weights (`*.safetensors`) are excluded via `.gitignore` to protect personal likeness and keep the repository lightweight.
