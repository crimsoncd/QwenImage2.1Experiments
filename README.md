# Standalone Qwen-Image-2.1

Clean, self-contained inference and training codebase for **Qwen-Image-2.1** (4-channel RGBA Text-to-Image and Image Editing) with **zero dependency on `diffsynth` or `diffusers`**.

## Project Layout

```
qwen_image_raw/
├── qwen_image_21/
│   ├── __init__.py       # Public exports
│   ├── weights.py        # Local safetensors/config loading & saving
│   ├── attention.py      # FlexAttention / PyTorch SDPA & gradient checkpointing
│   ├── dit.py            # QwenImage21DiT (32-layer single-stream block-causal DiT + 3D RoPE)
│   ├── vae.py            # QwenImage21VAE (64-channel RGBA causal 3D VAE with tiling)
│   ├── text_encoder.py   # QwenImage21TextEncoder (Qwen3-VL pre-norm hidden-state extractor)
│   ├── scheduler.py      # QwenImage21FlowMatchScheduler (dynamic exponential shifting)
│   ├── lora.py           # DiffSynth/PEFT-compatible LoRA injection, fusion & extraction
│   ├── pipeline.py       # QwenImage21Pipeline (inference + Flow-Matching SFT training loss)
│   └── dataset.py        # QwenImage21Dataset (.json / .jsonl / .csv, RGBA + edit_image)
├── inference.py          # Standalone CLI for T2I, Image Editing, and LoRA inference
├── train.py              # Standalone Accelerate training CLI (LoRA & full fine-tuning)
└── README.md
```

## Quick Start: Inference

### Text-to-Image (RGBA with transparency)

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python inference.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --prompt "This is an RGBA image with transparency. A cute cartoon dragon sticker. The image has alpha channel and the background is transparent." \
  --width 1024 --height 1024 --steps 40 --seed 1437 \
  --output outputs/dragon.png
```

### Image Editing

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python inference.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --prompt "Add a red wizard hat to the dragon, keeping the transparent background." \
  --edit-image outputs/dragon.png \
  --width 1024 --height 1024 --steps 40 --seed 42 \
  --output outputs/dragon_hat.png
```

### Inference with a LoRA Checkpoint

Compatible with LoRA `.safetensors` checkpoints trained either by this repo's `train.py` or by `DiffSynth-Studio`:

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python inference.py \
  --lora path/to/epoch-4.safetensors --lora-alpha 1.0 \
  --prompt "..." --edit-image ref.png --width 512 --height 512 --output out.png
```

For tighter GPU memory budgets, pass `--cpu-offload` and/or `--no-flex-attention` (uses per-segment SDPA without building a block mask).

## Quick Start: Training

### LoRA Training (Image Editing or T2I)

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/python train.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --dataset-base-path /path/to/dataset \
  --dataset-metadata-path /path/to/metadata.json \
  --max-pixels 262144 \
  --dataset-repeat 10 \
  --mode lora --lora-rank 32 \
  --learning-rate 1e-4 --num-epochs 5 \
  --output-dir ./outputs/lora_run
```

### Multi-GPU / Full DiT Fine-Tuning

```bash
/remote-home/Zhangkaile/miniconda3/envs/JoyNew/bin/accelerate launch train.py \
  --model-dir /remote-home/Zhangkaile/models/Qwen-Image-2.1 \
  --dataset-base-path /path/to/dataset \
  --dataset-metadata-path /path/to/metadata.json \
  --mode full --learning-rate 1e-5 --num-epochs 2 \
  --output-dir ./outputs/full_run
```

## Customization Points

- **Attention / Intervention Hooks (`qwen_image_21/dit.py`)**: Pass `controller_fn` and `controller_block` into `pipe(...)` or `pipe.predict_velocity(...)` to inject per-block `delta_hidden` edits or a FlexAttention `score_mod`.
- **Prompt Templates & Conditioning (`qwen_image_21/pipeline.py`)**: Edit `SYS_PROMPT`, `PROMPT_TEMPLATE_T2I`, `PROMPT_TEMPLATE_TI2I`, or `encode_prompt()`.
- **Noise Schedule (`qwen_image_21/scheduler.py`)**: Modify `calculate_shift()`, `set_timesteps()`, or `_compute_training_weights()`.
- **Training Loss (`qwen_image_21/pipeline.py`)**: Modify `compute_training_loss()` (e.g., per-channel weighting, alpha loss, timestep sampling).


## Relation-conditioned layer generation (OneHOI adaptation)

See [architecture, dataset conventions, training and inference](docs/OneHOI.md).
New entry points: `train_onehoi.py` and `inference_onehoi.py`.

Dataset evaluation: `test_onehoi.py` starts each case from `background.png`,
generates layers in order, composites predictions within their bounding boxes,
and saves a three-row step visualization. See the dataset evaluation section in
[docs/OneHOI.md](docs/OneHOI.md) for commands and outputs.
