#!/usr/bin/env python3
"""Fine-tune directed-relation-conditioned RGBA layers (OneHOI adaptation)."""
import argparse
import json
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader

from qwen_image_21 import QwenImage21Pipeline, inject_lora, extract_trainable_state_dict, save_safetensors
from qwen_image_21.layer_dataset import LayerRelationDataset
from qwen_image_21.relations import RelationEncoder, encode_relations


def first(batch):
    return batch[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--metadata', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--old-root')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--relation-filename', default='layout_relation.json')
    p.add_argument('--bbox-scale', type=float, default=1000.)
    p.add_argument('--max-pixels', type=int, default=262144)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--rank', type=int, default=64)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--gradient-accumulation-steps', type=int, default=1)
    p.add_argument('--max-role-tokens', type=int, default=32)
    p.add_argument('--layout-dropout', type=float, default=.25)
    p.add_argument('--relation-dropout', type=float, default=.25)
    p.add_argument('--prompt-dropout', type=float, default=.30)
    p.add_argument('--dtype', choices=['bf16', 'fp32'], default='bf16')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', help='Accelerate state directory from a previous checkpoint')
    p.add_argument('--preflight', action='store_true', help='Validate all data without loading model weights')
    args = p.parse_args()
    if any(not 0 <= getattr(args, name) <= 1 for name in ('layout_dropout', 'relation_dropout', 'prompt_dropout')):
        p.error('dropout probabilities must be in [0, 1]')
    if min(args.epochs, args.rank, args.gradient_accumulation_steps, args.max_role_tokens) < 1 or (args.max_steps is not None and args.max_steps < 1):
        p.error('epochs, rank, accumulation, token budget and max-steps must be positive')
    data = LayerRelationDataset(args.metadata, args.data_root, old_root=args.old_root,
        relation_filename=args.relation_filename, bbox_scale=args.bbox_scale, max_pixels=args.max_pixels)
    if args.preflight:
        for i in range(len(data)):
            data[i]
        print(f'Validated {len(data)} layer samples including RGBA images and relations')
        return
    # Fail before loading large weights on missing/invalid relation annotations.
    for i in range(len(data)):
        data.annotation(i)
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps)
    set_seed(args.seed)
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    pipe = QwenImage21Pipeline.from_pretrained(args.model_dir, device=accelerator.device, torch_dtype=dtype)
    pipe.vae.requires_grad_(False).eval()
    pipe.text_encoder.requires_grad_(False).eval()
    pipe.dit = inject_lora(pipe.dit, rank=args.rank, alpha=args.rank, upcast_dtype=dtype)
    # Add after LoRA injection so the encoder remains trainable and is checkpointed with the DiT.
    context_dim = pipe.dit.txt_in.in_layer.in_features
    pipe.dit.relation_encoder = RelationEncoder(context_dim).to(device=accelerator.device, dtype=dtype)
    optimizer = torch.optim.AdamW([v for v in pipe.dit.parameters() if v.requires_grad], lr=args.learning_rate)
    loader = DataLoader(data, batch_size=1, shuffle=True, collate_fn=first)
    pipe.dit, optimizer, loader = accelerator.prepare(pipe.dit, optimizer, loader)
    out = Path(args.output_dir)
    if accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'config.json').write_text(json.dumps(vars(args) | {'context_dim': context_dim}, indent=2))
    step, start_epoch = 0, 0
    if args.resume:
        previous = json.loads((Path(args.resume).parent / 'config.json').read_text())
        for key in ('rank', 'context_dim', 'dtype', 'gradient_accumulation_steps', 'metadata', 'data_root'):
            current = context_dim if key == 'context_dim' else getattr(args, key)
            if previous[key] != current:
                raise ValueError(f'Resume configuration mismatch: {key}')
        accelerator.load_state(args.resume)
        state = json.loads((Path(args.resume) / 'progress.json').read_text())
        if not state['epoch_complete']:
            raise ValueError('Resume requires an epoch-boundary checkpoint; this checkpoint stopped mid-epoch')
        step, start_epoch = state['step'], state['next_epoch']
    for epoch in range(start_epoch, args.epochs):
        pipe.dit.train()
        batches_done = 0
        for sample in loader:
            if args.max_steps is not None and step >= args.max_steps:
                break
            with accelerator.accumulate(pipe.dit):
                # Object labels always survive, even if all sampled modalities drop.
                condition = encode_relations(pipe, sample['graph'],
                    layout_enabled=torch.rand(()).item() >= args.layout_dropout,
                    object_only=torch.rand(()).item() < args.relation_dropout,
                    max_role_tokens=args.max_role_tokens)
                prompt = '' if torch.rand(()).item() < args.prompt_dropout else sample['prompt']
                loss = pipe.compute_training_loss(sample['image'], prompt, sample['edit_image'],
                    relation_condition=condition, use_flex_attention=False, use_gradient_checkpointing=True)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(pipe.dit.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            batches_done += 1
            if accelerator.sync_gradients:
                step += 1
                accelerator.print(f'epoch={epoch + 1} step={step} loss={loss.item():.6f}')
        checkpoint = out / f'step-{step}'
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            checkpoint.mkdir(parents=True, exist_ok=True)
            save_safetensors(extract_trainable_state_dict(accelerator.unwrap_model(pipe.dit)), checkpoint / 'adapter.safetensors')
            (checkpoint / 'config.json').write_text((out / 'config.json').read_text())
        accelerator.save_state(str(checkpoint / 'state'))
        if accelerator.is_main_process:
            # Resume is at epoch boundary; max-step termination may end a partial epoch.
            (checkpoint / 'state/progress.json').write_text(json.dumps({'step': step, 'next_epoch': epoch + 1, 'epoch_complete': batches_done == len(loader)}))
        if args.max_steps is not None and step >= args.max_steps:
            break


if __name__ == '__main__':
    main()
