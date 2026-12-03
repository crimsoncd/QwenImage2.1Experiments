#!/usr/bin/env python3
"""Generate a single RGBA layer from a scene reference and directed layout."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from safetensors.torch import load_file
from qwen_image_21 import QwenImage21Pipeline, inject_lora
from qwen_image_21.layer_dataset import validate_layout
from qwen_image_21.relations import RelationEncoder, encode_relations


def load_pipeline(model_dir, checkpoint, device="cuda"):
    """Load the complete OneHOI adapter once for single-image or dataset inference."""
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / 'config.json').read_text())
    dtype = torch.bfloat16 if config['dtype'] == 'bf16' else torch.float32
    pipe = QwenImage21Pipeline.from_pretrained(model_dir, device=device, torch_dtype=dtype)
    pipe.dit = inject_lora(pipe.dit, rank=config['rank'], alpha=config['rank'], upcast_dtype=dtype)
    pipe.dit.relation_encoder = RelationEncoder(config['context_dim']).to(device=device, dtype=dtype)
    state = load_file(str(checkpoint / 'adapter.safetensors'))
    expected = {name for name, value in pipe.dit.named_parameters() if value.requires_grad}
    if set(state) != expected:
        raise ValueError(f'checkpoint mismatch: missing={expected - set(state)}, extra={set(state) - expected}')
    pipe.dit.load_state_dict(state, strict=False)
    for model in (pipe.dit, pipe.vae, pipe.text_encoder):
        model.eval().requires_grad_(False)
    return pipe, config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--checkpoint', required=True, help='step-N directory')
    p.add_argument('--reference', required=True, nargs='+')
    p.add_argument('--relations', required=True)
    p.add_argument('--target-order', required=True, type=int)
    p.add_argument('--prompt', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--width', type=int, default=512)
    p.add_argument('--height', type=int, default=512)
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.width % 32 or args.height % 32 or min(args.width, args.height, args.steps) < 1:
        p.error('dimensions must be positive multiples of 32 and steps positive')
    pipe, config = load_pipeline(args.model_dir, args.checkpoint, args.device)
    graph = validate_layout(json.loads(Path(args.relations).read_text()), args.target_order, config['bbox_scale'])
    condition = encode_relations(pipe, graph, max_role_tokens=config['max_role_tokens'])
    references = []
    for path in args.reference:
        with Image.open(path) as image:
            references.append(image.convert('RGBA').resize((args.width, args.height), Image.Resampling.BILINEAR))
    result = pipe(prompt=args.prompt, edit_image=references, height=args.height, width=args.width,
                  seed=args.seed, num_inference_steps=args.steps, relation_condition=condition,
                  use_kv_cache=False, use_flex_attention=False)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == '__main__':
    main()
