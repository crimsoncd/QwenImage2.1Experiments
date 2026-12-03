#!/usr/bin/env python3
"""Evaluate a dataset autoregressively, with one visualization per case."""
import argparse
import json
from pathlib import Path

from PIL import Image
from inference_onehoi import load_pipeline
from qwen_image_21.layer_dataset import LayerRelationDataset
from qwen_image_21.layer_evaluation import collect_cases, run_case
from qwen_image_21.relations import encode_relations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--checkpoint', required=True, help='OneHOI step-N directory')
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--old-root', help='Old absolute data-root prefix in metadata')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--relation-filename', default='layout_relation.json')
    parser.add_argument('--background-filename', default='background.png')
    parser.add_argument('--case', action='append', help='Select relative case folder; repeat for multiple cases')
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cell-size', type=int, default=320)
    parser.add_argument('--preflight', action='store_true', help='Validate annotations and backgrounds without loading weights')
    args = parser.parse_args()
    if min(args.width, args.height, args.steps) <= 0 or args.width % 32 or args.height % 32 or args.cell_size < 32:
        parser.error('width/height must be positive multiples of 32; steps > 0; cell-size >= 32')
    if Path(args.background_filename).name != args.background_filename:
        parser.error('background-filename must be a filename within each case')
    config = json.loads((Path(args.checkpoint) / 'config.json').read_text())
    dataset = LayerRelationDataset(args.metadata, args.data_root, old_root=args.old_root,
        relation_filename=args.relation_filename, bbox_scale=config['bbox_scale'])
    cases = collect_cases(dataset, args.case)
    output = Path(args.output_dir).resolve()
    # Check all cases before expensive model loading; never consume GT or later stepNN images.
    for case, samples in cases.items():
        folder = samples[0]['folder']
        destination = output / case
        if destination == folder or folder in destination.parents:
            raise ValueError('outputs must not be inside an input case directory')
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(f'output case is not empty: {destination}; choose a fresh output-dir')
        with Image.open(folder / args.background_filename) as background:
            background.load()
    print(f'Validated {len(cases)} cases, {sum(map(len, cases.values()))} layers')
    if args.preflight:
        return
    pipe, config = load_pipeline(args.model_dir, args.checkpoint, args.device)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'run_config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')

    def predict(sample, reference, seed):
        condition = encode_relations(pipe, sample['graph'], max_role_tokens=config['max_role_tokens'])
        return pipe(prompt=sample['prompt'], edit_image=[reference], height=args.height, width=args.width,
                    seed=seed, num_inference_steps=args.steps, relation_condition=condition,
                    use_kv_cache=False, use_flex_attention=False)

    for case, samples in cases.items():
        print(f'Generating {case}: {len(samples)} layers', flush=True)
        with Image.open(samples[0]['folder'] / args.background_filename) as image:
            background = image.convert('RGBA').resize((args.width, args.height), Image.Resampling.BILINEAR)
        run_case(case, samples, background, output / case, predict, seed=args.seed, cell_size=args.cell_size)
        print(f'Saved {output / case / "visualization.png"}', flush=True)


if __name__ == '__main__':
    main()
