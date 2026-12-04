#!/usr/bin/env python3
"""Controlled single-layer relation ablations and checkpoint diagnostics."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import torch
from PIL import Image

from inference_onehoi import load_pipeline
from qwen_image_21.layer_dataset import LayerRelationDataset, validate_layout
from qwen_image_21.relations import encode_relations
from qwen_image_21.relation_diagnostics import (condition_report, image_metrics,
    parameter_report, run_diagnostic, save_comparison)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('model-dir', 'checkpoint', 'metadata', 'data-root', 'case', 'output-dir'):
        p.add_argument('--'+flag, required=True)
    p.add_argument('--old-root')
    p.add_argument('--target-order', type=int, default=2)
    p.add_argument('--relation-filename', default='layout_relation.json')
    p.add_argument('--relations', help='Override control layout (use original, unmodified relations)')
    p.add_argument('--reference', nargs='+', help='Fixed image(s), e.g. prior run step02_reference.png; default: metadata edit_image')
    p.add_argument('--prompt-file', help='Optional exact prompt override, recorded in report')
    p.add_argument('--variant-layout', action='append', default=[], metavar='NAME=JSON', help='Additional condition-only variant; reference/prompt stay fixed')
    p.add_argument('--compare-checkpoint', help='Earlier step-N directory for actual parameter differences')
    p.add_argument('--seeds', type=int, nargs='+', default=[42])
    p.add_argument('--steps', type=int, default=40)
    p.add_argument('--width', type=int, default=512)
    p.add_argument('--height', type=int, default=512)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.steps < 2 or min(args.width, args.height) <= 0 or args.width % 32 or args.height % 32:
        p.error('steps >= 2; width/height must be positive multiples of 32')
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        p.error('seeds must be distinct nonnegative integers')
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        p.error('output directory must be empty; use a fresh directory')
    config = json.loads((Path(args.checkpoint)/'config.json').read_text())
    dataset = LayerRelationDataset(args.metadata, args.data_root, old_root=args.old_root,
        relation_filename=args.relation_filename, bbox_scale=config['bbox_scale'])
    candidates = []
    folder = (dataset.base / args.case).resolve()
    for index, row in enumerate(dataset.items):
        if dataset.resolve(row['image']).parent.resolve() != folder:
            continue
        graph = dataset.annotation(index)
        if graph['orders'][graph['target_index']] == args.target_order:
            candidates.append((row, graph))
    if len(candidates) != 1:
        p.error(f'expected one metadata sample for case/order; found {len(candidates)}')
    row, graph = candidates[0]
    if args.relations:
        graph = validate_layout(json.loads(Path(args.relations).read_text()), args.target_order, config['bbox_scale'])
    if not graph['edges']:
        p.error('control has no relations; supply the original layout using --relations')
    variants = {}
    for spec in args.variant_layout:
        name, sep, path = spec.partition('=')
        if not sep or not re.fullmatch(r'[A-Za-z0-9_-]+', name) or name in {'on','off','objects_only','on_repeat'} or name in variants:
            p.error('variant-layout must be UNIQUE_NAME=PATH, using letters/digits/_/- and no reserved mode names')
        variants[name] = validate_layout(json.loads(Path(path).read_text()), args.target_order, config['bbox_scale'])
    paths = args.reference or row.get('edit_image')
    if isinstance(paths, str):
        paths = [paths]
    if not paths:
        p.error('supply --reference or metadata edit_image')
    references = []
    for path in paths:
        resolved = Path(path) if args.reference else dataset.resolve(path)
        with Image.open(resolved) as image:
            references.append(image.convert('RGBA').resize((args.width, args.height), Image.Resampling.BILINEAR))
    prompt = Path(args.prompt_file).read_text() if args.prompt_file else row['prompt']
    out.mkdir(parents=True, exist_ok=True)
    for i, reference in enumerate(references):
        reference.save(out/f'reference_{i}.png')
    pipe, config = load_pipeline(args.model_dir, args.checkpoint, args.device)
    print('Loaded checkpoint; collecting parameter and condition diagnostics', flush=True)
    conditions = {'on': encode_relations(pipe, graph, max_role_tokens=config['max_role_tokens']),
                  'objects_only': encode_relations(pipe, graph, object_only=True, max_role_tokens=config['max_role_tokens']),
                  'off': None}
    for label, variant in variants.items():
        conditions[label] = encode_relations(pipe, variant, max_role_tokens=config['max_role_tokens'])
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    manifest = dict(arguments=vars(args), checkpoint_config=config, revision=revision,
                    torch_version=torch.__version__, cuda_version=torch.version.cuda,
                    device=str(pipe.device), prompt=prompt, graph=graph, variant_graphs=variants,
                    cfg_scale=1.0, kv_cache=False, flex_attention=False,
                    control_bbox=graph['boxes'][graph['target_index']],
                    note='Reference/prompt/bbox for metrics are fixed for all modes; no compositing or GT required. '
                         'objects_only is all is_related=false; off removes the entire branch. '
                         'Image differences and velocity sensitivity are not relation accuracy metrics.')
    (out/'inputs.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (out/'parameters.json').write_text(json.dumps(parameter_report(pipe, args.compare_checkpoint), indent=2, allow_nan=False))
    reports = {label: condition_report(pipe, condition) for label,condition in conditions.items()}
    (out/'conditions.json').write_text(json.dumps(reports, indent=2, allow_nan=False))
    runs = {}
    for seed in args.seeds:
        print(f'Seed {seed}: running {len(conditions)} trajectories and shared-latent probes', flush=True)
        destination = out/f'seed-{seed}'
        destination.mkdir()
        images, report = run_diagnostic(pipe, prompt, references, conditions, height=args.height,
            width=args.width, steps=args.steps, seed=seed, box=manifest['control_bbox'])
        for label,image in images.items():
            image.save(destination/f'{label}.png')
        report['image_differences_vs_on'] = {label: image_metrics(images['on'],image) for label,image in images.items()}
        (destination/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        save_comparison(images, destination/'comparison.png')
        runs[str(seed)] = report
    summary = dict(runs=runs, gate=json.loads((out/'parameters.json').read_text())['gate'],
        send_back=['inputs.json','parameters.json','conditions.json','summary.json','seed-*/comparison.png'],
        interpretation='Compare alternative velocity relative_l2 against on_repeat at each fixed latent. '
                       'off sensitivity tests the whole branch; objects_only tests relational versus object conditioning. '
                       'No universal numeric threshold establishes semantic control. A small gate does not disable the branch.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(f'Done. Send back JSON reports and seed-*/comparison.png from {out}', flush=True)


if __name__ == '__main__':
    main()
