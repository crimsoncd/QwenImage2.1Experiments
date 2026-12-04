"""Autoregressive case evaluation and three-row visualization helpers."""
import hashlib
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def collect_cases(dataset, selected=None):
    """Group by full relative folder path; never open GT or recorded step images."""
    cases = {}
    for index, row in enumerate(dataset.items):
        folder = dataset.resolve(row['image']).parent.resolve()
        try:
            case = folder.relative_to(dataset.base).as_posix()
        except ValueError as exc:
            raise ValueError(f'case is outside data-root: {folder}; use --old-root') from exc
        if case == '.':
            raise ValueError('each case must have its own subfolder under data-root')
        if selected and case not in selected:
            continue
        graph = dataset.annotation(index)
        order = graph['orders'][graph['target_index']]
        if not isinstance(row.get('prompt'), str) or not row['prompt'].strip():
            raise ValueError(f'{case}, order {order}: missing prompt')
        cases.setdefault(case, []).append(dict(order=order, graph=graph, prompt=row['prompt'], folder=folder))
    if selected and set(selected) - cases.keys():
        raise ValueError(f'unknown cases: {sorted(set(selected) - cases.keys())}')
    if not cases:
        raise ValueError('no cases selected')
    for case, samples in cases.items():
        samples.sort(key=lambda sample: sample['order'])
        orders = [sample['order'] for sample in samples]
        if len(orders) != len(set(orders)):
            raise ValueError(f'{case}: duplicate target order')
        first = samples[0]['graph']
        for sample in samples[1:]:
            if any(sample['graph'][key] != first[key] for key in ('orders', 'names', 'boxes', 'edges')):
                raise ValueError(f'{case}: inconsistent layout across steps')
    return dict(sorted(cases.items()))


def pixel_box(box, size):
    width, height = size
    return (max(0, math.floor(box[0] * width)), max(0, math.floor(box[1] * height)),
            min(width, math.ceil(box[2] * width)), min(height, math.ceil(box[3] * height)))


def marked_reference(canvas, box):
    reference = canvas.copy()
    x0, y0, x1, y1 = pixel_box(box, canvas.size)

    RECT_COLOR = (255, 0, 0)  # red rectangle marking the draw region
    RECT_WIDTH = 8            # line width in px on a 1024px canvas (scaled for other sizes)
    rect_w = max(3, round(RECT_WIDTH * min(canvas.size) / 1024))

    ImageDraw.Draw(reference).rectangle((x0, y0, x1 - 1, y1 - 1),
                                       outline=(255, 0, 0, 255), width=rect_w)
    return reference


def paste_layer(canvas, prediction, box):
    """Clip a full-canvas prediction to bbox; preserve coordinates and alpha."""
    if prediction.mode != 'RGBA' or prediction.size != canvas.size:
        raise ValueError('prediction must be RGBA on the exact reference canvas')
    bounds = pixel_box(box, canvas.size)
    placed = Image.new('RGBA', canvas.size)
    # No mask in paste: retain original alpha exactly, do not square it.
    placed.paste(prediction.crop(bounds), bounds[:2])
    return Image.alpha_composite(canvas, placed), placed


def stable_seed(seed, case, order):
    digest = hashlib.sha256(f'{seed}:{case}:{order}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') % (2**31)


def visualization(case_dir, steps, cell_size=320):
    """Columns are steps, rows are reference / prediction / accumulated canvas."""
    if not steps or cell_size < 32:
        raise ValueError('visualization needs steps and cell_size >= 32')
    gap, title_height, label_height = 6, 28, 22
    width = gap + len(steps) * (cell_size + gap)
    height = title_height + 3 * (label_height + cell_size + gap)
    grid = Image.new('RGB', (width, height), '#222222')
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default(size=13)
    for col, step in enumerate(steps):
        x = gap + col * (cell_size + gap)
        draw.text((x + cell_size / 2, title_height / 2), f"step{step['order']:02d}", fill='white', font=font, anchor='mm')
        for row, name in enumerate(('reference', 'prediction', 'canvas')):
            y = title_height + row * (label_height + cell_size + gap)
            draw.rectangle((x, y, x + cell_size - 1, y + label_height - 1), fill='#333333')
            draw.text((x + cell_size / 2, y + label_height / 2), name, fill='white', font=font, anchor='mm')
            with Image.open(Path(case_dir) / step[name]) as opened:
                rgba = opened.convert('RGBA')
            rgba.thumbnail((cell_size, cell_size), Image.Resampling.LANCZOS)
            tile = Image.new('RGBA', (cell_size, cell_size), 'white')
            tile.alpha_composite(rgba, ((cell_size - rgba.width) // 2, (cell_size - rgba.height) // 2))
            grid.paste(tile.convert('RGB'), (x, y + label_height))
    grid.save(Path(case_dir) / 'visualization.png')


def run_case(case, samples, background, destination, predict, *, seed=42, cell_size=320):
    """predict(sample, marked_reference, seed) must return a full-canvas RGBA image."""
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'output case is not empty: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    canvas = background.convert('RGBA')
    canvas.save(destination / 'initial_canvas.png')
    records = []
    for sample in samples:
        order, graph = sample['order'], sample['graph']
        box = graph['boxes'][graph['target_index']]
        reference = marked_reference(canvas, box)
        step_seed = stable_seed(seed, case, order)
        prediction = predict(sample, reference.copy(), step_seed)
        canvas, placed = paste_layer(canvas, prediction, box)
        stem = f'step{order:02d}'
        record = dict(order=order, target=graph['names'][graph['target_index']], bbox=box,
                      pixel_bbox=pixel_box(box, canvas.size), seed=step_seed,
                      reference=f'{stem}_reference.png', prediction=f'{stem}_prediction.png',
                      placed=f'{stem}_placed.png', canvas=f'{stem}_canvas.png')
        for key, image in [('reference', reference), ('prediction', prediction), ('placed', placed), ('canvas', canvas)]:
            image.save(destination / record[key])
        records.append(record)
    canvas.save(destination / 'final.png')
    (destination / 'steps.json').write_text(json.dumps(dict(case=case, steps=records), indent=2), encoding='utf-8')
    visualization(destination, records, cell_size)
    return records
