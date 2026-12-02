"""Full-canvas RGBA layer data and directed scene annotations.

This module is architecture independent; it does not implement OneHOI.
"""
import json
import math
from pathlib import Path
import re

from PIL import Image
from torch.utils.data import Dataset


def validate_layout(document, target_order, bbox_scale=1000.0):
    """Validate and normalize boxes without inventing inverse relation labels."""
    if not math.isfinite(bbox_scale) or bbox_scale <= 0:
        raise ValueError('bbox_scale must be finite and positive')
    nodes = document.get('layout', [])
    if not nodes:
        raise ValueError('layout must contain nodes')
    orders = [node['order'] for node in nodes]
    if any(type(order) is not int or order < 0 for order in orders):
        raise ValueError('order must be a nonnegative integer')
    if len(set(orders)) != len(orders):
        raise ValueError('duplicate layout order')
    if target_order not in orders:
        raise ValueError(f'target order {target_order} missing from layout')
    nodes = sorted(nodes, key=lambda node: node['order'])
    index = {node['order']: i for i, node in enumerate(nodes)}
    boxes, edges = [], []
    for node in nodes:
        box = node['bbox']
        if len(box) != 4 or any(not math.isfinite(x) for x in box):
            raise ValueError('bbox must have four finite coordinates')
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= bbox_scale and 0 <= y0 < y1 <= bbox_scale):
            raise ValueError(f'invalid bbox for order {node["order"]}: {box}')
        boxes.append([value / bbox_scale for value in box])
        relation = node.get('relation', {})
        if relation.get('is_related', False):
            other = relation.get('related_to')
            if not isinstance(other, dict) or other.get('order') not in index:
                raise ValueError(f'dangling relation from order {node["order"]}')
            destination = nodes[index[other['order']]]
            if other.get('name', destination['name']) != destination['name']:
                raise ValueError('related_to name disagrees with order')
            kind = relation.get('type')
            if not isinstance(kind, str) or not kind.strip():
                raise ValueError('related node must have a relation type')
            edges.append((index[node['order']], index[other['order']], kind))
    return {
        'orders': [node['order'] for node in nodes],
        'names': [node['name'] for node in nodes],
        'descriptions': [node.get('description', '') for node in nodes],
        'boxes': boxes,
        'edges': edges,
        'target_index': index[target_order],
        # An order assumption for the supplied stepNN convention, not pixel visibility.
        'previous_order_mask': [node['order'] < target_order for node in nodes],
    }


class LayerRelationDataset(Dataset):
    """One metadata row per target layer, with its own case's scene graph.

    By default gtNN.png maps to layout order NN. An explicit target_order
    overrides this convention. relation_path overrides the case-local filename.
    old_root remaps absolute paths from the dataset preparation machine.
    """
    def __init__(self, metadata_path, base_path, *, old_root=None,
                 relation_filename='layout_relation.json', bbox_scale=1000.0,
                 max_pixels=262144):
        self.base = Path(base_path).resolve()
        self.old_root = Path(old_root) if old_root else None
        self.relation_filename = relation_filename
        self.bbox_scale = bbox_scale
        if max_pixels < 1024:
            raise ValueError('max_pixels must be at least 1024')
        self.max_pixels = max_pixels
        with open(metadata_path, encoding='utf-8') as handle:
            self.items = json.load(handle)
        if not isinstance(self.items, list) or not self.items:
            raise ValueError('metadata must be a nonempty JSON array')

    def resolve(self, value):
        path = Path(value)
        if path.is_absolute() and self.old_root:
            try:
                path = path.relative_to(self.old_root)
            except ValueError as exc:
                raise ValueError(f'path is outside old_root: {path}') from exc
        return path if path.is_absolute() else self.base / path

    def annotation(self, index):
        """Read annotations without opening images (usable for preflight)."""
        row = self.items[index]
        image_path = self.resolve(row['image'])
        target_order = row.get('target_order')
        if target_order is None:
            match = re.fullmatch(r'gt(\d+)', image_path.stem)
            if not match:
                raise ValueError('supply target_order for names other than gtNN.png')
            target_order = int(match[1])
        if type(target_order) is not int:
            raise ValueError('target_order must be an integer')
        relation_path = (self.resolve(row['relation_path']) if 'relation_path' in row
                         else image_path.parent / self.relation_filename)
        with relation_path.open(encoding='utf-8') as handle:
            graph = validate_layout(json.load(handle), target_order, self.bbox_scale)
        return graph

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row = self.items[index]
        graph = self.annotation(index)
        with Image.open(self.resolve(row['image'])) as handle:
            if 'A' not in handle.getbands():
                raise ValueError('GT must have an explicit alpha channel')
            target = handle.convert('RGBA')
        raw = row.get('edit_image', [])
        paths = [raw] if isinstance(raw, str) else raw
        if not isinstance(paths, list) or not paths:
            raise ValueError('layer training requires edit_image reference(s)')
        edits = []
        for path in paths:
            with Image.open(self.resolve(path)) as handle:
                if handle.size != target.size:
                    raise ValueError('reference and GT must share the same full canvas')
                edits.append(handle.convert('RGBA'))
        width, height = target.size
        scale = min(1.0, (self.max_pixels / (width * height)) ** 0.5)
        size = (max(32, int(width * scale) // 32 * 32),
                max(32, int(height * scale) // 32 * 32))
        if size[0] * size[1] > self.max_pixels:
            raise ValueError('canvas aspect ratio cannot fit max_pixels at 32-pixel alignment')
        resize = lambda image: image.resize(size, Image.Resampling.BILINEAR)
        return {'image': resize(target), 'edit_image': [resize(image) for image in edits],
                'prompt': row.get('prompt', ''), 'graph': graph,
                'case_id': str(self.resolve(row['image']).parent),
                'target_order': graph['orders'][graph['target_index']]}
