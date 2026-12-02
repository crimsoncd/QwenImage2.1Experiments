"""OneHOI sections 3.1–3.4 adapted to Qwen's full-canvas layer generation."""
import math
import torch
from torch import nn


def fourier(values, bands):
    angles = values.float()[..., None] * (2.0 ** torch.arange(bands, device=values.device)) * math.pi
    return torch.cat([angles.sin(), angles.cos()], -1).flatten(-2)


class RelationEncoder(nn.Module):
    def __init__(self, dim, bottleneck=512):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.role = nn.Embedding(3, 64)  # subject, object, relation
        self.mlp = nn.Sequential(nn.Linear(dim + 384, bottleneck), nn.SiLU(), nn.Linear(bottleneck, dim))
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, condition):
        x = condition['embeddings']
        roles, instances, boxes = (condition[key] for key in ('roles', 'instances', 'boxes'))
        box_features = fourier(boxes, 32).to(x.dtype)  # 4 * 32 * 2 = 256
        if not condition['layout_enabled']:
            box_features = torch.zeros_like(box_features)
        frequencies = torch.exp(-math.log(10000.) * torch.arange(32, device=x.device) / 32)
        angles = instances.float()[:, None] * frequencies
        instance_features = torch.cat([angles.sin(), angles.cos()], -1).to(x.dtype)
        side = torch.cat([box_features, self.role(roles), instance_features], -1)[None]
        return x + self.gate.tanh() * self.mlp(torch.cat([self.norm(x), side], -1))


@torch.no_grad()
def encode_relations(pipe, graph, *, layout_enabled=True, object_only=False, max_role_tokens=32):
    """Retain role token sequences; freeze Qwen3-VL, never encode other GT layers."""
    if max_role_tokens < 1:
        raise ValueError('max_role_tokens must be positive')
    specs, used = [], set()
    for source, dest, kind in ([] if object_only else graph['edges']):
        a, b = graph['boxes'][source], graph['boxes'][dest]
        union_box = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        specs.append([(graph['names'][source], 0, a, [a]),
                      (graph['names'][dest], 1, b, [b]), (kind, 2, union_box, [a, b])])
        used.update([source, dest])
    for index, name in enumerate(graph['names']):
        if index not in used:
            box = graph['boxes'][index]
            specs.append([(name, 1, box, [box])])
    embeddings, roles, instances, boxes, regions = [], [], [], [], []
    for instance, entries in enumerate(specs):
        for text, role, box, region in entries:
            hidden, valid, _ = pipe.encode_prompt(text)
            if valid is not None:
                hidden = hidden[:, valid[0].bool()]
            hidden = hidden[:, :max_role_tokens].detach()
            count = hidden.shape[1]
            embeddings.append(hidden)
            roles.extend([role] * count)
            instances.extend([instance] * count)
            boxes.extend([box] * count)
            regions.extend([region] * count)
    device = pipe.device
    return dict(embeddings=torch.cat(embeddings, 1),
                roles=torch.tensor(roles, device=device), instances=torch.tensor(instances, device=device),
                boxes=torch.tensor(boxes, device=device), regions=regions, layout_enabled=layout_enabled)


def relation_attention(condition, image_ids, image_shapes, key_valid=None):
    """Dense correctness path. True means allowed; action region is exact box union."""
    device = image_ids.device
    original = len(image_ids)
    roles, instances = condition['roles'], condition['instances']
    total = original + len(roles)
    if total > 16384:
        raise ValueError('Dense relation attention exceeds 16384 tokens; reduce resolution or role token budget')
    mask = torch.zeros(total, total, device=device, dtype=torch.bool)
    positions = torch.arange(original, device=device)
    mask[:original, :original] = ((positions[:, None] >= positions[None, :]) |
        ((image_ids[:, None] == image_ids[None, :]) & (image_ids[:, None] >= 0)))
    same_instance = instances[:, None] == instances[None, :]
    mediated = (roles[:, None] == roles[None, :]) | (roles[:, None] == 2) | (roles[None, :] == 2)
    mask[original:, original:] = same_instance & mediated
    for image_id, (_, height, width) in enumerate(image_shapes):
        image_positions = (image_ids == image_id).nonzero().flatten()
        yy, xx = torch.meshgrid((torch.arange(height, device=device) + .5) / height,
                                (torch.arange(width, device=device) + .5) / width, indexing='ij')
        for token, regions in enumerate(condition['regions']):
            inside = torch.ones(height, width, device=device, dtype=torch.bool) if not condition['layout_enabled'] else torch.zeros(height, width, device=device, dtype=torch.bool)
            if condition['layout_enabled']:
                for x0, y0, x1, y1 in regions:
                    inside |= (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
            selected = image_positions[inside.flatten()]
            mask[original + token, selected] = True
            mask[selected, original + token] = True
    # Prompt/relation links stay blocked. Padded prompt keys are never visible.
    result = mask[None, None]
    if key_valid is not None:
        valid = torch.cat([key_valid, key_valid.new_ones(key_valid.shape[0], len(roles))], -1)
        result = result & valid[:, None, None, :]
    return result


def relation_rope(pos_embed, condition, image_shapes):
    # Qwen centers image coordinates; reserve positive slots beyond all image grids.
    slots = condition['instances'].float() + max(max(h, w) for _, h, w in image_shapes)
    return torch.cat([pos_embed.rope_params(values, dim, pos_embed.theta)
                      for values, dim in zip((torch.zeros_like(slots), slots, slots), pos_embed.axes_dim)], -1)
