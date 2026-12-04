"""Read-only diagnostics: no training, parameter mutation, or checkpoint writes."""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


def fingerprint(tensor):
    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def stats(tensor):
    x = tensor.detach().float()
    finite = torch.isfinite(x)
    values = x[finite]
    return dict(shape=list(x.shape), dtype=str(tensor.dtype), count=x.numel(),
                nonfinite=int((~finite).sum()),
                rms=float(values.square().mean().sqrt()) if values.numel() else None,
                absmax=float(values.abs().max()) if values.numel() else None,
                zero_fraction=float((x == 0).float().mean()))


def difference(reference, changed):
    a, b = reference.detach().float(), changed.detach().float()
    if a.shape != b.shape:
        raise ValueError('difference requires equal shapes')
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return {'nonfinite': True}
    delta = b - a
    return dict(rms=float(delta.square().mean().sqrt()),
                relative_l2=float(delta.norm() / a.norm().clamp_min(1e-12)),
                max_abs=float(delta.abs().max()), exactly_equal=bool(torch.equal(a, b)))


def regional_difference(reference, changed, box):
    h, w = reference.shape[-2:]
    x0, y0, x1, y1 = box
    bounds = (max(0, math.floor(x0*w)), max(0, math.floor(y0*h)),
              min(w, math.ceil(x1*w)), min(h, math.ceil(y1*h)))
    left, top, right, bottom = bounds
    return dict(full=difference(reference, changed),
                target_bbox=difference(reference[..., top:bottom, left:right], changed[..., top:bottom, left:right]))


@torch.no_grad()
def condition_report(pipe, condition):
    if condition is None:
        return {'bypassed': True, 'token_count': 0}
    embeddings = condition['embeddings']
    encoded = pipe.dit.relation_encoder(condition)
    residual = encoded - embeddings
    return dict(bypassed=False, token_count=embeddings.shape[1],
                roles=condition['roles'].cpu().tolist(), instances=condition['instances'].cpu().tolist(),
                boxes=condition['boxes'].cpu().tolist(), regions=condition['regions'],
                layout_enabled=condition['layout_enabled'],
                embeddings_sha256=fingerprint(embeddings), embeddings=stats(embeddings),
                encoded=stats(encoded), residual=stats(residual),
                residual_relative_l2=difference(embeddings, encoded).get('relative_l2'),
                projected=stats(pipe.dit.txt_in(encoded)))


def parameter_report(pipe, compare_path=None):
    previous = None
    if compare_path:
        from safetensors.torch import load_file
        previous = load_file(str(Path(compare_path) / 'adapter.safetensors'))
    report = {}
    for name, value in pipe.dit.named_parameters():
        if 'relation_encoder.' not in name and 'lora_' not in name:
            continue
        entry = stats(value)
        if previous is not None:
            entry['comparison'] = (difference(previous[name], value.cpu())
                                   if name in previous else {'missing_in_comparison': True})
        report[name] = entry
    gate = pipe.dit.relation_encoder.gate.detach().float()
    return dict(gate=float(gate) if torch.isfinite(gate) else None,
                tanh_gate=float(gate.tanh()) if torch.isfinite(gate) else None, parameters=report,
                comparison_checkpoint=str(compare_path) if compare_path else None,
                note='Gate controls only the encoder residual, not the whole relation branch. '
                     'Without a comparison checkpoint, parameter statistics cannot establish training updates.')


@torch.no_grad()
def run_diagnostic(pipe, prompt, references, conditions, *, height, width, steps, seed, box):
    """Share all encoded inputs and x_T. Probe alternatives at CONTROL trajectory x_t."""
    prepared, edit_latents = pipe.encode_edit_images(references, height=height, width=width)
    embeds, valid, image_mask = pipe.encode_prompt(prompt, prepared)
    initial = pipe.generate_noise(height, width, seed=seed, rand_device='cpu')
    pipe.scheduler.set_timesteps(steps, dynamic_shift_len=initial.shape[2]*initial.shape[3], training=False)
    timesteps = pipe.scheduler.timesteps.clone()
    indices = {0, steps // 2, steps - 1}
    shared = dict(prompt_embeds=embeds, prompt_embeds_mask=valid, edit_image_pad_mask=image_mask,
                  edit_latents=edit_latents, kv_cache=None, use_flex_attention=False)
    probes, probe_states, images = [], {}, {}
    print('  Generating on trajectory', flush=True)
    latents = initial.clone()
    for i, timestep in enumerate(timesteps):
        t = timestep.reshape(1).to(device=pipe.device, dtype=pipe.torch_dtype)
        velocity = pipe.predict_velocity(latents=latents, timestep=t, relation_condition=conditions['on'], **shared)
        if i in indices:
            probe_states[i] = (latents.detach().cpu().clone(), velocity.detach().cpu().clone())
        latents = pipe.scheduler.step(velocity, t, latents)
    images['on'] = pipe.decode_latents(latents)
    # Re-evaluate control as a repeatability floor, then alternatives on the exact same states.
    print('  Comparing all conditions at shared control latents', flush=True)
    for i, (state, control) in probe_states.items():
        x = state.to(pipe.device)
        t = timesteps[i].reshape(1).to(device=pipe.device, dtype=pipe.torch_dtype)
        row = dict(step_index=i, timestep=float(timesteps[i]), latent_sha256=fingerprint(state), modes={})
        for label, condition in conditions.items():
            value = pipe.predict_velocity(latents=x.clone(), timestep=t, relation_condition=condition, **shared)
            row['modes']['on_repeat' if label == 'on' else label] = regional_difference(control, value.cpu(), box)
        probes.append(row)
    # Independent trajectories, all starting from the same noise; never use another mode's output as reference.
    for label, condition in conditions.items():
        if label == 'on':
            continue
        print(f'  Generating {label} trajectory', flush=True)
        latents = initial.clone()
        for timestep in timesteps:
            t = timestep.reshape(1).to(device=pipe.device, dtype=pipe.torch_dtype)
            velocity = pipe.predict_velocity(latents=latents, timestep=t, relation_condition=condition, **shared)
            latents = pipe.scheduler.step(velocity, t, latents)
        images[label] = pipe.decode_latents(latents)
    return images, dict(initial_noise_sha256=fingerprint(initial), seed=seed,
                        prompt_embeddings_sha256=fingerprint(embeds), prompt_embeddings=stats(embeds),
                        projected_prompt=stats(pipe.dit.txt_in(embeds)), probes=probes)


def image_metrics(control, other):
    a, b = np.asarray(control.convert('RGBA'), dtype=np.float32)/255, np.asarray(other.convert('RGBA'), dtype=np.float32)/255
    ap, bp = a[..., :3]*a[..., 3:], b[..., :3]*b[..., 3:]
    return dict(alpha_mae=float(np.abs(a[..., 3]-b[..., 3]).mean()),
                premultiplied_rgb_mae=float(np.abs(ap-bp).mean()),
                white_background_rgb_mae=float(np.abs((ap+1-a[..., 3:])-(bp+1-b[..., 3:])).mean()))


def save_comparison(images, destination):
    width, height = next(iter(images.values())).size
    cell_w, cell_h = min(width, 384), round(height * min(width, 384)/width)
    grid = Image.new('RGB', (len(images)*cell_w, 2*(cell_h+28)), '#333333')
    draw, font = ImageDraw.Draw(grid), ImageFont.load_default(size=14)
    control = np.asarray(images['on'].convert('RGBA'), dtype=np.float32)/255
    c_white = control[..., :3]*control[..., 3:] + 1-control[..., 3:]
    for i, (label, image) in enumerate(images.items()):
        rgba = image.convert('RGBA')
        white = Image.new('RGBA', rgba.size, 'white'); white.alpha_composite(rgba)
        value = np.asarray(rgba, dtype=np.float32)/255
        v_white = value[..., :3]*value[..., 3:] + 1-value[..., 3:]
        diff = Image.fromarray((np.clip(np.abs(v_white-c_white)*4, 0, 1)*255).astype('uint8'))
        for row, (title, picture) in enumerate(((label, white.convert('RGB')), ('abs diff x4 vs on', diff))):
            y = row*(cell_h+28)
            draw.text((i*cell_w+8, y+6), title, fill='white', font=font)
            grid.paste(picture.resize((cell_w, cell_h)), (i*cell_w, y+28))
    grid.save(destination)
