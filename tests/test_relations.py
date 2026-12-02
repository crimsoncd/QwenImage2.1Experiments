import unittest
import torch
from qwen_image_21.dit import QwenImage21DiT
from qwen_image_21.relations import RelationEncoder, relation_attention, relation_rope


def condition(dim=16):
    return dict(embeddings=torch.randn(1, 4, dim), roles=torch.tensor([0, 1, 2, 1]),
        instances=torch.tensor([0, 0, 0, 1]), boxes=torch.tensor([[0., 0., .25, 1.], [.75, 0., 1., 1.], [0., 0., 1., 1.], [0., 0., 1., 1.]]),
        regions=[[[0., 0., .25, 1.]], [[.75, 0., 1., 1.]], [[0., 0., .25, 1.], [.75, 0., 1., 1.]], [[0., 0., 1., 1.]]], layout_enabled=True)


class RelationTests(unittest.TestCase):
    def test_topology_and_union(self):
        c = condition()
        ids = torch.tensor([-1, 0, 0, 0, 0])
        m = relation_attention(c, ids, [(1, 1, 4)])[0, 0]
        self.assertFalse(m[5, 6])  # subject/object direct forbidden
        self.assertTrue(m[5, 7])   # subject/action allowed
        self.assertFalse(m[5, 8])  # cross instance forbidden
        self.assertFalse(m[0, 7])  # prompt/action forbidden
        self.assertTrue(m[7, 1] and m[1, 7] and m[7, 4])
        self.assertFalse(m[7, 2] or m[7, 3])  # exact union, not enclosing rectangle
        c['layout_enabled'] = False
        self.assertTrue(relation_attention(c, ids, [(1, 1, 4)])[0, 0, 7, 2])

    def test_real_dit_backward_checkpoint_and_roundtrip(self):
        torch.manual_seed(4)
        model = QwenImage21DiT(in_channels=4, out_channels=4, num_layers=1,
            num_attention_heads=1, attention_head_dim=8, context_in_dim=16,
            axes_dims_rope=(2, 2, 4), mlp_ratio=2)
        model.relation_encoder = RelationEncoder(16, bottleneck=8)
        c = condition()
        kwargs = dict(hidden_states=torch.randn(1, 4, 4), encoder_hidden_states=torch.randn(1, 1, 16),
            timestep=torch.tensor([.5]), img_shapes=[[(1, 2, 2)]], img_mask=torch.tensor([[False, True]]),
            use_flex_attention=False, relation_condition=c)
        output = model(**kwargs)
        self.assertEqual(output.shape, (1, 5, 4))
        loss = output[:, -4:].square().mean()
        loss.backward()
        grad = model.relation_encoder.gate.grad
        self.assertTrue(torch.isfinite(grad) and grad.abs() > 0)
        model.zero_grad()
        checkpointed = model(**kwargs, use_gradient_checkpointing=True)
        torch.testing.assert_close(output, checkpointed)
        checkpointed.sum().backward()
        self.assertTrue(torch.isfinite(model.relation_encoder.gate.grad))
        rope = relation_rope(model.pos_embed, c, [(1, 2, 2)])
        torch.testing.assert_close(rope[0], rope[2])
        self.assertFalse(torch.equal(rope[0], rope[3]))
        with self.assertRaises(ValueError): model(**kwargs, kv_cache=[{}])
        # Native path still works when no relations are supplied.
        kwargs['relation_condition'] = None
        self.assertEqual(model(**kwargs).shape, output.shape)
        # Test encoder learns beyond gate on later optimization steps.
        model.relation_encoder.gate.data.fill_(.1)
        kwargs['relation_condition'] = c
        model(**kwargs).sum().backward()
        self.assertGreater(model.relation_encoder.mlp[0].weight.grad.abs().sum().item(), 0)



class TrainingIntegrationTests(unittest.TestCase):
    def test_flow_loss_lora_optimizer_and_adapter_reload(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from safetensors.torch import load_file
        from qwen_image_21 import QwenImage21Pipeline, QwenImage21FlowMatchScheduler
        from qwen_image_21 import inject_lora, extract_trainable_state_dict, save_safetensors
        torch.manual_seed(10)
        model = QwenImage21DiT(in_channels=4, out_channels=4, num_layers=1,
            num_attention_heads=1, attention_head_dim=8, context_in_dim=16,
            axes_dims_rope=(2, 2, 4), mlp_ratio=2)
        model = inject_lora(model, rank=2, target_modules=['to_q', 'to_k', 'to_v'])
        model.relation_encoder = RelationEncoder(16, bottleneck=8)
        pipe = QwenImage21Pipeline.__new__(QwenImage21Pipeline)
        pipe.dit, pipe.device, pipe.torch_dtype = model, torch.device('cpu'), torch.float32
        pipe.scheduler = QwenImage21FlowMatchScheduler()
        pipe.encode_edit_images = lambda *a, **kw: (None, None)
        pipe.encode_prompt = lambda *a, **kw: (torch.randn(1, 1, 16), None, torch.tensor([[False]]))
        pipe.encode_image = lambda *a, **kw: torch.randn(1, 4, 2, 2)
        pipe._move_for_compute = lambda *a: None
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
        before = model.relation_encoder.gate.detach().clone()
        loss = pipe.compute_training_loss(Image.new('RGBA', (32, 32)), 'target',
            relation_condition=condition(), use_flex_attention=False)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for n,p in model.named_parameters() if 'lora_' in n))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.relation_encoder.gate))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'adapter.safetensors'
            original = extract_trainable_state_dict(model)
            save_safetensors(original, path)
            saved = load_file(str(path))
            self.assertEqual(set(saved), {n for n,p in model.named_parameters() if p.requires_grad})
            for n in saved: torch.testing.assert_close(original[n], saved[n])
            with torch.no_grad(): model.relation_encoder.gate.zero_()
            model.load_state_dict(saved, strict=False)
            torch.testing.assert_close(model.relation_encoder.gate, saved['relation_encoder.gate'])

if __name__ == '__main__':
    unittest.main()
