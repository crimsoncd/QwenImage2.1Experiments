import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from PIL import Image
from qwen_image_21.scheduler import QwenImage21FlowMatchScheduler
from qwen_image_21.relation_diagnostics import (difference, fingerprint, image_metrics,
                                               run_diagnostic, save_comparison)


class DiagnosticTests(unittest.TestCase):
    def test_difference_and_bfloat_hash(self):
        x = torch.ones(1, 2, 3, 4, dtype=torch.bfloat16)
        self.assertEqual(fingerprint(x), fingerprint(x.clone()))
        self.assertTrue(difference(x, x)['exactly_equal'])
        self.assertAlmostEqual(difference(x, x*2)['relative_l2'], 1.)
        self.assertTrue(difference(x, x*float('nan'))['nonfinite'])

    def test_same_inputs_shared_probes_and_independent_trajectories(self):
        calls, encoded = [], []
        def velocity(**kw):
            calls.append((kw['relation_condition'], kw['latents'].clone(), float(kw['timestep'])))
            return kw['latents']*.1 + (kw['relation_condition'] or 0)
        def encode_edits(*args, **kwargs):
            encoded.append('edits'); return None, None
        def encode_prompt(*args):
            encoded.append('prompt'); return torch.zeros(1,2,4), None, torch.zeros(1,2,dtype=torch.bool)
        pipe = SimpleNamespace(device='cpu', torch_dtype=torch.float32,
            encode_edit_images=encode_edits, encode_prompt=encode_prompt,
            generate_noise=lambda *a, **kw: torch.ones(1,1,2,2),
            predict_velocity=velocity, scheduler=QwenImage21FlowMatchScheduler(),
            dit=SimpleNamespace(txt_in=lambda x:x), decode_latents=lambda x:Image.new('RGBA',(32,32)))
        modes = {'on':1.,'objects_only':.5,'off':None}
        images, report = run_diagnostic(pipe, 'same prompt', [], modes, height=32,width=32,
            steps=3,seed=42,box=[0,0,1,1])
        self.assertEqual(encoded, ['edits','prompt'])
        self.assertEqual(len(calls), 18)  # 3 control + 9 shared probes + 6 independent steps
        for i, probe in enumerate(report['probes']):
            self.assertTrue(probe['modes']['on_repeat']['full']['exactly_equal'])
            self.assertGreater(probe['modes']['off']['full']['relative_l2'], 0)
            for k in range(3):
                torch.testing.assert_close(calls[i][1], calls[3+i*3+k][1])
        torch.testing.assert_close(calls[0][1],calls[12][1])
        torch.testing.assert_close(calls[0][1],calls[15][1])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'comparison.png';save_comparison(images,path)
            with Image.open(path) as image:self.assertEqual(image.size,(96,120))

    def test_transparent_rgb_does_not_pollute_metrics(self):
        a=Image.new('RGBA',(8,8),(255,0,0,0));b=Image.new('RGBA',(8,8),(0,255,0,0))
        self.assertEqual(image_metrics(a,b)['premultiplied_rgb_mae'],0)
        self.assertEqual(image_metrics(a,b)['white_background_rgb_mae'],0)


    def test_encoder_and_checkpoint_reports(self):
        from torch import nn
        from safetensors.torch import save_file
        from qwen_image_21.relations import RelationEncoder
        from qwen_image_21.relation_diagnostics import parameter_report, condition_report
        dit = nn.Module()
        dit.relation_encoder = RelationEncoder(8, bottleneck=4)
        dit.txt_in = nn.Linear(8,8)
        pipe = SimpleNamespace(dit=dit)
        c = dict(embeddings=torch.ones(1,2,8), roles=torch.tensor([0,1]),
                 instances=torch.tensor([0,0]), boxes=torch.tensor([[0.,0.,1.,1.]]*2),
                 regions=[[[0.,0.,1.,1.]]]*2, layout_enabled=True)
        self.assertEqual(condition_report(pipe,c)['residual_relative_l2'],0.)
        self.assertTrue(condition_report(pipe,None)['bypassed'])
        with tempfile.TemporaryDirectory() as folder:
            old = {n:p.detach().clone() for n,p in dit.named_parameters() if 'relation_encoder' in n}
            save_file(old,str(Path(folder)/'adapter.safetensors'))
            with torch.no_grad(): dit.relation_encoder.gate.fill_(.2)
            report=parameter_report(pipe,folder)
            self.assertAlmostEqual(report['gate'],.2,places=6)
            self.assertAlmostEqual(report['parameters']['relation_encoder.gate']['comparison']['max_abs'],.2,places=6)
            self.assertGreater(condition_report(pipe,c)['residual_relative_l2'],0.)


if __name__ == '__main__':unittest.main()
