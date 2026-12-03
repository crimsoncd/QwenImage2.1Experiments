import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from qwen_image_21.layer_dataset import LayerRelationDataset
from qwen_image_21.layer_evaluation import collect_cases, paste_layer, run_case, stable_seed


def fixture(root):
    rows = []
    for case in ('set-a/001', 'set-b/001'):
        folder = root / case
        folder.mkdir(parents=True)
        Image.new('RGBA', (64, 32), (240, 230, 220, 255)).save(folder / 'background.png')
        layout = {'layout': [
            {'order': 0, 'name': 'background', 'bbox': [0, 0, 1000, 1000]},
            {'order': 1, 'name': 'left', 'bbox': [0, 0, 500, 1000]},
            {'order': 2, 'name': 'right', 'bbox': [500, 0, 1000, 1000]}]}
        (folder / 'layout_relation.json').write_text(json.dumps(layout))
        for order in (2, 1):
            rows.append({'image': f'/old/{case}/gt{order:02d}.png', 'prompt': str(order),
                         'edit_image': [f'/old/{case}/does-not-exist.png']})
    path = root / 'metadata.json'
    path.write_text(json.dumps(rows))
    return path


class EvaluationTests(unittest.TestCase):
    def test_bbox_alpha_and_no_double_resize(self):
        canvas = Image.new('RGBA', (100, 50), 'white')
        prediction = Image.new('RGBA', canvas.size, (255, 0, 0, 128))
        result, placed = paste_layer(canvas, prediction, [.25, .2, .75, .8])
        self.assertEqual(result.getpixel((0, 0)), (255, 255, 255, 255))
        self.assertEqual(placed.getpixel((25, 10)), (255, 0, 0, 128))
        self.assertEqual(result.getpixel((25, 10)), (255, 127, 127, 255))
        self.assertEqual(placed.getpixel((75, 40))[3], 0)
        with self.assertRaises(ValueError): paste_layer(canvas, prediction.convert('RGB'), [0, 0, 1, 1])

    def test_grouping_order_no_gt_dependency_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            metadata = fixture(root)
            data = LayerRelationDataset(metadata, root, old_root='/old')
            cases = collect_cases(data)
            self.assertEqual(list(cases), ['set-a/001', 'set-b/001'])
            self.assertEqual([s['order'] for s in cases['set-a/001']], [1, 2])
            self.assertEqual(list(collect_cases(data, ['set-b/001'])), ['set-b/001'])
            with self.assertRaises(ValueError): collect_cases(data, ['missing'])
            data.items.append(data.items[0])
            with self.assertRaises(ValueError): collect_cases(data)

    def test_cli_autoregression_and_visualization(self):
        import test_onehoi
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            metadata = fixture(root / 'input')
            checkpoint = root / 'checkpoint'
            checkpoint.mkdir()
            (checkpoint / 'config.json').write_text(json.dumps({'bbox_scale': 1000, 'max_role_tokens': 32}))
            captured = []

            def predict(**kwargs):
                image = kwargs['edit_image'][0]
                order = int(kwargs['prompt'])
                captured.append((order, image.copy()))
                if order == 2:
                    self.assertEqual(image.getpixel((10, 10)), (10, 200, 30, 255))
                    # Previous step's red frame must not survive on the clean canvas.
                    self.assertEqual(image.getpixel((0, 0)), (10, 200, 30, 255))
                else:
                    self.assertEqual(image.getpixel((50, 10)), (240, 230, 220, 255))
                return Image.new('RGBA', image.size, (10, 200, 30, 255) if order == 1 else (0, 0, 255, 255))

            args = ['test_onehoi.py', '--model-dir', '/unused', '--checkpoint', str(checkpoint),
                    '--metadata', str(metadata), '--data-root', str(root / 'input'), '--old-root', '/old',
                    '--output-dir', str(root / 'output'), '--width', '64', '--height', '32', '--cell-size', '64']
            with patch('sys.argv', args + ['--preflight']), patch.object(test_onehoi, 'load_pipeline') as loader:
                test_onehoi.main()
                loader.assert_not_called()
            with patch('sys.argv', args), patch.object(test_onehoi, 'load_pipeline', return_value=(predict, {'max_role_tokens': 32})) as loader, patch.object(test_onehoi, 'encode_relations', return_value={}):
                test_onehoi.main()
                loader.assert_called_once()
            self.assertEqual([order for order, _ in captured], [1, 2, 1, 2])
            for case in ('set-a/001', 'set-b/001'):
                out = root / 'output' / case
                with Image.open(out / 'final.png') as final:
                    self.assertEqual(final.getpixel((10, 10)), (10, 200, 30, 255))
                    self.assertEqual(final.getpixel((50, 10)), (0, 0, 255, 255))
                with Image.open(out / 'visualization.png') as grid:
                    self.assertEqual(grid.size, (146, 304))
                records = json.loads((out / 'steps.json').read_text())['steps']
                self.assertEqual(len(records), 2)
                self.assertEqual(records[0]['seed'], stable_seed(42, case, 1))
            with patch('sys.argv', args), self.assertRaises(FileExistsError):
                test_onehoi.main()


if __name__ == '__main__':
    unittest.main()
