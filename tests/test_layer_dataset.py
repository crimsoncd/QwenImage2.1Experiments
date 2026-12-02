import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from qwen_image_21.layer_dataset import LayerRelationDataset, validate_layout


def scene():
    return {'layout': [
        {'order': 0, 'name': 'background', 'bbox': [0, 0, 1000, 1000]},
        {'order': 2, 'name': 'object', 'bbox': [100, 200, 800, 900],
         'relation': {'is_related': True, 'type': 'behind',
                      'related_to': {'order': 3, 'name': 'future'}}},
        {'order': 3, 'name': 'future', 'bbox': [200, 300, 900, 1000]}]}


class LayerTests(unittest.TestCase):
    def test_directed_future_edge(self):
        graph = validate_layout(scene(), 2)
        self.assertEqual(graph['edges'], [(1, 2, 'behind')])
        self.assertEqual(graph['boxes'][1], [.1, .2, .8, .9])
        self.assertEqual(graph['previous_order_mask'], [True, False, False])

    def test_bad_annotations_fail(self):
        for change in ('duplicate', 'dangling', 'bbox', 'name'):
            doc = scene()
            if change == 'duplicate': doc['layout'][2]['order'] = 2
            if change == 'dangling': doc['layout'][1]['relation']['related_to']['order'] = 99
            if change == 'bbox': doc['layout'][1]['bbox'][2] = 1001
            if change == 'name': doc['layout'][1]['relation']['related_to']['name'] = 'wrong'
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_layout(doc, 2)
        with self.assertRaises(ValueError): validate_layout(scene(), 1)

    def test_remap_alpha_full_canvas_and_case_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for case in ('a', 'b'):
                (root / case).mkdir()
                Image.new('RGBA', (128, 64), (255, 0, 0, 0)).save(root / case / 'gt02.png')
                Image.new('RGB', (128, 64)).save(root / case / 'step01.png')
            (root / 'a/layout_relation.json').write_text(json.dumps(scene()))
            rows = [{'image': f'/old/{case}/gt02.png', 'prompt': 'layer',
                     'edit_image': [f'/old/{case}/step01.png']} for case in ('a', 'b')]
            (root / 'metadata.json').write_text(json.dumps(rows))
            data = LayerRelationDataset(root / 'metadata.json', root, old_root='/old')
            sample = data[0]
            self.assertEqual(sample['image'].size, (128, 64))
            self.assertEqual(sample['image'].getextrema()[3], (0, 0))
            self.assertEqual(sample['target_order'], 2)
            with self.assertRaises(FileNotFoundError): data[1]
            with self.assertRaises(ValueError): data.resolve('/outside/gt02.png')


if __name__ == '__main__':
    unittest.main()
