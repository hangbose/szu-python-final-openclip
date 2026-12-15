"""CLI regression tests that do not require the course checkpoint."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from test import Test as Retrieval, align_gallery


class CliTests(unittest.TestCase):
    def test_shuffled_gallery(self):
        rows = [{'article_id': 'b'}, {'article_id': 'a'}]
        data = dict(article_ids=np.array(['a', 'b']),
                    image_embeddings=np.eye(2, 512), text_embeddings=np.eye(2, 512))
        gallery, images, texts = align_gallery(rows, data)
        self.assertEqual([r['article_id'] for r in gallery], ['a', 'b'])
        self.assertIs(images, data['image_embeddings'])
        self.assertIs(texts, data['text_embeddings'])
        for invalid in (['a', 'a'], ['a', 'c'], ['b'], []):
            with self.assertRaises(ValueError):
                align_gallery(rows, dict(data, article_ids=invalid))
        with self.assertRaises(ValueError):
            align_gallery(rows, dict(data, image_embeddings=images[:1]))
        del data['article_ids']
        with self.assertRaises(ValueError):
            align_gallery(rows, data)

    def test_long_description(self):
        query = 'ice cream ' * 60
        lab = Retrieval.__new__(Retrieval)
        lab.text_to_image = Mock(return_value=[{'image': 'example.jpg'}])
        lab.show = Mock()
        with patch('builtins.input', side_effect=[query, 'q']), \
             patch.object(Path, 'is_file', side_effect=OSError('path too long')):
            lab.interact()
        lab.text_to_image.assert_called_once_with(query.strip())

    def test_previous_results_survive(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'source.jpg'
            src.write_bytes(b'sample')
            lab = Retrieval.__new__(Retrieval)
            row = dict(image=str(src), caption='first', headline='headline')
            dest = Path(tmp) / 'text'
            lab.save([row], dest)
            lab.save([dict(row, caption='second')], dest)
            self.assertEqual((dest / '01.txt').read_text(), 'first\nheadline')
            self.assertEqual((Path(tmp) / 'text-2' / '01.txt').read_text(), 'second\nheadline')

    def test_incompatible_check_modes(self):
        script = str(Path(__file__).with_name('test.py'))
        for args in (['-O', script, '--check'], [script, '--check', '--full-gallery']):
            run = subprocess.run([sys.executable, *args], capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn(b'error: --check', run.stderr)
