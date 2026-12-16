"""CLI regression tests that do not require the course checkpoint."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from test import Test as Retrieval, align_gallery


ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_image_to_text_does_not_require_archived_jpeg(self):
        lab = Retrieval.__new__(Retrieval)
        lab.model = Mock()
        lab.model.similarity.return_value = np.ones((1, 1))
        lab.model.rank.return_value = [0]
        lab.texts = np.ones((1, 512))
        lab.image_root = ROOT
        lab.gallery = [dict(article_id='x', caption='caption', headline='headline',
                            url='url', image='x.jpg', archive_offset=0)]
        with patch('full_gallery.restore_images.restore') as restore:
            self.assertEqual(lab.image_to_text('query.jpg')[0]['caption'], 'caption')
            restore.assert_not_called()

    def test_original_full_gallery_flag_loads_local_cache_without_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'course'
            cache = root / '.full_gallery'
            cache.mkdir(parents=True)
            (cache / 'gallery.npz').touch()
            rows = [{'article_id': 'a'}]
            vectors = np.eye(1, 512, dtype=np.float32)
            data = (rows, vectors, vectors, cache / 'images')
            with patch('test.__file__', str(root / 'test.py')), patch('test.CLIP'), \
                 patch('full_gallery.full_gallery.load_local_gallery', return_value=data) as loader:
                lab = Retrieval(full_gallery=True)
                loader.assert_called_once_with()
                self.assertIs(lab.gallery, rows)
                self.assertIs(lab.images, vectors)
                self.assertEqual(lab.image_root, cache / 'images')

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
        script = str(ROOT / 'test.py')
        for args in (['-O', script, '--check'], [script, '--check', '--full-gallery']):
            run = subprocess.run([sys.executable, *args], capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn(b'error: --check', run.stderr)

    def test_gallery_entry_points(self):
        # The module form is launched at the repository root. An absolute
        # script path must also work from a directory outside the repository.
        with tempfile.TemporaryDirectory() as tmp:
            env = os.environ.copy()
            env.pop('PYTHONPATH', None)
            commands = (
                (ROOT, ['-m', 'full_gallery'], b'--evaluate'),
                (ROOT, ['-m', 'full_gallery.restore_images'], b'--workers'),
                (tmp, [str(ROOT / 'full_gallery' / 'full_gallery.py')], b'--evaluate'),
            )
            for cwd, args, expected in commands:
                with self.subTest(args=args):
                    run = subprocess.run(
                        [sys.executable, '-B', *args, '--help'], cwd=cwd, env=env,
                        capture_output=True, timeout=30,
                    )
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertIn(expected, run.stdout)
            self.assertEqual(list(Path(tmp).iterdir()), [])
