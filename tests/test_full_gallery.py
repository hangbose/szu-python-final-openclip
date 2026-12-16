"""Small offline checks for the local gallery, without downloading the dataset."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from full_gallery import full_gallery as fg
from full_gallery import restore_images as restore
from demo_data.rebuild import restore_sample


class GalleryTests(unittest.TestCase):
    def test_demo_bad_candidate_then_retry_and_repair(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp)/'source.jpg', Path(tmp)/'images/a.jpg'
            row = dict(image_sha256=hashlib.sha256(b'good').hexdigest())
            src.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                restore_sample(row, dst, src)
            self.assertFalse(dst.exists())
            src.write_bytes(b'good')
            restore_sample(row, dst, src)
            self.assertEqual(dst.read_bytes(), b'good')
            dst.write_bytes(b'corrupt')
            restore_sample(row, dst, src)
            self.assertEqual(dst.read_bytes(), b'good')
            self.assertEqual(list(dst.parent.iterdir()), [dst])

    def test_bundled_demo_wins_over_lfs_pointer(self):
        with tempfile.TemporaryDirectory() as tmp, patch('demo_data.rebuild.ROOT', Path(tmp)):
            src = Path(tmp) / 'images/a.jpg'
            src.parent.mkdir()
            src.write_bytes(b'good')
            pack = Path(tmp) / '00000.zip'
            pack.write_bytes(b'version https://git-lfs.github.com/spec/v1\n')
            dst = Path(tmp) / 'restored/a.jpg'
            restore_sample({'image_sha256': hashlib.sha256(b'good').hexdigest()}, dst, archive=pack)
            self.assertEqual(dst.read_bytes(), b'good')

    def test_stale_cache_can_use_matching_release_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fg, 'CACHE', Path(tmp)):
            path = Path(tmp) / 'gallery.npz'
            np.savez(path, ids=['b', 'a'], fingerprint='old')
            original = path.read_bytes()
            x = np.eye(2, 512, dtype=np.float32)
            rows = [dict(article_id='a'), dict(article_id='b')]
            with patch.object(fg, 'load_published', return_value=(x, x, 'sha')) as published, \
                 patch.object(fg, 'check_reference') as check:
                images, texts, backend = fg.load(rows, 'new', verbose=False)
                published.assert_called_once_with(expected_key='new')
                check.assert_called_once_with(rows, images, texts, verbose=False)
            self.assertEqual(backend, 'published')
            self.assertEqual(path.read_bytes(), original)

    def test_fingerprint_covers_caption_and_gpu_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'full_gallery').mkdir()
            for name in ('openclip.npz', 'data.csv', 'image_encoder.py', 'text_encoder.py',
                         'preprocess_text.py', 'preprocess_image.py', 'clip.py',
                         'full_gallery/gallery_accel.py'):
                (root / name).write_bytes(b'v1\n')
            with patch.object(fg, 'ROOT', root), patch.object(fg, 'SOURCE', root/'data.csv'):
                initial = fg.fingerprint()
                gpu = root / 'full_gallery/gallery_accel.py'
                gpu.write_bytes(b'v1\r\n')
                self.assertEqual(initial, fg.fingerprint())
                gpu.write_bytes(b'v2\n')
                self.assertNotEqual(initial, fg.fingerprint())
                gpu.write_bytes(b'v1\n')
                def headline_only(row):
                    return row['headline']
                with patch.object(fg, 'gallery_row', headline_only):
                    self.assertNotEqual(initial, fg.fingerprint())

    def test_published_data_validation_and_lfs_pointer(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fg, 'PUBLISHED', Path(tmp)):
            target = Path(tmp) / 'embeddings.npz'
            vectors = np.eye(2, 512, dtype=np.float32)
            np.savez(target, image_embeddings=vectors, text_embeddings=vectors)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            (Path(tmp) / 'metrics.json').write_text(
                json.dumps(dict(embeddings_sha256=digest, candidates=2)), encoding='utf-8')
            images, texts, sha = fg.load_published()
            self.assertEqual(sha, digest)
            np.testing.assert_array_equal(images, texts)
            target.write_bytes(target.read_bytes() + b'x')
            with self.assertRaises(SystemExit):
                fg.load_published()
            target.write_text('version https://git-lfs.github.com/spec/v1\n', encoding='ascii')
            with self.assertRaisesRegex(SystemExit, 'git lfs pull'):
                fg.load_published()

    def test_clean_caption_and_missing_caption(self):
        row = dict(article_id='a', caption='  A &amp; B\n', headline=' Some   news ', url='test')
        self.assertEqual(fg.gallery_row(row)['text'], 'A & B Some news')
        row['caption'] = ''
        self.assertEqual(fg.gallery_row(row)['text'], 'Some news')

    def test_restore_validates_bytes_before_saving_or_reusing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(restore, 'IMAGES', Path(tmp)):
            row = dict(article_id='a', image_url='unused',
                       image_sha256=hashlib.sha256(b'good').hexdigest())
            path = Path(tmp) / 'a.jpg'
            with patch.object(restore, 'fetch', return_value=b'bad'), \
                 patch.object(restore, 'encode_jpeg', side_effect=lambda data: data):
                with self.assertRaises(ValueError):
                    restore.restore(row)
                self.assertFalse(path.exists())
                path.write_bytes(b'good')
                self.assertEqual(restore.restore(row), 'cached')

    def test_skip_incomplete_chunks_and_require_all_pairs(self):
        rows = [dict(article_id=str(i), image_sha256=hashlib.sha256(b'x').hexdigest())
                for i in range(201)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(fg, 'IMAGES', Path(tmp)):
            (Path(tmp) / '200.jpg').write_bytes(b'x')
            chunks = fg.ready_chunks('image', rows, 0)
            self.assertEqual(next(chunks), (200, 201))
            with self.assertRaises(SystemExit):
                next(chunks)
            self.assertEqual(list(fg.ready_chunks('text', rows, 0)), [(0, 200), (200, 201)])

    def test_reject_wrong_ids_or_stale_cache(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fg, 'CACHE', Path(tmp)):
            np.savez(Path(tmp) / 'gallery.npz', ids=['b', 'a'], fingerprint='new')
            gallery = [{'article_id': 'a'}, {'article_id': 'b'}]
            for key in ('old', 'new'):
                with self.assertRaises(SystemExit):
                    fg.load(gallery, key)

    def test_validate_vectors(self):
        batch = np.zeros((2, 512), dtype=np.float32)
        batch[:, 0] = 1
        fg.validate(batch, 2)
        for invalid in [batch[:, :-1], batch.astype('float64'), batch * 0, batch * np.nan]:
            with self.assertRaises(ValueError):
                fg.validate(invalid, 2)

    def test_resume_keeps_checkpoints_until_gallery_is_verified(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(fg, 'CACHE', Path(tmp)), \
             patch.object(fg, 'CLIP'), patch.object(fg, 'ready_chunks', return_value=[(0, 1)]):
            folder = Path(tmp) / 'trial-numpy'
            folder.mkdir()
            rows = [dict(article_id='one')]
            chunk = np.eye(1, 512, dtype=np.float32)
            for mode in ('text', 'image'):
                np.save(folder / f'{mode}_00000.npy', chunk)
            with patch.object(fg, 'check_reference', side_effect=ValueError('not verified')):
                with self.assertRaises(ValueError):
                    fg.build(rows, rows, 'trial', 1, 0)
            self.assertEqual(len(list(folder.glob('*.npy'))), 2)
            self.assertFalse((Path(tmp) / 'gallery.npz').exists())
            with patch.object(fg, 'check_reference'):
                fg.build(rows, rows, 'trial', 1, 0)
                images, texts, backend = fg.load(rows, 'trial')
            self.assertFalse(folder.exists())
            self.assertEqual(backend, 'numpy')
            np.testing.assert_array_equal(images, chunk)
            np.testing.assert_array_equal(texts, chunk)


if __name__ == '__main__':
    unittest.main()
