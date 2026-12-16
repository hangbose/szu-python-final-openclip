"""Build, check and use a full gallery from the student release without teacher files."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import argparse
import hashlib
import html
import inspect
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np

# Support both "python -m full_gallery" and launching this file in an IDE.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clip import CLIP
from full_gallery.build_lock import build_lock
from full_gallery.restore_images import CACHE, IMAGES, ROOT, SOURCE, matches, read_rows
from full_gallery.retrieval_metrics import evaluate
from test import Test

PUBLISHED = Path(__file__).resolve().parent / 'data'


def gallery_row(row):
    caption = ' '.join(html.unescape(row['caption']).split())
    headline = ' '.join(html.unescape(row['headline']).split())
    return dict(article_id=row['article_id'], image=row['article_id'] + '.jpg',
                url=row['url'], caption=caption, headline=headline,
                text=(caption + ' ' + headline).strip())


def fingerprint():
    h = hashlib.sha256()
    for path in (SOURCE, ROOT / 'openclip.npz'):
        with path.open('rb') as stream:
            h.update(hashlib.file_digest(stream, 'sha256').digest())
    # Include the image/text preprocessing, CPU and GPU encoders, as well as
    # how the caption and headline are combined. Ignore Git newline conversion.
    for name in ('preprocess_image.py', 'preprocess_text.py', 'image_encoder.py',
                 'text_encoder.py', 'clip.py', 'full_gallery/gallery_accel.py'):
        code = (ROOT / name).read_text(encoding='utf-8')
        h.update(hashlib.sha256(code.encode('utf-8')).digest())
    for func in (gallery_row, _build_locked):
        h.update(hashlib.sha256(inspect.getsource(func).encode('utf-8')).digest())
    return h.hexdigest()


def validate(array, size):
    if array.shape != (size, 512) or array.dtype != np.float32 or not np.allclose(
            (array * array).sum(axis=1), 1, atol=1e-4):
        raise ValueError('Invalid embedding shape, dtype or normalization')


def check_reference(gallery, images, texts, *, verbose=True):
    demo = json.loads((ROOT / 'demo_data/cases.json').read_text(encoding='utf-8'))
    lookup = {r['article_id']: i for i, r in enumerate(gallery)}
    idx = [lookup[r['article_id']] for r in demo['gallery']]
    with np.load(ROOT / 'demo_data/reference.npz', allow_pickle=False) as ref:
        for key, array in [('image_embeddings', images), ('text_embeddings', texts)]:
            np.testing.assert_allclose(array[idx], ref[key], rtol=5e-4, atol=5e-5)
            if verbose:
                print(key, 'reference max abs error:', float(np.max(np.abs(array[idx]-ref[key]))))


def ready_chunks(kind, rows, wait):
    """Process complete chunks out of order while downloads are still running."""
    pending = list(range(0, len(rows), 200))
    deadline = time.monotonic() + wait
    while pending:
        delayed = []
        for first in pending:
            last = min(first + 200, len(rows))
            if kind == 'image':
                # Check existence first to avoid hashing an incomplete chunk on every poll.
                paths = [IMAGES / (r['article_id'] + '.jpg') for r in rows[first:last]]
                if not paths[-1].is_file() or not all(p.is_file() for p in paths):
                    delayed.append(first)
                    continue
                for i, path in enumerate(paths, first):
                    if not matches(path, rows[i]):
                        raise SystemExit(f'Invalid {path}. Run python -m full_gallery.restore_images and resume --build.')
            yield first, last
            deadline = time.monotonic() + wait
        pending = delayed
        if pending:
            if time.monotonic() >= deadline:
                raise SystemExit(f'{len(pending)} incomplete image chunks. Run python -m full_gallery.restore_images and resume --build.')
            time.sleep(3)


def build(rows, gallery, key, batch, wait, gpu=False):
    with build_lock(CACHE):
        _build_locked(rows, gallery, key, batch, wait, gpu)


def _replace_gallery(temp, destination):
    # A Windows reader can briefly hold an open archive without delete sharing.
    for attempt in range(51):
        try:
            temp.replace(destination)
            return
        except PermissionError:
            if os.name != 'nt' or attempt == 50:
                raise
            time.sleep(0.1)


def _build_locked(rows, gallery, key, batch, wait, gpu):
    backend = 'cuda' if gpu else 'numpy'
    directory = CACHE / (key + '-' + backend)
    directory.mkdir(parents=True, exist_ok=True)
    model = CLIP()
    if gpu:
        from full_gallery.gallery_accel import accelerate
        accelerator = accelerate(model)
    start = time.monotonic()
    for kind in ('text', 'image'):
        vectors = np.empty((len(rows), 512), dtype=np.float32)
        completed = 0
        for first, last in ready_chunks(kind, rows, wait):
            target = directory / f'{kind}_{first:05d}.npy'
            if target.is_file():
                chunk = np.load(target, allow_pickle=False)
                validate(chunk, last-first)
                vectors[first:last] = chunk
                completed += last - first
                continue
            for i in range(first, last, batch):
                end = min(i + batch, last)
                if kind == 'text':
                    inputs = model.preprocess_text([r['text'] for r in gallery[i:end]])
                else:
                    inputs = np.concatenate([model.preprocess_image(IMAGES / r['image'])
                                             for r in gallery[i:end]])
                if gpu:
                    out = accelerator(kind, inputs)
                else:
                    out = model.text_encoder(inputs) if kind == 'text' else model.image_encoder(inputs)
                validate(out, end-i)
                vectors[i:end] = out
            with target.with_suffix('.tmp').open('wb') as f:
                np.save(f, vectors[first:last], allow_pickle=False)
            target.with_suffix('.tmp').replace(target)
            completed += last - first
            print(f'{kind} {completed}/{len(rows)} | {time.monotonic()-start:.0f}s', flush=True)
        if kind == 'text':
            texts = vectors
        else:
            images = vectors
    check_reference(gallery, images, texts)
    temp = CACHE / 'building.npz'
    np.savez(temp, image_embeddings=images, text_embeddings=texts,
             ids=np.array([r['article_id'] for r in rows]), fingerprint=key, backend=backend)
    _replace_gallery(temp, CACHE / 'gallery.npz')
    # Keep checkpoints on interruption, but retire only our known chunks after publication.
    for kind in ('image', 'text'):
        for offset in range(0, len(rows), 200):
            (directory / f'{kind}_{offset:05d}.npy').unlink(missing_ok=True)
    if not any(directory.iterdir()):
        directory.rmdir()


def query_rows(rows):
    return [dict(gallery_row(row), archive_offset=row['archive_offset'],
                 image_sha256=row['image_sha256']) for row in rows]


def load(gallery, key, *, verbose=True):
    path = CACHE / 'gallery.npz'
    backend = None
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            ids = [r['article_id'] for r in gallery]
            if str(data['fingerprint']) == key and data['ids'].tolist() == ids:
                images, texts = data['image_embeddings'], data['text_embeddings']
                backend = str(data['backend'])
            elif verbose:
                print('本地缓存与当前版本不匹配，正在检查仓库附带的配对特征。')
    if backend is None:
        images, texts, _ = load_published(expected_key=key)
        backend = 'published'
    for array in (images, texts):
        validate(array, len(gallery))
    check_reference(gallery, images, texts, verbose=verbose)
    return images, texts, backend


def load_local_gallery():
    """Adapt the validated local cache to the original test.py CLI."""
    gallery = query_rows(read_rows())
    images, texts, _ = load(gallery, fingerprint(), verbose=False)
    return gallery, images, texts, IMAGES


def load_published(*, expected_key=None):
    """Read the paired vectors only. No model, article text or image files needed."""
    path = PUBLISHED / 'embeddings.npz'
    meta = json.loads((PUBLISHED / 'metrics.json').read_text(encoding='utf-8'))
    if expected_key is not None and expected_key != meta.get('fingerprint'):
        raise SystemExit('当前 CSV、权重或编码器与发布的特征不符。请执行 git lfs pull 或重新建库。')
    if not path.is_file() or path.stat().st_size < 1024:
        raise SystemExit('缺少完整的特征文件。请安装 Git LFS 后在仓库根目录执行 git lfs pull。')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != meta['embeddings_sha256']:
            raise SystemExit('特征文件校验失败。请检查仓库版本并执行 git lfs pull。')
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as features:
            images = features['image_embeddings']
            texts = features['text_embeddings']
    for array in (images, texts):
        validate(array, meta['candidates'])
    return images, texts, digest


def save_metrics(report):
    CACHE.mkdir(parents=True, exist_ok=True)
    # Concurrent evaluations should each publish one complete JSON file.
    value = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with NamedTemporaryFile(dir=CACHE, delete=False, mode='w', encoding='utf-8') as f:
        temp = Path(f.name)
        f.write(value)
    try:
        temp.replace(CACHE / 'metrics.json')
    finally:
        temp.unlink(missing_ok=True)


def show_metrics(report):
    count = report['candidates']
    print(f'\n每个方向各 {count:,} 次查询，每次在全部 {count:,} 个候选中检索。')
    for key, label in [('image_to_text', '图搜文'), ('text_to_image', '文搜图')]:
        scores = report[key]
        print(f'\n{label}')
        for k in (1, 5, 10):
            recall = scores[f'R@{k}']
            print(f'  Top {k:<2}    {recall:8.3%}    {round(recall * count):,} / {count:,}')
        print(f"  平均排名 {scores['mean_rank']:.3f}    中位排名 {scores['median_rank']:g}")
    print('\n按 data.csv 同行配对统计。课程包未标明独立测试集划分。')
    print('结果文件', CACHE / 'metrics.json')


class LocalGallery(Test):
    def __init__(self, gallery, images, texts):
        self.model = CLIP()
        self.gallery, self.images, self.texts = gallery, images, texts
        self.image_root = IMAGES

    def show(self, results, kind):
        best = results[0]
        print(f"Top 1 / {len(self.gallery):,}  |  余弦相似度 {best['score']:.4f}")
        if kind == 'text':
            print(best['image'])
        print('标题', best['headline'])
        if best['caption']:
            print('图注', best['caption'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', help='Encode all pairs and save resumable chunks')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--gpu', action='store_true', help='Use optional GPU acceleration only for cache building')
    parser.add_argument('--wait', type=int, default=0, help='Seconds to wait for the next complete image chunk')
    parser.add_argument('--evaluate', action='store_true', help='Run both retrieval directions over all pairs')
    parser.add_argument('--text')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.batch < 1 or args.wait < 0:
        parser.error('Expected --batch >= 1 and --wait >= 0')
    evaluate_only = args.evaluate and not (args.build or args.text or args.image or args.interactive)
    if evaluate_only and not (CACHE / 'gallery.npz').is_file():
        images, texts, digest = load_published()
        print('正在使用仓库附带的配对特征复测。')
        report = evaluate(images, texts)
        report.update(source='full_gallery/data/embeddings.npz', embeddings_sha256=digest,
                      positive='same row', embeddings='float32', scoring='float64',
                      tie_break='earlier CSV row')
        save_metrics(report)
        show_metrics(report)
        return
    required = (SOURCE, ROOT / 'openclip.npz', ROOT / 'demo_data/cases.json',
                ROOT / 'demo_data/reference.npz')
    if not all(path.is_file() for path in required):
        parser.error('查询或建库需要课程包的 openclip.npz、data.csv 和 demo_data/。'
                     '仅复测仓库特征请运行 python -m full_gallery --evaluate。')
    rows = read_rows()
    gallery = query_rows(rows)
    key = fingerprint()
    if args.build:
        build(rows, gallery, key, args.batch, args.wait, args.gpu)
    images, texts, backend = load(gallery, key)
    print(f'Loaded {len(gallery)} pairs ({backend}, FP32).')
    if args.evaluate:
        report = evaluate(images, texts)
        report.update(fingerprint=key, backend=backend, source='data.csv', positive='same row',
                      embeddings='float32', scoring='float64', tie_break='earlier CSV row')
        save_metrics(report)
        show_metrics(report)
    interactive = args.interactive or not (args.evaluate or args.build or args.text or args.image)
    if interactive or args.text or args.image:
        lab = LocalGallery(gallery, images, texts)
        for kind, query in (('text', args.text), ('image', args.image)):
            if query:
                results = lab.text_to_image(query) if kind == 'text' else lab.image_to_text(query)
                lab.show(results, kind)
                if args.output:
                    lab.save(results, args.output / kind)
        if interactive:
            lab.interact(args.output)


if __name__ == '__main__':
    main()
