"""Restore and verify the 20,000 images listed in the student release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
import time
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.full_gallery'
IMAGES = CACHE / 'images'
SOURCE = ROOT / 'data.csv'
COUNT = 20000
PACKS = Path(__file__).resolve().parent / 'data' / 'images'
PACK_SIZE = 1000
local = threading.local()


def read_rows():
    if not SOURCE.is_file() or SOURCE.stat().st_size < 1024:
        raise SystemExit('缺少完整的 data.csv。请先安装 Git LFS 并执行 git lfs pull。')
    with SOURCE.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != COUNT or len({r['article_id'] for r in rows}) != COUNT:
        raise ValueError('Expected 20,000 unique article IDs in data.csv')
    for index, row in enumerate(rows):
        row['archive_offset'] = index // PACK_SIZE * PACK_SIZE
        name = row['article_id'] + '.jpg'
        if Path(name).name != name or row['image_path'] != 'raw/images/' + name:
            raise ValueError('Unexpected path: ' + row['image_path'])
        url = urlsplit(row['image_url'])
        if url.scheme != 'https' or url.netloc != 'static01.nyt.com':
            raise ValueError('Unexpected image source: ' + url.netloc)
    return rows


def fetch(url):
    # Optional connection reuse. The standard library is sufficient if requests is absent.
    try:
        import requests
    except ImportError:
        with urlopen(url, timeout=20) as response:
            return response.read()
    if not hasattr(local, 'session'):
        local.session = requests.Session()
    response = local.session.get(url, timeout=(10, 20))
    response.raise_for_status()
    return response.content


def encode_jpeg(payload):
    with Image.open(io.BytesIO(payload)) as image:
        image = image.convert('RGB')
        image.thumbnail((512, 512))
        output = io.BytesIO()
        image.save(output, format='JPEG', quality=88)
        return output.getvalue()


def matches(path, row):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == row['image_sha256']


def restore(row, *, offline=False):
    name = row['article_id'] + '.jpg'
    target = IMAGES / name
    if matches(target, row):
        return 'cached'
    demo = ROOT / 'demo_data/images' / name
    if matches(demo, row):
        data = demo.read_bytes()
        status = 'local'
    elif 'archive_offset' in row and (PACKS / f"{row['archive_offset']:05d}.zip").exists():
        archive = PACKS / f"{row['archive_offset']:05d}.zip"
        if archive.stat().st_size < 1024:
            raise OSError(f'{archive.name} 只有 LFS 指针。请执行 git lfs pull。')
        # Read only the desired member. Never extract archive paths to disk.
        with ZipFile(archive) as pack:
            data = pack.read(name)
        status = 'packaged'
    elif offline:
        raise FileNotFoundError(f'缺少 {name}，请执行 git lfs pull 或恢复图片。')
    else:
        data = encode_jpeg(fetch(row['image_url']))
        status = 'downloaded'
    if hashlib.sha256(data).hexdigest() != row['image_sha256']:
        raise ValueError('JPEG SHA-256 mismatch')
    IMAGES.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix='.part', delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    try:
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return status


def safe_restore(row):
    try:
        return restore(row), None
    except Exception as exc:
        return 'failed', f'{type(exc).__name__}: {exc}'[:500]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=12, choices=range(1, 33))
    parser.add_argument('--tries', type=int, default=3)
    args = parser.parse_args()
    if args.tries < 1:
        parser.error('--tries must be positive')
    pending = read_rows()
    IMAGES.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    counts = dict(cached=0, local=0, packaged=0, downloaded=0)
    for attempt in range(1, args.tries + 1):
        failed = []
        errors = {}
        if attempt > 1:
            time.sleep(min(30, 2 ** attempt))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, (row, (status, error)) in enumerate(zip(pending, pool.map(safe_restore, pending)), 1):
                if error:
                    failed.append(row)
                    errors[row['article_id']] = error
                else:
                    counts[status] += 1
                if i % 200 == 0 or i == len(pending) or i == 20:
                    elapsed = time.monotonic() - start
                    print(f'Pass {attempt} | verified {sum(counts.values())}/{COUNT} | '
                          f'failed this pass {len(failed)} | {elapsed:.0f}s | {counts}', flush=True)
        if not failed:
            (CACHE / 'download_errors.json').unlink(missing_ok=True)
            return
        (CACHE / 'download_errors.json').write_text(json.dumps(errors, indent=2), encoding='utf-8')
        pending = failed
    raise SystemExit(f'{len(pending)} missing images. See {CACHE / "download_errors.json"} and rerun to retry.')


if __name__ == '__main__':
    main()
