"""Restore the ten images, cases and independent teacher reference from data.csv."""
import argparse
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]


def restore_sample(row, target, local=None, archive=None):
    """Keep valid targets and publish a replacement only after checking its bytes."""
    expected = row['image_sha256']
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        return
    bundled = ROOT / 'images' / target.name
    if local is not None and local.is_file():
        data = local.read_bytes()
    elif (target.resolve() != bundled.resolve() and bundled.is_file()
          and hashlib.sha256(bundled.read_bytes()).hexdigest() == expected):
        data = bundled.read_bytes()
    elif archive is not None and archive.is_file():
        if archive.stat().st_size < 1024:
            raise OSError(f'Incomplete {archive.name}. Run git lfs pull first.')
        with ZipFile(archive) as pack:
            data = pack.read(target.name)
    else:
        with urlopen(row['image_url'], timeout=20) as response:
            payload = response.read()
        with Image.open(io.BytesIO(payload)) as image:
            image = image.convert('RGB')
            image.thumbnail((512, 512))
            output = io.BytesIO()
            image.save(output, format='JPEG', quality=88)
            data = output.getvalue()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Image SHA-256 mismatch: ' + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(data)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Output demo_data directory')
    parser.add_argument('--source-root', type=Path, help='Copy restored dataset images instead of downloading')
    args = parser.parse_args()
    # The course release contains the full CSV in the project root.
    # cases.json gives the original order of the ten reference vectors.
    template = json.loads((ROOT / 'cases.json').read_text(encoding='utf-8'))
    with (ROOT.parent / 'data.csv').open(encoding='utf-8-sig', newline='') as f:
        lookup = {r['article_id']: (i, r) for i, r in enumerate(csv.DictReader(f))}
    rows = [lookup[r['article_id']] for r in template['gallery']]
    gallery = []
    for index, row in rows:
        image_path = 'images/' + Path(row['image_path']).name
        target = args.root / image_path
        local = args.source_root / row['image_path'] if args.source_root else None
        pack = ROOT.parent / 'full_gallery/data/images' / f'{index // 1000 * 1000:05d}.zip'
        restore_sample(row, target, local, pack)
        caption = ' '.join(html.unescape(row['caption']).split())
        headline = ' '.join(html.unescape(row['headline']).split())
        gallery.append(dict(article_id=row['article_id'], image=image_path, caption=caption, headline=headline,
                            text=(caption + ' ' + headline).strip(), url=row['url'], image_url=row['image_url']))
    if [r['text'] for r in gallery] != [r['text'] for r in template['gallery']]:
        raise ValueError('Demo texts do not match the reference order')
    reference = ROOT / 'reference.npz'
    if not reference.is_file():
        reference = PROJECT / 'openclip_teacher/runs/current/demo_reference.npz'
    with np.load(reference, allow_pickle=False) as data:
        if data['tokens'].shape != (10, 77):
            raise ValueError('Invalid teacher reference')
    for source, name in ((ROOT / 'cases.json', 'cases.json'), (reference, 'reference.npz')):
        target = args.root / name
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
    print('Restored 10 checked images, cases.json and independent reference.npz')


if __name__ == '__main__':
    main()
