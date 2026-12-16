"""Exercise cross-process exclusion and release using a temporary cache."""
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from full_gallery.build_lock import build_lock


ROOT = Path(__file__).resolve().parents[1]
ACQUIRE = """\
import sys
from full_gallery.build_lock import build_lock
with build_lock(sys.argv[1]):
    print("acquired")
"""
HOLD = """\
import sys, time
from pathlib import Path
from full_gallery.build_lock import build_lock
with build_lock(sys.argv[1]):
    Path(sys.argv[2]).touch()
    time.sleep(120)
"""


class BuildLockTests(unittest.TestCase):
    def try_acquire(self, cache):
        return subprocess.run(
            [sys.executable, '-B', '-X', 'utf8', '-c', ACQUIRE, str(cache)],
            cwd=ROOT, capture_output=True, encoding='utf-8', timeout=10,
        )

    def test_contention_then_normal_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'new' / 'cache'
            with build_lock(cache):
                result = self.try_acquire(cache)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('建库正在进行', result.stderr)
            self.assertTrue((cache / 'build.lock').is_file())
            result = self.try_acquire(cache)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), 'acquired')

    def test_exception_releases_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'build failed'):
                with build_lock(tmp):
                    raise RuntimeError('build failed')
            result = self.try_acquire(tmp)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_killed_owner_releases_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / 'cache'
            ready = Path(tmp) / 'ready'
            with subprocess.Popen(
                [sys.executable, '-B', '-c', HOLD, str(cache), str(ready)], cwd=ROOT,
            ) as owner:
                try:
                    deadline = time.monotonic() + 10
                    while not ready.exists():
                        self.assertIsNone(owner.poll(), 'Owner exited before acquiring lock')
                        self.assertLess(time.monotonic(), deadline, 'Owner timed out')
                        time.sleep(0.02)
                    result = self.try_acquire(cache)
                    self.assertIn('建库正在进行', result.stderr)
                finally:
                    owner.kill()
                    owner.wait(timeout=10)
            result = self.try_acquire(cache)
            self.assertEqual(result.returncode, 0, result.stderr)
