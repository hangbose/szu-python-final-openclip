"""Exclusive operating-system lock shared by all builders of a gallery cache."""
import errno
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def build_lock(cache_dir):
    """Fail immediately if a different build already owns this cache."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Keep the same file across runs. Removing it could let two processes
    # lock different files at the same path. Closing the handle releases it.
    with (cache_dir / 'build.lock').open('a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0)
                # Windows supports locking a byte range beyond end of file.
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                raise SystemExit('全量建库正在进行，请等待当前进程完成后再试。') from None
            raise
        yield
