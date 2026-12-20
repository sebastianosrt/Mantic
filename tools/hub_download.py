"""Resumable, size- and SHA-256-pinned Hugging Face downloads to independent local files."""
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import shutil
import stat
import sys
import time

from tools.source_integrity import file_hash, stamped_hash

# Bounded requests also work for the 110 GB Engram files. Keep only a small buffer in memory.
RANGE_BYTES = 1 << 30


def local_size(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f'Expected an independent regular file: {path}')
    return info.st_size


@dataclass(frozen=True)
class Asset:
    repo: str
    revision: str
    filename: str
    path: Path
    size: int
    digest: str

    @property
    def partial(self):
        return self.path.with_name(f'.{self.path.name}.{self.digest[:16]}.part')

    def remaining(self):
        size = local_size(self.path)
        if size is not None:
            if size != self.size:
                raise ValueError(f'Incorrect asset size: {self.path}. Move it aside before retrying.')
            return 0
        part = local_size(self.partial) or 0
        if part > self.size:
            raise ValueError(f'Oversized partial download: {self.partial}. Move it aside before retrying.')
        return self.size - part


def disk_space(assets, *, reservations=()):
    """Missing bytes plus any (directory, bytes) for preparation, grouped by filesystem."""
    devices = {}
    downloads = [(asset.path.parent, asset.remaining()) for asset in assets]
    for folder, needed in [*downloads, *reservations]:
        while not folder.exists():
            folder = folder.parent
        if not folder.is_dir():
            raise ValueError(f'Not a directory: {folder}')
        device = folder.stat().st_dev
        if device not in devices:
            devices[device] = (folder, 0, shutil.disk_usage(folder).free)
        where, total, free = devices[device]
        devices[device] = (where, total + needed, free)
    return list(devices.values())


def transfer(asset, stream, progress):
    """Resume the pinned file at the end of our private partial. Never append an unexpected byte range."""
    try:
        from huggingface_hub import hf_hub_url
        from huggingface_hub.utils import build_hf_headers, http_stream_backoff, httpx
    except ImportError as e:
        raise ValueError('Install the downloader with .venv/bin/python -m pip install -r requirements.lock') from e

    url = hf_hub_url(asset.repo, asset.filename, revision=asset.revision)
    headers = {**build_hf_headers(), 'Accept-Encoding': 'identity'}
    while stream.tell() < asset.size:
        start = stream.tell()
        end = min(start + RANGE_BYTES, asset.size) - 1
        headers['Range'] = f'bytes={start}-{end}'
        try:
            with http_stream_backoff('GET', url, headers=headers, timeout=60, retry_on_exceptions=()) as response:
                response.raise_for_status()
                whole = response.status_code == 200 and start == 0 and end + 1 == asset.size
                if not whole and (response.status_code != 206 or
                                  response.headers.get('content-range') != f'bytes {start}-{end}/{asset.size}'):
                    raise ValueError(f'Unexpected byte range from Hugging Face for {asset.filename}')
                for chunk in response.iter_bytes(chunk_size=4 << 20):
                    if stream.tell() + len(chunk) > end + 1:
                        raise ValueError(f'Excess data for {asset.filename}')
                    stream.write(chunk)
                    progress(len(chunk))
        except httpx.HTTPError as e:
            # Redirect targets can contain temporary signed URLs. Keep them out of the setup log.
            status = getattr(getattr(e, 'response', None), 'status_code', None)
            reason = f'HTTP {status}' if status else type(e).__name__
            raise OSError(f'Hugging Face download failed ({reason}) for {asset.filename}. Retry to resume.') from None
        if stream.tell() != end + 1:
            raise OSError(f'Incomplete transfer of {asset.filename}. Retry to resume.')


def meter(action, index, total, done=0):
    """Progress on stderr for the picker. Keep stdout available for the headless JSON records."""
    last = 0.0

    def update(count):
        nonlocal done, last
        done += count
        if time.monotonic() - last >= 1 or done == total:
            last = time.monotonic()
            print(f'{action} {index} {done}/{total} bytes', file=sys.stderr,
                  end='\n' if done == total else '\r', flush=True)
    update(0)
    return update


def download_file(asset, index):
    """Keep the partial locked through verification and publication, including when a retry only needs to hash."""
    part = asset.partial
    part.parent.mkdir(parents=True, exist_ok=True)
    with open(part, 'ab', opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'Download already in progress: {asset.path}') from None
        if local_size(part) != stream.tell() or stream.tell() > asset.size:
            raise ValueError(f'Invalid partial download: {part}')
        if stream.tell() < asset.size:
            print(f'Downloading {asset.filename}', file=sys.stderr, flush=True)
            transfer(asset, stream, meter('Downloading', index, asset.size, stream.tell()))
            stream.flush()
        if local_size(part) != asset.size:
            raise ValueError(f'Incomplete download: {part}')
        file_hash(part, asset.digest, meter('Verifying', index, asset.size), publish_as=asset.path)


def restore_file(asset, index, verify_only):
    path = asset.path
    size = local_size(path)
    if size is None and not verify_only:
        download_file(asset, index)
    else:
        if size is None:
            raise ValueError(f'Expected an independent regular file: {path}')
        if size != asset.size:
            raise ValueError(f'Incorrect asset size: {path}')
        actual = stamped_hash(path) or file_hash(path, asset.digest, meter('Verifying', index, asset.size))
        if actual != asset.digest:
            raise ValueError(f'Incorrect asset SHA-256: {path}')
    return {'path': str(path), 'bytes': asset.size, 'sha256': asset.digest}
