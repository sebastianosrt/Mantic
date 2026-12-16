"""Local SHA-256 cache invalidated by file replacement, writes and metadata changes."""
import hashlib
import json
import os
from pathlib import Path


def stamped_hash(path):
    """The SHA-256 file_hash() recorded for this file, or None when no stamp says it for the file as it is now (its
    inode, size and times): the check of a start, which never rereads hundreds of GB."""
    path = Path(path)
    stamp = path.with_name(path.name + '.sha256-verified.json')
    try:
        st = path.stat()
        if stamp.is_symlink() or not stamp.is_file() or stamp.stat().st_size >= 1024:
            return None
        saved = json.loads(stamp.read_text())
        if saved.get('version') != 1 or saved.get('file') != [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
                                                              st.st_ctime_ns]:
            return None
        digest = saved.get('sha256', '')
        return digest if len(digest) == 64 and len(bytes.fromhex(digest)) == 32 else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def file_hash(path, expected=None, progress=None, *, publish_as=None):
    """The file's SHA-256: its stamp's when one speaks for the file as it is, else read now (progress(bytes) as the
    reading goes on - a model's shards take minutes) and stamped. A download can be published at a new path only
    after it matches the pin, with a stamp for its final inode and times."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f'Expected an independent regular source: {path}')
    def fingerprint():
        st = path.stat()
        return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    before = fingerprint()
    stamp = path.with_name(path.name + '.sha256-verified.json')
    digest = None
    try:
        if not stamp.is_symlink() and stamp.is_file() and stamp.stat().st_size < 1024:
            saved = json.loads(stamp.read_text())
            if saved.get('version') == 1 and saved.get('file') == before:
                candidate = saved.get('sha256', '')
                if len(candidate) == 64 and len(bytes.fromhex(candidate)) == 32:
                    digest = candidate
    except (OSError, ValueError, TypeError):
        pass
    if digest is None:
        with path.open('rb') as stream:
            if progress is None:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            else:
                running = hashlib.sha256()
                while chunk := stream.read(1 << 24):
                    running.update(chunk)
                    progress(len(chunk))
                digest = running.hexdigest()
            try:   # The read leaves the file in the page cache: hundreds of GB of it before a model load is what
                # had systemd-oomd end an engine start here (19 Nov 2026). The copy is clean: let it go.
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except (AttributeError, OSError):
                pass
        if fingerprint() != before:
            raise ValueError(f'Source changed during verification: {path}')
    if expected is not None and digest != expected:
        raise ValueError(f'Source content changed (SHA-256 mismatch): {path}')
    if publish_as is not None:
        # Both names are in the same folder. link fails if another process already populated the destination.
        if expected is None or digest is None or fingerprint() != before:
            raise ValueError(f'Cannot publish unverified download: {path}')
        os.link(path, publish_as, follow_symlinks=False)
        path.unlink()
        path = Path(publish_as)
        after = fingerprint()
        if after[:4] != before[:4] or path.is_symlink() or path.stat().st_nlink != 1:
            raise ValueError(f'Source changed during publication: {path}')
        before = after
        stamp = path.with_name(path.name + '.sha256-verified.json')
    if digest is not None:
        temporary = stamp.with_suffix('.tmp')
        temporary.write_text(json.dumps({'version': 1, 'file': before, 'sha256': digest}) + '\n')
        temporary.replace(stamp)
    return digest
