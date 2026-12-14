"""Ordered GGUF source resolution without filesystem aliases."""
from pathlib import Path
try:
    from .source_integrity import file_hash
except ImportError:
    from source_integrity import file_hash

MAGIC = 'MANTIC_SHARDS_V1'


def read_manifest(pack):
    path = Path(pack) / 'shards.txt'
    lines = path.read_text().splitlines()
    if not lines or lines[0] != MAGIC:
        raise ValueError('Invalid shard manifest version')
    entries = []
    seen = set()
    for line in lines[1:]:
        fields = line.split('\t')
        if len(fields) != 2:
            raise ValueError('Invalid shard manifest row')
        alias, filename = fields
        source = Path(filename)
        if not alias or '/' in alias or any(c.isspace() for c in alias) or alias in seen or not source.is_absolute():
            raise ValueError('Invalid or duplicate shard alias')
        if source.is_symlink() or not source.is_file() or source.stat().st_nlink != 1:
            raise ValueError(f'Shard must be a regular file: {source}')
        seen.add(alias)
        entries.append((alias, source))
    if not entries:
        raise ValueError('Empty shard manifest')
    return entries


def write_manifest(pack, entries):
    rows = [MAGIC]
    seen = set()
    for alias, source in entries:
        source = Path(source).absolute()
        filename = str(source)
        if any(c in alias + filename for c in '\t\r\n'):
            raise ValueError('Shard names cannot contain tabs or newlines')
        if not alias or '/' in alias or any(c.isspace() for c in alias) or alias in seen:
            raise ValueError('Invalid or duplicate shard alias')
        if source.is_symlink() or not source.is_file() or source.stat().st_nlink != 1:
            raise ValueError(f'Shard must be a regular file with one link: {source}')
        seen.add(alias)
        rows.append(alias + '\t' + filename)
    if len(rows) == 1:
        raise ValueError('Empty shard manifest')
    path = Path(pack) / 'shards.txt'
    temporary = path.with_suffix('.tmp')
    temporary.write_text('\n'.join(rows) + '\n')
    temporary.replace(path)


def write_source_hashes(pack, known=None, progress=None):
    """Pin source content, independent of location; known hashes come from verified restoration. progress(bytes):
    called as a source without a current hash stamp is read."""
    rows = []
    for alias, path in read_manifest(pack):
        digest = (known or {}).get(str(path))
        digest = file_hash(path, digest, progress)
        rows.append(f'{digest} {path.stat().st_size} {alias}')
    (Path(pack) / 'sources.sha256').write_text('\n'.join(rows) + '\n')
