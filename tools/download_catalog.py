"""Read the ordered download catalog and validate source pins before resolving local paths."""
from pathlib import Path
import re

import yaml

from mantic_config import MODEL_NAME, MODELS, RESERVED_MODELS, SHARD, builtin_shards
from tools import nemochonk
from tools.flash1214 import ATOMIC, LAYOUTS


class CatalogLoader(yaml.SafeLoader):
    """Reject duplicate model IDs, filenames and fields instead of silently losing an entry."""

    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep)
        if len(result) != len(node.value):
            raise ValueError(f'duplicate key in mapping at line {node.start_mark.line + 1}')
        return result


def relative_path(value):
    return (isinstance(value, str) and value and not Path(value).is_absolute()
            and all(part not in ('', '.', '..') for part in value.split('/'))
            and not any(c in value for c in '\\\t\r\n\0'))


def check_source(key, source):
    repo = source.get('repo') if isinstance(source, dict) else None
    if not relative_path(repo) or not re.fullmatch(r'[\w.-]+/[\w.-]+', repo):
        raise ValueError(f'{key} needs a Hugging Face repo (owner/name)')
    revision = source.get('revision')
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{40}', revision):
        raise ValueError(f'{key} needs a pinned 40-character revision')


def check_file(filename, pin):
    if not relative_path(filename) or not isinstance(pin, dict):
        raise ValueError(f'invalid file entry {filename!r}')
    if type(pin.get('bytes')) is not int or pin['bytes'] <= 0:
        raise ValueError(f'{filename} needs a positive byte count')
    digest = pin.get('sha256')
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError(f'{filename} needs a SHA-256 digest')


def check_layout(name, spec):
    files = spec['files']
    if name in (nemochonk.DERISKED_ID, nemochonk.DMTP_ID) or spec.get('checkpoint') == 'nemochonk':
        if name == nemochonk.DERISKED_ID:
            expected = {k: v for k, v in nemochonk.DERISKED_TARGET.items() if k != 'chat_template.jinja'}
            if spec.get('folder') != nemochonk.DERISKED:
                raise ValueError(f'{name} needs the Derisked folder')
        elif name == nemochonk.DMTP_ID and 'folder' not in spec:
            expected = {nemochonk.DMTP: nemochonk.DMTP_HASH}
        else:
            raise ValueError(f'Unsupported NemoChonk download layout for {name}')
        if spec.get('checkpoint') != 'nemochonk' or {k: v['sha256'] for k, v in files.items()} != expected:
            raise ValueError(f'{name} must match the pinned NemoChonk assets')
        return
    if name in LAYOUTS and spec.get('checkpoint') != 1214:
        raise ValueError(f'{name} needs checkpoint 1214')
    if spec.get('checkpoint') == 1214 and name not in MODELS:
        layout = LAYOUTS.get(name, ATOMIC)
        if 'folder' in spec and Path(spec['folder']).name != layout.folder:
            raise ValueError(f'{name} needs a {layout.folder} folder')
        if set(files) != layout.files():
            raise ValueError(f'{name} needs all {layout.count} {layout.folder} shards and matching companions')
        return
    if spec.get('checkpoint') != 1017:
        raise ValueError(f'{name} needs a supported checkpoint (1017 or 1214)')
    if name in MODELS:
        # The built-in packs have a fixed layout, including the Coder subdirectory.
        if 'folder' in spec:
            raise ValueError(f'Configure the built-in {name} folder in mantic.yaml')
        if set(files) != {str(p) for p in builtin_shards(name)}:
            raise ValueError(f'{name} must match the built-in shard layout')
        return
    # Extra 1017 quants use the same local folder format as the picker's Add action.
    names = {Path(path).name for path in files}
    first = SHARD.fullmatch(min(names))
    if not first or 'Flash-1214-' in first['prefix'] or ' ' in first['prefix'] or int(first['total']) < 2:
        raise ValueError(f'{name} needs a Flash 1017 GGUF shard set')
    total = int(first['total'])
    expected = {f"{first['prefix']}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total)}
    last = f"{first['prefix']}-{total:05d}-of-{total:05d}.gguf"
    if len(names) != len(files) or names not in (expected, expected | {last}):
        raise ValueError(f'{name} needs one complete shard set (only the final Engram shard may be omitted)')


def read_catalog(root):
    path = root / 'config/downloads.yaml'
    try:
        catalog = yaml.load(path.read_text(), Loader=CatalogLoader)
        if not isinstance(catalog, dict) or not isinstance(catalog.get('models'), dict) or not catalog['models']:
            raise ValueError('expected a nonempty models mapping')
        aliases = {'--help', '--config', '--ablate', '--report', '--verify-only', '--model', '--list'}
        for name, spec in catalog['models'].items():
            if not isinstance(name, str) or not MODEL_NAME.fullmatch(name) or name in RESERVED_MODELS:
                raise ValueError(f'invalid model name {name!r}')
            check_source(name, spec)
            if not isinstance(spec.get('label'), str) or not spec['label'].strip():
                raise ValueError(f'{name} needs a label')
            if 'folder' in spec and not relative_path(spec['folder']):
                raise ValueError(f'{name} needs a relative folder')
            if 'alias' in spec:
                alias = spec['alias']
                if not isinstance(alias, str) or not re.fullmatch('--[a-z0-9][a-z0-9-]*', alias) or alias in aliases:
                    raise ValueError(f'invalid or duplicate alias for {name}')
                aliases.add(alias)
            if not isinstance(spec.get('files'), dict) or not spec['files']:
                raise ValueError(f'{name} needs a files mapping')
            for filename, pin in spec['files'].items():
                check_file(filename, pin)
            check_layout(name, spec)
        if nemochonk.DERISKED_ID in catalog['models'] and nemochonk.DMTP_ID not in catalog['models']:
            raise ValueError('Derisked requires the shared DMTP-5 download')
        shared = catalog.get('shared_1017')
        if not isinstance(shared, dict):
            raise ValueError('expected a shared_1017 mapping')
        for key in ('engram', 'draft', 'mmproj', 'overlay'):
            pin = shared.get(key)
            check_source(key, pin)
            check_file(pin.get('file'), pin)
        return catalog
    except (ValueError, yaml.YAMLError) as e:
        raise ValueError(f'{path}: {e}') from e
