#!/usr/bin/env python3
"""Build a DS4.1 overlay pack using a source manifest; never rewrite weights.

The patch is the attention overlay: exactly one attn_output_b tensor a layer, in the base's own encoding.

The base's metadata-only first shard stays first, the patch follows, and the
remaining base shards follow it. The native reader resolves duplicate tensors
in that order. Expert offsets and the existing dense/Engram assets are retained.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

try:
    from .gguf_reader import GGUFFile
    from .shard_manifest import read_manifest, write_manifest, write_source_hashes
except ImportError:
    from gguf_reader import GGUFFile
    from shard_manifest import read_manifest, write_manifest, write_source_hashes


def hash_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build_overlay(pack, patch, output):
    pack, patch, output = Path(pack).resolve(), Path(patch).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('Overlay destination already exists; existing files are never overwritten')
    native = (pack / 'native_experts.txt').read_text()
    match = re.search(r'absolute offsets in ([^,\n]+)', native)
    first = match.group(1) if match else ''
    split = re.fullmatch(r'(.+)-00001-of-(\d{5})\.gguf', first)
    if not split:
        raise ValueError('Expected a split GGUF pack with a metadata-only first shard')
    total = int(split.group(2))
    paths = ([p for _, p in read_manifest(pack)] if (pack / 'shards.txt').exists() else
             [pack.parent / f'{split.group(1)}-{i:05d}-of-{total:05d}.gguf'
              for i in range(1, total + 1)])
    sources = [GGUFFile(p) for p in paths]
    base = sources[0]
    if base.tensors or base.metadata.get('general.architecture') != 'deepseek41':
        raise ValueError('Overlay requires a DS4.1 metadata-only first shard')
    edit = GGUFFile(patch)
    layers = base.metadata['deepseek41.block_count']
    expected = {f'blk.{i}.attn_output_b.weight' for i in range(layers)}
    if (edit.metadata.get('general.architecture') != 'deepseek41' or
            len(edit.tensors) != len(expected) or {t.name for t in edit.tensors} != expected):
        raise ValueError('Patch must contain exactly one attention-output tensor per layer')
    originals = {}
    for source in sources:
        for tensor in source.tensors:
            if tensor.name in expected:
                if tensor.name in originals:
                    raise ValueError('Duplicate attention tensor in base model')
                originals[tensor.name] = (source, tensor)
    for tensor in edit.tensors:
        if tensor.name not in originals:
            raise ValueError(f'Missing base tensor: {tensor.name}')
        source, original = originals[tensor.name]
        if (tensor.shape != original.shape or tensor.type_id != original.type_id or
                not tensor.expected_bytes() or tensor.expected_bytes() != original.expected_bytes()):
            raise ValueError(f'Patch tensor layout mismatch: {tensor.name}')
        for reader, row in ((source, original), (edit, tensor)):
            if reader.data_start + row.offset + row.expected_bytes() > reader.path.stat().st_size:
                raise ValueError(f'Truncated tensor: {row.name}')
    # Changed tensors must be loaded from GGUF, not from the pack's dense.bin.
    index = (pack / 'index.txt').read_text()
    rows = {r[0]: r for line in index.splitlines() if (r := line.split()) and not line.startswith('#')}
    if any(name not in rows or rows[name][9] != '8' or rows[name][4] != '0' for name in expected):
        raise ValueError('Patched tensors must be native quantized rows in index.txt')
    ordered = [paths[0], patch, *paths[1:]]
    names = [f'overlay-{i:05d}-of-{len(ordered):05d}.gguf' for i in range(1, len(ordered) + 1)]
    mapping = {paths[0].name: names[0], **{p.name: n for p, n in zip(paths[1:], names[2:])}}
    # Replace shard names only; all expert offsets and byte counts stay intact.
    pattern = re.compile('|'.join(re.escape(name) for name in mapping))
    native = pattern.sub(lambda m: mapping[m.group()], native)
    index = pattern.sub(lambda m: mapping[m.group()], index)
    output.mkdir(parents=True)
    try:
        target = output / 'pack'
        target.mkdir()
        write_manifest(target, zip(names, ordered))
        for source in pack.iterdir():
            if source.name not in ('native_experts.txt', 'index.txt', 'shards.txt', 'sources.sha256'):
                if source.is_dir():
                    shutil.copytree(source, target / source.name)
                else:
                    shutil.copyfile(source, target / source.name)
        (target / 'native_experts.txt').write_text(native)
        (target / 'index.txt').write_text(index)
        known = {}
        if (pack / 'sources.sha256').exists():
            hashes = {line.split()[2]: line.split()[0] for line in (pack / 'sources.sha256').read_text().splitlines()}
            known = {str(path): hashes[alias] for alias, path in read_manifest(pack)}
        write_source_hashes(target, known)
        # Pin the patch and small controls; reuse the base manifest for shared assets.
        hashed = [target / 'native_experts.txt', target / 'index.txt', target / 'shards.txt', target / 'sources.sha256', patch]
        manifest = {'pack': str(target), 'patch': str(patch), 'tensors': sorted(expected),
                    'sha256': {str(p): hash_file(p) for p in hashed},
                    'sizes': {str(p): p.stat().st_size for p in ordered},
                    'symlinks': {str(p): str(p.resolve()) for p in output.rglob('*') if p.is_symlink()},
                    'original_weights_modified': False}
        (output / 'overlay.json').write_text(json.dumps(manifest, indent=2) + '\n')
        return manifest
    except BaseException:
        # Only remove the new directory created by this invocation, never its symlink targets.
        shutil.rmtree(output)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', required=True)
    parser.add_argument('--patch', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    print(json.dumps(build_overlay(args.pack, args.patch, args.out), indent=2))


if __name__ == '__main__':
    main()
