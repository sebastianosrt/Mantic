"""Prepare Mantic's pack controls without rewriting model tensor bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from mantic_config import ROOT, SHARD, draft_path, load, model_files, pack_dir, validate_assets, verify_1214
from tools.ds41_overlay import build_overlay
from tools.shard_manifest import write_manifest, write_source_hashes
from tools.source_integrity import stamped_hash


def hashing(sources, every=2.0):
    """Says how far the reading of the sources that have no current hash stamp is - minutes for a model's shards -
    a line every `every` seconds (./mantic.sh's screen makes its progress bar of them)."""
    total = sum(p.stat().st_size for p in sources if stamped_hash(p) is None)
    if not total:
        return None
    done, said = 0, 0.0

    def progress(count):
        nonlocal done, said
        done += count
        if time.monotonic() - said >= every or done >= total:
            said = time.monotonic()
            print(f'hashing the model files: {done / 1e9:.1f} of {total / 1e9:.1f} GB', flush=True)
    return progress


def prepare(cfg):
    shards, engrams = model_files(cfg)
    if cfg.get("checkpoint") == "1214":
        sources = [*shards, *engrams, draft_path(cfg)]
        if cfg.get("mmproj_file"):
            sources.append(Path(cfg["mmproj_file"]))
        verify_1214(cfg, sources, prepare=True, progress=hashing(sources))
    if any(not engram.is_file() or engram.is_symlink() for engram in engrams):
        raise ValueError('Engram must be a standalone regular file')
    pack = pack_dir(cfg, ablate=False)   # the pack as converted (--ablate's is built over it, below)
    if not pack.exists():
        staging = pack.with_name(f'.{pack.name}-preparing')
        if staging.exists():
            raise ValueError(f'Incomplete earlier pack preparation: {staging}')
        try:
            # (an added model whose folder has the set's last shard: the converter finds the Engram table there
            #  itself, and naming the file again would give it the table twice)
            own = len(engrams) == 1 and engrams[0].parent == shards[0].parent and SHARD.fullmatch(engrams[0].name)
            named = [] if own else [arg for engram in engrams for arg in ('--engram', str(engram))]
            subprocess.run([sys.executable, str(ROOT / 'tools/iq_pack.py'), '--gguf',
                            str(shards[0]), '--out', str(staging), *named, '--compat-bf16'], check=True)
            entries = [(p.name, p) for p in (*shards, *engrams)]
            write_manifest(staging, entries)
            write_source_hashes(staging, progress=hashing([p for _, p in entries]))
            staging.rename(pack)
        except BaseException:
            if staging.exists():
                shutil.rmtree(staging)
            raise
    if cfg['variant'] == 'ablate':
        out = Path(cfg['args'][1]).parent
        if not out.exists():
            build_overlay(pack, cfg['overlay_file'], out)
        else:
            manifest = json.loads((out / 'overlay.json').read_text())
            if Path(manifest['patch']).resolve() != Path(cfg['overlay_file']).resolve():
                raise ValueError('Existing overlay uses another patch; choose a fresh output directory')
    files = validate_assets(cfg, binary=False)
    manifest = {'variant': cfg['variant'], 'engram': cfg.get('engram'),
                'files': {str(p): {'bytes': p.stat().st_size} for p in files},
                'controls_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in files if p.suffix != '.gguf' and p.name != 'dense.bin'}}
    output = ROOT / 'runtime/manifests' / (cfg.get('setup', cfg['variant']) + '.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + '\n')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--ablate', action='store_true')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--small', dest='model', action='store_const', const='small',
                       help='the IQ1_M checkpoint (small_dir)')
    which.add_argument('--coder', dest='model', action='store_const', const='coder',
                       help='the Coder checkpoint (coder_dir)')
    which.add_argument('--model', dest='model', metavar='NAME',
                       help="a model of mantic.yaml's `models:` (or base, small, coder)")
    parser.add_argument('--engram', metavar='NAME',
                        help="the Engram tables: iq4_nl (the checkpoint's own) or one of mantic.yaml's `engrams:` "
                             "(default: the file's `engram:`)")
    args = parser.parse_args()
    print(prepare(load(args.config, ablate=args.ablate, model=args.model, engram=args.engram)))


if __name__ == '__main__':
    main()
