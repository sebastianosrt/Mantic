"""Restore the pinned model as regular files and verify its complete identity."""
import argparse
import json
from pathlib import Path
import subprocess

from mantic_config import ROOT, DRAFT, OWN_ENGRAM, load, model_files
from tools.source_integrity import file_hash, stamped_hash


def verify(path, size, digest):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f'Expected an independent regular file: {path}')
    if path.stat().st_size != size:
        raise ValueError(f'Incorrect asset size: {path}')
    actual = stamped_hash(path) or file_hash(path, digest)
    if actual != digest:
        raise ValueError(f'Incorrect asset SHA-256: {path}')
    return {'path': str(path), 'bytes': size, 'sha256': actual}


def downloads(cfg, pins):
    """Yield the pinned repository, revision, destination and repository-relative names."""
    model = cfg['model']
    shards, engrams = model_files(cfg)
    folder = Path(cfg['model_dir'])
    repo = pins['coder_repo'] if model == 'coder' else pins['model_repo']
    revision = pins['model_revision' if model == 'base' else model + '_revision']
    yield repo, revision, folder, [str(p.relative_to(folder)) for p in shards]
    yield pins['model_repo'], pins['model_revision'], engrams[0].parent, [engrams[0].name]
    yield pins['draft_repo'], pins['draft_revision'], Path(cfg['draft_dir']), [DRAFT]
    if cfg['variant'] == 'ablate':
        yield pins['overlay_repo'], pins['overlay_revision'], Path(cfg['overlay_file']).parent, [pins['overlay_filename']]


def restore(cfg, verify_only=False):
    pins = json.loads((ROOT / 'config/models.lock.yaml').read_text())
    rows = []
    for repo, revision, folder, names in downloads(cfg, pins):
        overlay = repo == pins['overlay_repo']
        paths = [Path(cfg['overlay_file']) if overlay else folder / name for name in names]
        missing = [name for name, path in zip(names, paths) if not path.exists() and not path.is_symlink()]
        if missing and not verify_only:
            folder.mkdir(parents=True, exist_ok=True)
            subprocess.run(['hf', 'download', repo, *missing, '--revision', revision,
                            '--local-dir', str(folder), '--max-workers', '4'], check=True)
            if overlay:
                source = folder / names[0]
                verify(source, pins['overlay_bytes'], pins['overlay_sha256'])
                if source != paths[0]:
                    source.rename(paths[0])
        for path in paths:
            if overlay:
                row = verify(path, pins['overlay_bytes'], pins['overlay_sha256'])
            else:
                row = verify(path, pins['file_sizes'][path.name], pins['sha256'][path.name])
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--small', dest='model', action='store_const', const='small', default='base')
    which.add_argument('--coder', dest='model', action='store_const', const='coder')
    which.add_argument('--ablate', action='store_true', help='also restore the base attention overlay')
    parser.add_argument('--verify-only', action='store_true', help='Check files in place without downloads')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    try:
        cfg = load(args.config, model=args.model, ablate=args.ablate, engram=OWN_ENGRAM)
        rows = restore(cfg, args.verify_only)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps({'verified': True, 'assets': rows}, indent=2) + '\n')
    except FileNotFoundError as e:
        if e.filename == 'hf':
            parser.error('Install the Hugging Face CLI (hf) or use --verify-only with existing files')
        parser.error(str(e))
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        parser.error(str(e))


if __name__ == '__main__':
    main()
