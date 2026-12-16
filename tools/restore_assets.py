"""Download missing pinned model files from Hugging Face and verify their complete identity."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

from mantic_config import (ROOT, DRAFT, OWN_ENGRAM, PREFIX_1214, PROJECTOR_1214, load, model_files, verify_1214)
from tools.hub_download import Asset, disk_space, restore_file

FLASH_1214 = '1214-iq2_xxs'


@dataclass(frozen=True)
class Download:
    model: str
    folder: Path
    files: list[Asset]


def bundle_1214(base, pins):
    """Reuse a configured IQ2_XXS folder, even when the remaining shards are still missing."""
    models = base.get('models', {})
    folder = Path(base['model_dir']).parent / pins['repo'].split('/')[-1] / 'IQ2_XXS'
    name = FLASH_1214
    if name in models:
        folder = Path(models[name])
    else:
        for alias, location in models.items():
            existing = Path(location)
            if existing == folder or any(existing.glob(f'{PREFIX_1214}-*-of-00007.gguf')):
                name, folder = alias, existing
                break
    if folder.name != 'IQ2_XXS' or any(not p.name.startswith(PREFIX_1214 + '-') for p in folder.glob('*-of-*.gguf')):
        raise ValueError(f'{name} needs a separate 1214 IQ2_XXS folder. Check {folder} in the configuration.')
    files = [Asset(pins['repo'], pins['revision'], filename, folder.parent / filename, size, pins['sha256'][filename])
             for filename, size in pins['file_sizes'].items() if filename != PROJECTOR_1214 or base.get('mmproj_file')]
    return Download(name, folder, files)


def downloads(cfg, pins):
    """The pinned 1017 shards and their companions at the configured destinations."""
    model = cfg['model']
    shards, engrams = model_files(cfg)
    folder = Path(cfg['model_dir'])
    repo = pins['coder_repo'] if model == 'coder' else pins['model_repo']
    revision = pins['model_revision' if model == 'base' else model + '_revision']
    for path in shards:
        yield Asset(repo, revision, str(path.relative_to(folder)), path,
                    pins['file_sizes'][path.name], pins['sha256'][path.name])
    for key, path in [('model', engrams[0]), ('draft', Path(cfg['draft_dir']) / DRAFT)]:
        yield Asset(pins[key + '_repo'], pins[key + '_revision'], path.name, path,
                    pins['file_sizes'][path.name], pins['sha256'][path.name])
    overlay = cfg['overlay_file'] if cfg['variant'] == 'ablate' else None
    for key, path in [('mmproj', cfg.get('mmproj_file')), ('overlay', overlay)]:
        if path:
            yield Asset(pins[key + '_repo'], pins[key + '_revision'], pins[key + '_filename'], Path(path),
                        pins[key + '_bytes'], pins[key + '_sha256'])


def inventory(config, model='base', ablate=False):
    """Resolve the same destinations for the picker preview, headless downloads and verification."""
    pins = json.loads((ROOT / 'config/models.lock.yaml').read_text())
    cfg = load(config, model='base' if model == FLASH_1214 else model, ablate=ablate, engram=OWN_ENGRAM)
    if model == FLASH_1214:
        return bundle_1214(cfg, pins['flash_1214'])
    return Download(model, Path(cfg['model_dir']), list(downloads(cfg, pins)))


def restore(config, model='base', *, ablate=False, verify_only=False):
    plan = inventory(config, model, ablate)
    if not verify_only:
        for folder, needed, free in disk_space(plan.files):
            if needed > free:
                raise ValueError(f'Insufficient space on {folder} ({needed / 1e9:.2f} GB needed, {free / 1e9:.2f} GB free)')
    rows = {}
    # Reject corrupt local files before starting any network transfers.
    files = sorted(plan.files, key=lambda a: not a.path.exists())
    for i, asset in enumerate(files, 1):
        row = restore_file(asset, f'{i}/{len(files)}', verify_only)
        rows[asset.path] = row
        print(json.dumps(row), flush=True)
    if model == FLASH_1214:
        from tools.setup_model import inspect_folder, register_model
        base = load(config, model='base', engram=OWN_ENGRAM)
        verify_1214({'draft_dir': plan.folder.parent}, [a.path for a in plan.files if a.filename != 'SHA256SUMS'])
        inspect_folder(plan.folder, base['model_dir'])
        if not verify_only:
            if inventory(config, model) != plan:
                raise ValueError('The configured download destination changed. Reload the picker.')
            if plan.model not in base.get('models', {}):
                register_model(config, plan.model, plan.folder)
            print(f'Flash 1214 is available as --model {plan.model}', file=sys.stderr)
    return [rows[asset.path] for asset in plan.files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'mantic.yaml')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--small', dest='model', action='store_const', const='small', default='base')
    which.add_argument('--coder', dest='model', action='store_const', const='coder')
    which.add_argument('--1214', dest='model', action='store_const', const=FLASH_1214,
                       help='restore and register Flash 1214 IQ2_XXS')
    which.add_argument('--ablate', action='store_true', help='also restore the base attention overlay')
    parser.add_argument('--verify-only', action='store_true', help='Check files in place without downloads or registration')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    try:
        rows = restore(args.config, args.model, ablate=args.ablate, verify_only=args.verify_only)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps({'verified': True, 'assets': rows}, indent=2) + '\n')
    except (OSError, ValueError) as e:
        parser.error(str(e))
    except KeyboardInterrupt:
        parser.exit(130, '\nInterrupted. Repeat the download to resume.\n')


if __name__ == '__main__':
    main()
