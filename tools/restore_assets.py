"""Download missing pinned model files from Hugging Face and verify their complete identity."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

from mantic_config import (ROOT, DRAFT, ENGRAM, MODELS, OWN_ENGRAM, SHARD,
                           load, model_files, verify_1214)
from tools import nemochonk
from tools.download_catalog import read_catalog
from tools.flash1214 import ATOMIC, LAYOUTS, projector_path
from tools.hub_download import Asset, disk_space, local_size, restore_file


@dataclass(frozen=True)
class Download:
    model: str
    folder: Path
    files: list[Asset]
    checkpoint: int | str
    companion_only: bool = False


def catalog():
    return read_catalog(ROOT)


def registered_folder(base, name, spec, models):
    """Reuse a configured destination or an existing local registration for this bundle."""
    registered = base.get('models', {})
    layout = LAYOUTS.get(name, ATOMIC)
    default = name + '/' + layout.folder if spec['checkpoint'] == 1214 else name
    folder = Path(base['model_dir']).parent / spec.get('folder', default)
    if name in registered:
        return name, Path(registered[name])
    for alias, location in registered.items():
        existing = Path(location)
        if existing == folder or (name == nemochonk.DERISKED_ID and nemochonk.is_derisked(existing)):
            return alias, existing
        # The two AtomicChat sources have identical shard names, so distinguish
        # them by manifest. The other publishers have unique first shard names.
        if spec['checkpoint'] != 1214 or alias in models:
            continue
        if layout != ATOMIC:
            if existing.name == layout.folder and (existing / layout.shard(1)).is_file():
                return alias, existing
        elif existing.name == 'IQ2_XXS':
            manifest = existing.parent / 'SHA256SUMS'
            pin = spec['files']['SHA256SUMS']
            try:
                if (local_size(manifest) == pin['bytes'] and
                        hashlib.sha256(manifest.read_bytes()).hexdigest() == pin['sha256']):
                    return alias, existing
            except (OSError, ValueError):
                continue
    return name, folder


def nemo_inventory(cfg, model, models):
    directory = nemochonk.dmtp_folder(cfg)
    draft = models[nemochonk.DMTP_ID]
    pin = draft['files'][nemochonk.DMTP]
    companion = Asset(draft['repo'], draft['revision'], nemochonk.DMTP,
                      directory / nemochonk.DMTP, pin['bytes'], pin['sha256'])
    if model == nemochonk.DMTP_ID:
        return Download(model, directory, [companion], 'nemochonk', companion_only=True)

    spec = models[model]
    name, folder = registered_folder(cfg, model, spec, models)
    if any(folder.glob('*.gguf')) or any(p.name not in spec['files'] for p in folder.glob('*.safetensors')):
        raise ValueError(f'{name} needs a separate folder. Another model exists in {folder}.')
    files = [Asset(spec['repo'], spec['revision'], filename, folder / filename, pin['bytes'], pin['sha256'])
             for filename, pin in spec['files'].items()]
    return Download(name, folder, [*files, companion], 'nemochonk')


def inventory(config, model='base', ablate=False, *, entries=None):
    """Resolve the same destinations for the picker preview, headless downloads and verification."""
    entries = catalog() if entries is None else entries
    models = entries['models']
    if model not in models:
        raise ValueError(f'Unknown download {model!r}. Choose from {", ".join(models)}')
    spec = models[model]
    builtin = model in MODELS
    cfg = load(config, model=model if builtin else 'base', ablate=ablate, engram=OWN_ENGRAM)
    if spec['checkpoint'] == 'nemochonk':
        if ablate:
            raise ValueError('--ablate applies to the base checkpoint only')
        return nemo_inventory(cfg, model, models)
    if builtin:
        name, folder = model, Path(cfg['model_dir'])
    else:
        name, folder = registered_folder(cfg, model, spec, models)
        expected = {Path(f).name for f in spec['files']}
        if any(p.name not in expected for p in folder.glob('*-of-*.gguf')):
            raise ValueError(f'{name} needs a separate folder. Another shard set exists in {folder}.')

    if spec['checkpoint'] == 1214:
        from tools.setup_model import configured
        layout = LAYOUTS.get(model, ATOMIC)
        projector = projector_path(folder, layout, configured(config))
    files = []
    for filename, pin in spec['files'].items():
        if spec['checkpoint'] == 1214:
            if folder.name != layout.folder:
                raise ValueError(f'{name} needs a {layout.folder} folder. Check {folder} in the configuration.')
            if filename in layout.vision and not projector:
                continue
            path = projector if filename in layout.vision and not layout.maya else folder.parent / filename
        else:
            path = folder / (filename if builtin else Path(filename).name)
        files.append(Asset(spec['repo'], spec['revision'], filename, path, pin['bytes'], pin['sha256']))

    if spec['checkpoint'] == 1017:
        shared = entries['shared_1017']

        def include(key, path):
            pin = shared[key]
            files.append(Asset(pin['repo'], pin['revision'], pin['file'], Path(path), pin['bytes'], pin['sha256']))

        if builtin:
            include('engram', model_files(cfg)[1][0])
        else:
            first = SHARD.fullmatch(files[0].path.name)
            if len(files) < int(first['total']):
                table = folder / ENGRAM
                include('engram', table if table.exists() else Path(cfg['model_dir']) / ENGRAM)
        include('draft', Path(cfg['draft_dir']) / DRAFT)
        if cfg.get('mmproj_file'):
            include('mmproj', cfg['mmproj_file'])
        if ablate:
            include('overlay', cfg['overlay_file'])
    return Download(name, folder, files, spec['checkpoint'])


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
    if model not in MODELS and not verify_only and inventory(config, model) != plan:
        raise ValueError('The configured download destination changed. Reload the picker.')
    if model not in MODELS and not plan.companion_only:
        from tools.setup_model import configured, inspect_folder, register_model
        base = load(config, model='base', engram=OWN_ENGRAM)
        if plan.checkpoint == 1214 and model not in LAYOUTS:
            verify_1214({'draft_dir': plan.folder.parent}, [a.path for a in plan.files if a.filename != 'SHA256SUMS'])
        inspect_folder(plan.folder, base['model_dir'])
        if plan.checkpoint == 'nemochonk':
            nemochonk.verify_template()
        if not verify_only:
            # Discovery can see the new folder before it is in the YAML.
            if plan.model not in (configured(config).get('models') or {}):
                register_model(config, plan.model, plan.folder)
            label = 'NemoChonk' if plan.checkpoint == 'nemochonk' else f'Flash {plan.checkpoint}'
            print(f'{label} is available as --model {plan.model}', file=sys.stderr)
    return [rows[asset.path] for asset in plan.files]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    try:
        models = catalog()['models']
    except (OSError, ValueError) as e:
        parser.error(str(e))
    parser.add_argument('--config', type=Path, default=ROOT / 'mantic.yaml')
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--list', action='store_true', help='list available downloads and exit')
    which.add_argument('--model', choices=models, default='base', help='catalog name (default: base)')
    for name, spec in models.items():
        if 'alias' in spec:
            which.add_argument(spec['alias'], dest='model', action='store_const', const=name, help=spec['label'])
    which.add_argument('--ablate', action='store_true', help='also restore the base attention overlay')
    parser.add_argument('--verify-only', action='store_true', help='Check files in place without downloads or registration')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.list:
        for name, spec in models.items():
            print(f"{name}\t{spec['label']}")
        return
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
