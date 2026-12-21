"""Fresh checkout defaults and per-checkpoint restoration without model downloads."""
import contextlib
import hashlib
import io
import sys
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

import model_fixture as fixture
from mantic_config import DRAFT, DRAFT_1214, ENGRAM, MODELS, PREFIX_1214, PROJECTOR_1214, ROOT, load
from tools import hub_download, nemochonk, restore_assets
from tools.restore_assets import inventory, restore
from tools.source_integrity import stamped_hash


FLASH_1214 = '1214-iq2_xxs'
STANDARD_1214 = '1214-standard-iq2_xxs'


def pin(data):
    return {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


class ReleaseSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='mantic setup ')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / 'mantic.yaml'
        self.config.write_bytes((ROOT / 'mantic.example.yaml').read_bytes())
        self.pins = restore_assets.catalog()

        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def pin_fixture(self):
        (self.root / 'config').mkdir(exist_ok=True)
        (self.root / 'config/downloads.yaml').write_text(yaml.safe_dump(self.pins, sort_keys=False))
        self.enterContext(patch.object(restore_assets, 'ROOT', self.root))

    def test_example_follows_config_and_loader_defaults(self):
        example = load(self.config)
        self.config.write_text('{}')
        defaults = load(self.config)
        for key in ('model_dir', 'draft_dir', 'overlay_file', 'small_dir', 'coder_dir'):
            self.assertEqual(example[key], defaults[key])
            self.assertTrue(Path(example[key]).is_relative_to(self.root))

    def test_nemo_registration_resume_and_shared_draft(self):
        self.config.write_text('default_model: small\nnemochonk_dmtp_dir: shared\n')
        original = self.config.read_bytes()
        files = inventory(self.config, nemochonk.DERISKED_ID).files
        self.assertEqual(len(files), 8)
        companion = inventory(self.config, nemochonk.DMTP_ID)
        self.assertEqual(companion.files, [files[-1]])
        self.assertTrue(companion.companion_only)
        self.assertEqual(files[-1].path, self.root / 'shared' / nemochonk.DMTP)
        self.assertEqual(files[-1].digest, nemochonk.DMTP_HASH)
        self.assertEqual(sum(f.size for f in files), 64404828455)
        self.enterContext(patch.object(restore_assets, 'catalog', return_value=self.pins))
        for key in (nemochonk.DERISKED_ID, nemochonk.DMTP_ID):
            specs = self.pins['models'][key]['files']
            for name in specs:
                specs[name] = pin(name.encode())

        def fetch(asset, stream, progress):
            stream.write(asset.filename.encode()[stream.tell():])

        with patch.object(hub_download, 'transfer', side_effect=fetch) as transfer:
            restore(self.config, nemochonk.DMTP_ID)
            self.assertEqual(transfer.call_count, 1)
            self.assertEqual(self.config.read_bytes(), original)
            first = inventory(self.config, nemochonk.DERISKED_ID).files[0]
            first.partial.parent.mkdir(exist_ok=True, parents=True)
            first.partial.write_bytes(first.filename.encode()[:6])
            with self.assertRaisesRegex(ValueError, 'regular file'):
                restore(self.config, nemochonk.DERISKED_ID, verify_only=True)
            self.assertEqual(self.config.read_bytes(), original)
            rows = restore(self.config, nemochonk.DERISKED_ID)
            self.assertEqual(transfer.call_count, 8)
            self.assertFalse(first.partial.exists())
            self.assertEqual(load(self.config)['model'], 'small')
            self.assertIn(nemochonk.DERISKED_ID, yaml.safe_load(self.config.read_text())['models'])
            self.assertEqual(load(self.config, model=nemochonk.DERISKED_ID)['args'][3], str(files[-1].path))
            self.assertEqual(restore(self.config, nemochonk.DERISKED_ID, verify_only=True), rows)
            files[-1].path.write_bytes(b'x' * len(nemochonk.DMTP))
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                restore(self.config, nemochonk.DERISKED_ID)
            self.assertEqual(transfer.call_count, 8)

    def test_nemo_existing_external_registration(self):
        folder = self.root / 'external' / nemochonk.DERISKED
        draft = folder.parent / nemochonk.DMTP_FOLDER / nemochonk.DMTP
        draft.parent.mkdir(parents=True)
        draft.touch()
        self.config.write_text(f'models:\n  custom: {folder}\n')
        plan = inventory(self.config, nemochonk.DERISKED_ID)
        self.assertEqual((plan.model, plan.folder), ('custom', folder))
        self.assertEqual(plan.files[-1].path, draft)
        self.assertEqual(inventory(self.config, nemochonk.DMTP_ID).files, [plan.files[-1]])
        self.assertEqual(load(self.config, model='custom')['args'][3], str(draft))
        folder.mkdir()
        (folder / nemochonk.GGUF).touch()
        with self.assertRaisesRegex(ValueError, 'separate folder'):
            inventory(self.config, nemochonk.DERISKED_ID)

    def test_nemo_catalog_requires_pinned_companion(self):
        self.pin_fixture()
        path = self.root / 'config/downloads.yaml'
        draft = self.pins['models'].pop(nemochonk.DMTP_ID)
        path.write_text(yaml.safe_dump(self.pins))
        with self.assertRaisesRegex(ValueError, 'shared DMTP-5'):
            restore_assets.catalog()
        draft['files'][nemochonk.DMTP]['sha256'] = 'f' * 64
        self.pins['models'][nemochonk.DMTP_ID] = draft
        path.write_text(yaml.safe_dump(self.pins))
        with self.assertRaisesRegex(ValueError, 'pinned NemoChonk'):
            restore_assets.catalog()

    def test_bad_config(self):
        self.config.write_text('port: [')
        with self.assertRaisesRegex(ValueError, 'Invalid YAML'):
            load(self.config)
        self.config.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Missing configuration'):
            load(self.config)

    def test_catalog_rejects_bad_entries_before_any_transfer(self):
        self.pin_fixture()
        path = self.root / 'config/downloads.yaml'
        original = path.read_text()
        spec = self.pins['models']['small']
        pin = next(iter(spec['files'].values()))
        for change in (dict(revision='main'), dict(folder='../outside'), dict(alias='--coder'),
                       dict(files={'../shard.gguf': pin}), dict(files={}), dict(checkpoint=9999)):
            with self.subTest(change=change), patch.dict(spec, change):
                path.write_text(yaml.safe_dump(self.pins))
                with self.assertRaisesRegex(ValueError, 'downloads.yaml'):
                    inventory(self.config, 'small')
        path.write_text(original + '\nmodels: {}\n')
        with self.assertRaisesRegex(ValueError, 'duplicate key'):
            restore_assets.catalog()

    def test_headless_aliases_and_listing(self):
        with patch.object(restore_assets, 'restore') as run:
            for args, name in [([], 'base'), (['--small'], 'small'), (['--coder'], 'coder'),
                               (['--1214'], FLASH_1214), (['--1214-standard'], STANDARD_1214),
                               (['--model', 'small'], 'small')]:
                with patch.object(sys, 'argv', ['restore', '--config', str(self.config), *args]):
                    restore_assets.main()
                run.assert_called_once_with(self.config, name, ablate=False, verify_only=False)
                run.reset_mock()
            with patch.object(sys, 'argv', ['restore', '--list']), contextlib.redirect_stdout(io.StringIO()) as out:
                restore_assets.main()
            self.assertEqual(out.getvalue().splitlines(), [f"{k}\t{v['label']}" for k, v in self.pins['models'].items()])
            run.assert_not_called()

    def test_new_1017_entry_can_reuse_the_shared_table(self):
        source = fixture.shards(self.root / 'src', 5)
        spec = dict(label='New quant', checkpoint=1017, repo='owner/quants', revision='a' * 40,
                    files={f'quant/{p.name}': pin(p.read_bytes()) for p in source})
        self.pins['models']['custom'] = spec
        self.pin_fixture()
        plan = inventory(self.config, 'custom')
        self.assertEqual(plan.folder, self.root / 'models/custom')
        self.assertEqual([a.path for a in plan.files[:-2]], [plan.folder / p.name for p in source])
        self.assertEqual(plan.files[-2].path, self.root / 'models/ds41' / ENGRAM)
        self.assertEqual(plan.files[-1].path, self.root / 'models/dspark' / DRAFT)

    def test_pinned_downloads(self):
        for model in ('base', 'small', 'coder'):
            with self.subTest(model=model):
                cfg = load(self.config, model=model)
                plan = inventory(self.config, model)
                *main, engram, draft = plan.files
                spec = self.pins['models'][model]
                self.assertEqual(plan.folder, Path(cfg['model_dir']))
                self.assertEqual(len(main), 5)
                self.assertEqual([a.filename for a in main], list(spec['files']))
                for a in main:
                    self.assertEqual((a.repo, a.revision, a.path),
                                     (spec['repo'], spec['revision'], plan.folder / a.filename))
                    self.assertEqual((a.size, a.digest), (spec['files'][a.filename]['bytes'],
                                                          spec['files'][a.filename]['sha256']))
                self.assertEqual(engram.path, self.root / 'models/ds41' / ENGRAM)
                self.assertEqual(draft.path, self.root / 'models/dspark' / DRAFT)
                for asset, key in [(engram, 'engram'), (draft, 'draft')]:
                    shared = self.pins['shared_1017'][key]
                    self.assertEqual((asset.size, asset.digest), (shared['bytes'], shared['sha256']))

    def test_1214_pins_and_configured_projectors(self):
        self.config.write_text('model_dir: weights/base\ndraft_dir: draft\n')
        plan = inventory(self.config, FLASH_1214)
        self.assertEqual(plan.folder.parent.parent, self.root / 'weights')
        self.assertEqual(plan.folder.name, 'IQ2_XXS')
        names = {f'IQ2_XXS/{PREFIX_1214}-{i:05d}-of-00007.gguf' for i in range(1, 8)}
        self.assertEqual({a.filename for a in plan.files}, names | {'SHA256SUMS', DRAFT_1214})
        self.assertEqual(sum(a.size for a in plan.files), 257497825510)
        for asset in plan.files:
            self.assertEqual(asset.revision, '8ebd5685c00539a003fbb429018072a561609d60')
            self.assertEqual(asset.path, plan.folder.parent / asset.filename)
            self.assertRegex(asset.digest, '^[0-9a-f]{64}$')
        self.config.write_text(self.config.read_text() + 'mmproj_file: vision/custom.gguf\n')
        projector = inventory(self.config, FLASH_1214).files[-1]
        self.assertEqual(projector.path, plan.folder.parent / PROJECTOR_1214)
        for model in MODELS:
            projector = inventory(self.config, model).files[-1]
            self.assertEqual(projector.filename, self.pins['shared_1017']['mmproj']['file'])
            self.assertEqual(projector.path, self.root / 'vision/custom.gguf')

    def test_standard_1214_uses_its_own_repository_and_folder(self):
        self.config.write_text('model_dir: weights/base\nmmproj_file: vision/custom.gguf\n')
        plan = inventory(self.config, STANDARD_1214)
        other = inventory(self.config, FLASH_1214)
        repo = 'AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF'
        self.assertEqual(plan.folder, self.root / 'weights' / repo.split('/')[-1] / 'IQ2_XXS')
        self.assertEqual(plan.model, STANDARD_1214)
        self.assertTrue({a.path for a in plan.files}.isdisjoint(a.path for a in other.files))
        self.assertEqual({a.filename for a in plan.files}, {a.filename for a in other.files})
        for asset in plan.files:
            self.assertEqual(asset.repo, repo)
            self.assertEqual(asset.revision, 'b2a70d8f89091a067b597504f0c937904c83813a')
            self.assertEqual(asset.path, plan.folder.parent / asset.filename)
        self.assertEqual(sum(a.size for a in plan.files), 258470036812)

    def test_1214_aliases_match_the_manifest_even_with_identical_shard_names(self):
        self.config.write_text('models:\n  first: one/IQ2_XXS\n  second: two/IQ2_XXS\n')
        for folder, model, blob in [('one', FLASH_1214, b'one'), ('two', STANDARD_1214, b'two')]:
            parent = self.root / folder
            (parent / 'IQ2_XXS').mkdir(parents=True)
            (parent / 'IQ2_XXS' / f'{PREFIX_1214}-00001-of-00007.gguf').touch()
            (parent / 'SHA256SUMS').write_bytes(blob)
            self.pins['models'][model]['files']['SHA256SUMS'] = pin(blob)
        self.pin_fixture()
        self.assertEqual(inventory(self.config, FLASH_1214).model, 'first')
        self.assertEqual(inventory(self.config, STANDARD_1214).model, 'second')
        (self.root / 'two/SHA256SUMS').unlink()
        self.assertEqual(inventory(self.config, STANDARD_1214).model, STANDARD_1214)

    def test_restore_and_verify(self):
        cfg = load(self.config, ablate=True)
        files = {}
        for model in MODELS:
            for name, info in self.pins['models'][model]['files'].items():
                files[name] = name.encode()
                info.update(pin(files[name]))
        for key, info in self.pins['shared_1017'].items():
            files[info['file']] = b'patch' if key == 'overlay' else key.encode()
            info.update(pin(files[info['file']]))
        self.pin_fixture()

        def fetch(asset, stream, progress):
            stream.write(files[asset.filename])

        with patch.object(hub_download, 'transfer', side_effect=fetch) as run:
            with self.assertRaisesRegex(ValueError, 'regular file'):
                restore(self.config, ablate=True, verify_only=True)
            run.assert_not_called()
            rows = restore(self.config, ablate=True)
            self.assertEqual(len(rows), 8)
            self.assertEqual(Path(cfg['overlay_file']).read_bytes(), b'patch')
            run.reset_mock()
            self.assertEqual(restore(self.config, ablate=True, verify_only=True), rows)
            self.assertEqual(restore(self.config, ablate=True), rows)
            Path(cfg['overlay_file']).write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                restore(self.config, ablate=True)
            run.assert_not_called()
            restore(self.config, 'coder')
            self.assertEqual(run.call_count, 5)  # shared Engram and DSpark are already verified

    def test_1214_interruption_registration_and_reuse(self):
        self.config.write_text('default_model: small\nmodels:\n  custom: other\n# keep this comment\n')
        before = self.config.read_bytes()
        files = {f'IQ2_XXS/{p.name}': p.read_bytes() for p in
                 fixture.shards(self.root / 'source', 7, present=range(1, 8), prefix=PREFIX_1214)}
        files[DRAFT_1214] = b'draft'
        files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in files.items()).encode()
        self.pins['models'][FLASH_1214]['files'].update({n: pin(b) for n, b in files.items()})
        self.pin_fixture()
        plan = inventory(self.config, FLASH_1214)

        def fetch(asset, stream, progress):
            data = files[asset.filename]
            if asset.filename == DRAFT_1214 and not stream.tell():
                stream.write(data[:2])
                raise KeyboardInterrupt
            stream.write(data[stream.tell():])

        with patch.object(hub_download, 'transfer', side_effect=fetch) as run:
            with self.assertRaises(KeyboardInterrupt):
                restore(self.config, FLASH_1214)
            self.assertEqual(self.config.read_bytes(), before)
            draft = next(a for a in plan.files if a.filename == DRAFT_1214)
            self.assertEqual(draft.remaining(), 3)
            self.assertFalse(draft.path.exists())
            restore(self.config, FLASH_1214)
            self.assertEqual(run.call_count, len(files) + 1)
            self.assertEqual(load(self.config)['model'], 'small')
            self.assertEqual(load(self.config, model=FLASH_1214)['checkpoint'], '1214')
            self.assertIn('# keep this comment', self.config.read_text())
            self.assertIn('custom', load(self.config)['models'])
            self.assertFalse(draft.partial.exists())
            self.assertTrue(all(stamped_hash(a.path) == a.digest for a in plan.files))
            self.config.write_bytes(before)
            run.reset_mock()
            restore(self.config, FLASH_1214, verify_only=True)
            self.assertEqual(self.config.read_bytes(), before)
            self.config.write_text(f'models:\n  alias: {plan.folder}\n')
            restore(self.config, FLASH_1214)
            self.assertEqual(load(self.config)['models'], {'alias': str(plan.folder)})
            run.assert_not_called()

    def test_corrupt_or_linked_files_and_low_space(self):
        asset = inventory(self.config, FLASH_1214).files[0]
        asset.path.parent.mkdir(parents=True)
        before = self.config.read_bytes()
        with patch.object(hub_download, 'transfer') as run, \
                patch.object(hub_download.shutil, 'disk_usage') as usage:
            usage.return_value.free = 1
            with self.assertRaisesRegex(ValueError, 'Insufficient space'):
                restore(self.config, FLASH_1214)
            # Exercise corruption checks even on hosts without room for a second model.
            usage.return_value.free = 1 << 40
            asset.path.symlink_to(self.root / 'gone')
            with self.assertRaisesRegex(ValueError, 'regular file'):
                restore(self.config, FLASH_1214)
            asset.path.unlink()
            bad = bytes(asset.size)
            asset.path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, 'content changed'):
                restore(self.config, FLASH_1214)
            self.assertEqual(asset.path.read_bytes(), bad)
            asset.path.rename(asset.partial)
            with self.assertRaisesRegex(ValueError, 'content changed'):
                restore(self.config, FLASH_1214)
            self.assertFalse(asset.path.exists())
            self.assertEqual(self.config.read_bytes(), before)
            run.assert_not_called()

    def test_resume_requests_the_correct_range_and_rejects_a_full_response(self):
        from huggingface_hub.utils import httpx

        data = b'123456'
        asset = hub_download.Asset('owner/test', 'a' * 40, 'name', self.root / 'name', 6,
                                   hashlib.sha256(data).hexdigest())
        asset.partial.write_bytes(b'12')
        self.assertEqual(hub_download.disk_space([asset])[0][1], 4)
        request = httpx.Request('GET', 'https://example.com')
        with patch('huggingface_hub.utils.http_stream_backoff') as get:
            get.return_value.__enter__.return_value = httpx.Response(403, request=request)
            with self.assertRaisesRegex(OSError, 'HTTP 403'):
                hub_download.restore_file(asset, '1/1', False)
            self.assertFalse(asset.path.exists())
            get.return_value.__enter__.return_value = httpx.Response(200, content=data, request=request)
            with self.assertRaisesRegex(ValueError, 'Unexpected byte range'):
                hub_download.restore_file(asset, '1/1', False)
            self.assertEqual(asset.partial.read_bytes(), b'12')
            get.return_value.__enter__.return_value = httpx.Response(
                206, content=data[2:], headers={'Content-Range': 'bytes 2-5/6'}, request=request)
            hub_download.restore_file(asset, '1/1', False)
            self.assertEqual(get.call_args.kwargs['headers']['Range'], 'bytes=2-5')
            self.assertIn(asset.revision, get.call_args.args[1])
            self.assertEqual(asset.path.read_bytes(), data)
            self.assertEqual(stamped_hash(asset.path), asset.digest)
