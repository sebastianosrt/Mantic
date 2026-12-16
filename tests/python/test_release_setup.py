"""Fresh checkout defaults and per-checkpoint restoration without model downloads."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import model_fixture as fixture
from mantic_config import DRAFT, DRAFT_1214, ENGRAM, MODELS, PREFIX_1214, PROJECTOR_1214, ROOT, load
from tools import hub_download, restore_assets
from tools.restore_assets import FLASH_1214, inventory, restore
from tools.source_integrity import stamped_hash


class ReleaseSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='mantic setup ')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / 'mantic.yaml'
        self.config.write_bytes((ROOT / 'mantic.example.yaml').read_bytes())
        self.pins = json.loads((ROOT / 'config/models.lock.yaml').read_text())

        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def pin_fixture(self):
        (self.root / 'config').mkdir()
        (self.root / 'config/models.lock.yaml').write_text(json.dumps(self.pins))
        self.enterContext(patch.object(restore_assets, 'ROOT', self.root))

    def test_example_follows_config_and_loader_defaults(self):
        example = load(self.config)
        self.config.write_text('{}')
        defaults = load(self.config)
        for key in ('model_dir', 'draft_dir', 'overlay_file', 'small_dir', 'coder_dir'):
            self.assertEqual(example[key], defaults[key])
            self.assertTrue(Path(example[key]).is_relative_to(self.root))

    def test_bad_config(self):
        self.config.write_text('port: [')
        with self.assertRaisesRegex(ValueError, 'Invalid YAML'):
            load(self.config)
        self.config.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Missing configuration'):
            load(self.config)

    def test_pinned_downloads(self):
        for model in ('base', 'small', 'coder'):
            with self.subTest(model=model):
                cfg = load(self.config, model=model)
                plan = inventory(self.config, model)
                *main, engram, draft = plan.files
                repo = 'coder_repo' if model == 'coder' else 'model_repo'
                rev = 'model_revision' if model == 'base' else model + '_revision'
                self.assertEqual(plan.folder, Path(cfg['model_dir']))
                names = [name for name in self.pins['file_sizes'] if name.startswith(MODELS[model]['prefix'] + '-')]
                self.assertEqual(len(names), 5)
                self.assertEqual([a.filename for a in main], [('IQ2_XXS/' if model == 'coder' else '') + n for n in names])
                for a in main:
                    self.assertEqual((a.repo, a.revision, a.path),
                                     (self.pins[repo], self.pins[rev], plan.folder / a.filename))
                self.assertEqual(engram.path, self.root / 'models/ds41' / ENGRAM)
                self.assertEqual(draft.path, self.root / 'models/dspark' / DRAFT)
                for a in plan.files:
                    self.assertEqual(a.digest, self.pins['sha256'][a.path.name])
                    self.assertEqual(a.size, self.pins['file_sizes'][a.path.name])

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
            self.assertEqual(projector.filename, self.pins['mmproj_filename'])
            self.assertEqual(projector.path, self.root / 'vision/custom.gguf')

    def test_restore_and_verify(self):
        cfg = load(self.config, ablate=True)
        pins = self.pins
        files = {name: name.encode() for name in pins['file_sizes']}
        files[pins['overlay_filename']] = b'patch'
        for name in pins['file_sizes']:
            pins['file_sizes'][name] = len(files[name])
            pins['sha256'][name] = hashlib.sha256(files[name]).hexdigest()
        pins.update(overlay_bytes=5, overlay_sha256=hashlib.sha256(b'patch').hexdigest())
        self.pin_fixture()

        def fetch(asset, stream, progress):
            stream.write(files[asset.path.name if asset.path.name in files else asset.filename])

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
        self.pins['flash_1214'].update(file_sizes={n: len(b) for n, b in files.items()},
                                      sha256={n: hashlib.sha256(b).hexdigest() for n, b in files.items()})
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
        with patch.object(hub_download, 'transfer') as run:
            with patch.object(hub_download.shutil, 'disk_usage') as usage:
                usage.return_value.free = 1
                with self.assertRaisesRegex(ValueError, 'Insufficient space'):
                    restore(self.config, FLASH_1214)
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
