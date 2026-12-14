"""Fresh checkout defaults and per-checkpoint restoration without model downloads."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mantic_config import DRAFT, ENGRAM, MODELS, ROOT, load
from tools import restore_assets


class ReleaseSetup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='mantic setup ')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / 'mantic.yaml'
        self.config.write_bytes((ROOT / 'mantic.example.yaml').read_bytes())
        self.pins = json.loads((ROOT / 'config/models.lock.yaml').read_text())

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
                main, engram, draft = restore_assets.downloads(cfg, self.pins)
                repo = 'coder_repo' if model == 'coder' else 'model_repo'
                rev = 'model_revision' if model == 'base' else model + '_revision'
                self.assertEqual(main[:3], (self.pins[repo], self.pins[rev], Path(cfg['model_dir'])))
                names = [name for name in self.pins['file_sizes'] if name.startswith(MODELS[model]['prefix'] + '-')]
                self.assertEqual(len(names), 5)
                self.assertEqual(main[3], [('IQ2_XXS/' if model == 'coder' else '') + n for n in names])
                self.assertEqual(engram[2:], (self.root / 'models/ds41', [ENGRAM]))
                self.assertEqual(draft[2:], (self.root / 'models/dspark', [DRAFT]))

    def test_restore_and_verify(self):
        cfg = load(self.config, ablate=True)
        pins = self.pins
        files = {name: name.encode() for name in pins['file_sizes']}
        files[pins['overlay_filename']] = b'patch'
        for name in pins['file_sizes']:
            pins['file_sizes'][name] = len(files[name])
            pins['sha256'][name] = hashlib.sha256(files[name]).hexdigest()
        pins.update(overlay_bytes=5, overlay_sha256=hashlib.sha256(b'patch').hexdigest())
        (self.root / 'config').mkdir()
        (self.root / 'config/models.lock.yaml').write_text(json.dumps(pins))

        def fetch(cmd, check):
            self.assertTrue(check)
            self.assertEqual(cmd[:2], ['hf', 'download'])
            folder = Path(cmd[cmd.index('--local-dir') + 1])
            for name in cmd[3:cmd.index('--revision')]:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(files[name])

        with patch.object(restore_assets, 'ROOT', self.root), contextlib.redirect_stdout(io.StringIO()), \
             patch.object(restore_assets.subprocess, 'run', side_effect=fetch) as run:
            with self.assertRaisesRegex(ValueError, 'regular file'):
                restore_assets.restore(cfg, verify_only=True)
            run.assert_not_called()
            rows = restore_assets.restore(cfg)
            self.assertEqual(len(rows), 8)
            self.assertEqual(Path(cfg['overlay_file']).read_bytes(), b'patch')
            run.reset_mock()
            self.assertEqual(restore_assets.restore(cfg, verify_only=True), rows)
            self.assertEqual(restore_assets.restore(cfg), rows)
            Path(cfg['overlay_file']).write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                restore_assets.restore(cfg)
            run.assert_not_called()
