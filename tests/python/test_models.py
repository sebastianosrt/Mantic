"""Models a mantic.yaml adds (`models:`): how one is found, loaded and held to the files its pack was built from."""
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import model_fixture as fixture
from mantic_config import ENGRAM, StalePack, added_files, load, model_files, validate_assets
from tools.source_integrity import file_hash, stamped_hash


class AddedModels(unittest.TestCase):
    def test_cli_passes_a_model_name_to_the_loader(self):
        from cli.main import main
        for argv in (['mantic', 'serve', '--model', 'ud-iq1_m', '--dry-run'], ['mantic', 'check', '--model', 'ud-iq1_m']):
            with self.subTest(argv=argv), patch('sys.argv', argv), \
                 patch('cli.main.load', side_effect=ValueError('stop here')) as loader, patch('sys.stderr', io.StringIO()):
                self.assertEqual(main(), 1)
                self.assertEqual(loader.call_args.kwargs['model'], 'ud-iq1_m')
        with patch('sys.argv', ['mantic', 'serve', '--model', 'ud', '--small']), patch('sys.stderr', io.StringIO()), \
             self.assertRaises(SystemExit):
            main()

    def test_an_added_model_serves_its_folder_as_small_does(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config, folder = fixture.checkout(root, with_pack=False)
            (root / 'runtime/usage').mkdir(parents=True)
            (root / 'runtime/usage/prior.txt').write_text('')
            with patch('mantic_config.ROOT', root):
                cfg = load(config, model='ud')
            self.assertEqual(cfg['model'], 'ud')
            self.assertEqual(cfg['model_dir'], str(folder))
            self.assertEqual(cfg['base_model_dir'], str(root / 'models/base'))
            self.assertEqual(cfg['variant'], 'ud')                      # its own calibration and manifest names
            self.assertEqual(cfg['args'][1], str(folder / 'pack'))
            self.assertEqual(cfg['models'], {'ud': str(folder)})
            self.assertIn('MANTIC_PRIOR', cfg['env'])                   # the checkpoint's 384 experts, its numbering
            with self.assertRaisesRegex(ValueError, 'base checkpoint only'):
                load(config, model='ud', ablate=True)
            with self.assertRaisesRegex(ValueError, "unknown model 'other'.*names ud"):
                load(config, model='other')
            # the other models of the same file are what they were
            self.assertEqual(load(config)['model_dir'], str(root / 'models/base'))
            self.assertEqual(load(config, model='small')['variant'], 'small')

    def test_a_file_without_models_loads_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mantic.yaml'
            path.write_text(json.dumps({'model_dir': 'weights'}))
            self.assertNotIn('models', load(path))

    def test_names_that_are_not_a_models(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mantic.yaml'
            for models in ({'base': 'x'}, {'coder': 'x'}, {'ablate': 'x'}, {'Bad Name': 'x'},
                           {'-dash': 'x'}, {'a' * 41: 'x'}):
                with self.subTest(models=models):
                    path.write_text(json.dumps({'model_dir': 'weights', 'models': models}))
                    with self.assertRaisesRegex(ValueError, 'not a usable name'):
                        load(path)
            path.write_text('model_dir: weights\nmodels:\n  7: x\n')     # (YAML reads a number, not a name)
            with self.assertRaisesRegex(ValueError, 'not a usable name'):
                load(path)
            path.write_text(json.dumps({'model_dir': 'weights', 'models': ['a folder']}))
            with self.assertRaisesRegex(ValueError, 'must be a mapping'):
                load(path)
            path.write_text(json.dumps({'model_dir': 'weights', 'models': {'ud': ''}}))
            with self.assertRaisesRegex(ValueError, 'nonempty'):
                load(path)

    def test_the_shards_are_found_in_the_folder(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for total in (5, 6):                                        # unsloth's IQ1_M has 5 shards, its IQ2_XXS 6
                folder = root / f'set{total}'
                paths = fixture.shards(folder, total)
                found, engram = added_files(folder)
                self.assertEqual(found, paths)
                self.assertEqual(len(found), total - 1)
                self.assertIsNone(engram)                               # its last shard was not downloaded
            # ... the base folder's Engram file then, an Engram file of its own first, its own last shard before both
            config, folder = fixture.checkout(root, with_pack=False)
            cfg = load(config, model='ud')
            self.assertEqual(model_files(cfg)[1], [root / 'models/base' / ENGRAM])
            (folder / ENGRAM).write_bytes(b'own')
            self.assertEqual(model_files(cfg)[1], [folder / ENGRAM])
            last = fixture.shards(folder, 5, present=[5])[0]
            shards, engram = model_files(cfg)
            self.assertEqual((len(shards), engram), (4, [last]))
            # a shard that is missing is named by the start, like any missing asset
            shards[2].unlink()
            self.assertEqual(model_files(cfg)[0][2], shards[2])
            with self.assertRaisesRegex(ValueError, 'missing assets:\n' + str(shards[2])):
                validate_assets(cfg, binary=False)

    def test_folders_that_hold_no_single_shard_set(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(ValueError, 'is not a folder'):
                added_files(root / 'absent')
            (root / 'empty').mkdir()
            (root / 'empty/model.gguf').write_text('')
            with self.assertRaisesRegex(ValueError, 'no <name>-00001-of-0000N.gguf shard set'):
                added_files(root / 'empty')
            fixture.shards(root / 'two', 5)
            fixture.shards(root / 'two', 6, prefix='Another-Quant')
            with self.assertRaisesRegex(ValueError, 'more than one shard set'):
                added_files(root / 'two')
            fixture.shards(root / 'one', 1, present=[1])
            with self.assertRaisesRegex(ValueError, 'no shard for the Engram table'):
                added_files(root / 'one')

    def test_an_added_model_is_held_to_the_files_its_pack_was_built_from(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config, folder = fixture.checkout(root)
            with patch('mantic_config.ROOT', root):
                cfg = load(config, model='ud')
                files = validate_assets(cfg, binary=False)
                self.assertEqual(files[:5], [*model_files(cfg)[0], root / 'models/base' / ENGRAM])
                shard = model_files(cfg)[0][1]
                original = shard.read_bytes()
                # another size, then the same size written again: neither is the file that was hashed
                shard.write_bytes(original + b'\0' * 32)
                with self.assertRaisesRegex(StalePack, 'not the file its pack was built from'):
                    validate_assets(cfg, binary=False)
                shard.write_bytes(original)
                os.utime(shard, ns=(1, 1))
                with self.assertRaisesRegex(StalePack, 'not the file its pack was built from'):
                    validate_assets(cfg, binary=False)
                # hashed again and found the same: accepted (what building the pack again does)
                file_hash(shard)
                validate_assets(cfg, binary=False)
                # a pack of other sources
                (folder / 'pack/sources.sha256').write_text('')
                with self.assertRaisesRegex(StalePack, 'Source record'):
                    validate_assets(cfg, binary=False)

    def test_an_added_model_has_the_checkpoints_geometry(self):
        for kwargs in ({'experts': 192}, {'architecture': 'deepseek4'}):
            with self.subTest(kwargs=kwargs), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                config, _ = fixture.checkout(root, **kwargs)
                with patch('mantic_config.ROOT', root):
                    with self.assertRaisesRegex(ValueError, 'GGUF geometry differs'):
                        validate_assets(load(config, model='ud'), binary=False)

    def test_a_hash_stamp_speaks_for_the_file_as_it_is(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'shard.gguf'
            path.write_bytes(b'weights')
            self.assertIsNone(stamped_hash(path))
            digest = file_hash(path)
            self.assertEqual(stamped_hash(path), digest)
            os.utime(path, ns=(5, 5))
            self.assertIsNone(stamped_hash(path))
            self.assertIsNone(stamped_hash(Path(d) / 'absent.gguf'))

    def test_hashing_a_models_files_says_how_far_it_is(self):
        import hashlib
        from tools.prepare_assets import hashing
        with tempfile.TemporaryDirectory() as d:
            first, second, known = (Path(d) / name for name in ('one.gguf', 'two.gguf', 'known.gguf'))
            first.write_bytes(b'a' * 3_000_000)
            second.write_bytes(b'b' * 1_000_000)
            known.write_bytes(b'c' * 500_000)
            file_hash(known)                                            # (stamped already: not read again)
            out = io.StringIO()
            with patch('sys.stdout', out):
                progress = hashing([first, second, known], every=0)
                self.assertEqual(file_hash(first, progress=progress), hashlib.sha256(b'a' * 3_000_000).hexdigest())
                self.assertEqual(file_hash(second, progress=progress), hashlib.sha256(b'b' * 1_000_000).hexdigest())
                file_hash(known, progress=progress)
            lines = out.getvalue().splitlines()
            self.assertEqual(lines[-1], 'hashing the model files: 0.0 of 0.0 GB')
            self.assertEqual(len(lines), 2)                             # a line a chunk read: one a file here
            self.assertEqual(stamped_hash(first), hashlib.sha256(b'a' * 3_000_000).hexdigest())
            self.assertIsNone(hashing([first, second, known]))          # nothing left to read


if __name__ == '__main__':
    unittest.main()
