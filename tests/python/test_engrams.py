"""The Engram tables a start reads (mantic.yaml `engrams:` and `engram:`, --engram): how one is found, what it is
called, the pack and calibration it has with each model, and what the screen asks."""
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

import model_fixture as fixture
from mantic_config import ENGRAM, OWN_ENGRAM, StalePack, load, model_files, pack_dir, pinned_pack, validate_assets
from tools import setup_model as S
from tools.source_integrity import file_hash
from tools.synth_gguf import write_gguf
import cli.tui as T
from test_tui import DEFAULT, ScriptedUI, calibrated, stopped_here


@contextmanager
def checkout(layout='split', default=None, **kwargs):
    """A checkout with the model `ud` and the Engram `q6` (a folder beside the models)."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        config, folder = fixture.checkout(root, **kwargs)
        tables = fixture.engram(root / 'tables', layout)
        settings = dict(json.loads(config.read_text()), engrams={'q6': 'tables'})
        if default:
            settings['engram'] = default
        config.write_text(json.dumps(settings))
        with patch('mantic_config.ROOT', root):
            yield root, config, folder, tables


def shards_of(folder):
    return sorted(p for p in folder.glob('*.gguf'))


class Config(unittest.TestCase):
    def test_the_checkpoints_own_table_unless_another_is_named(self):
        with checkout() as (root, config, folder, tables):
            own = load(config, model='ud')
            self.assertEqual((own['engram'], own['setup'], own['variant']), (OWN_ENGRAM, 'ud', 'ud'))
            self.assertEqual(own['args'][1], str(folder / 'pack'))
            self.assertEqual(model_files(own)[1], [root / 'models/base' / ENGRAM])
            self.assertTrue(pinned_pack(load(config)))
            other = load(config, model='ud', engram='q6')
            self.assertEqual((other['engram'], other['setup'], other['variant']), ('q6', 'ud+q6', 'ud'))
            self.assertEqual(other['args'][1], str(folder / 'pack-engram-q6'))   # a pack of its own beside the other
            self.assertEqual(other['tokenizer'], str(folder / 'pack-engram-q6/tokenizer'))
            self.assertEqual(model_files(other), (shards_of(folder), tables))
            self.assertEqual(other['engrams'], {'q6': str(root / 'tables')})
            self.assertFalse(pinned_pack(load(config, engram='q6')))     # a built-in model too: held to its own record
            # --ablate has its pack per Engram as well, built over that Engram's base pack
            ablated = load(config, ablate=True, engram='q6')
            self.assertEqual((ablated['variant'], ablated['setup']), ('ablate', 'ablate+q6'))
            self.assertEqual(ablated['args'][1], str(root / 'models/base/ablate-engram-q6/pack'))
            self.assertEqual(pack_dir(ablated, ablate=False), root / 'models/base/pack-engram-q6')
            self.assertEqual(load(config, ablate=True)['args'][1], str(root / 'models/base/ablate/pack'))

    def test_the_files_engram_is_the_default_and_the_flag_wins(self):
        with checkout(default='q6') as (root, config, folder, tables):
            self.assertEqual(load(config, model='ud')['setup'], 'ud+q6')
            self.assertEqual(load(config)['args'][1], str(root / 'models/base/pack-engram-q6'))
            self.assertEqual(load(config, model='ud', engram=OWN_ENGRAM)['setup'], 'ud')
            # each has a calibration of its own: the one of the tables that are read
            (root / 'runtime/calibration/ud+q6.json').write_text('{}')
            self.assertEqual(load(config, model='ud')['env']['MANTIC_PREFILL_EXECUTOR_CALIBRATION'],
                             str(root / 'runtime/calibration/ud+q6.json'))
            self.assertNotIn('MANTIC_PREFILL_EXECUTOR_CALIBRATION', load(config, model='ud', engram=OWN_ENGRAM)['env'])

    def test_cli_passes_the_engram_to_the_loader(self):
        from cli.main import main
        for argv, expected in ((['mantic', 'serve', '--engram', 'q6', '--dry-run'], 'q6'),
                               (['mantic', 'check', '--model', 'ud', '--engram', 'iq4_nl'], 'iq4_nl'),
                               (['mantic', 'serve', '--dry-run'], None)):
            with self.subTest(argv=argv), patch('sys.argv', argv), \
                 patch('cli.main.load', side_effect=ValueError('stop here')) as loader, patch('sys.stderr', io.StringIO()):
                self.assertEqual(main(), 1)
                self.assertEqual(loader.call_args.kwargs['engram'], expected)

    def test_engrams_that_are_not_one(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mantic.yaml'
            for engrams in ({'iq4_nl': 'x'}, {'Bad Name': 'x'}, {'a' * 41: 'x'}):
                path.write_text(json.dumps({'model_dir': 'weights', 'engrams': engrams}))
                with self.subTest(engrams=engrams), self.assertRaisesRegex(ValueError, 'not a usable name'):
                    load(path)
            path.write_text(json.dumps({'model_dir': 'weights', 'engrams': ['a folder']}))
            with self.assertRaisesRegex(ValueError, 'must be a mapping'):
                load(path)
            path.write_text(json.dumps({'model_dir': 'weights', 'engram': 'q6'}))
            with self.assertRaisesRegex(ValueError, "unknown Engram 'q6'.*names none"):
                load(path)
            path.write_text(json.dumps({'model_dir': 'weights', 'engrams': {'q6': 'absent'}}))
            with self.assertRaisesRegex(ValueError, "unknown Engram 'q8'.*names q6"):
                load(path, engram='q8')
            cfg = load(path, engram='q6')                               # a folder that is not there: said by the files
            with self.assertRaisesRegex(ValueError, 'the Engram q6 has no GGUF file'):
                model_files(cfg)
            self.assertEqual(load(path)['engram'], OWN_ENGRAM)          # (a file without `engram:`)

    def test_the_prompt_path_has_no_switches_and_its_allowance_a_floor(self):
        from mantic_config import ENGINE_ENV, SIZING_ENV
        # one path for a prompt's Engram rows: nothing chooses it any more
        for name in ('MANTIC_DS41_ENGRAM_RAW', 'MANTIC_DS41_ENGRAM_IO', 'MANTIC_DS41_ENGRAM_PREFETCH', 'MANTIC_V41_ENG_GEMM'):
            self.assertNotIn(name, ENGINE_ENV)
            self.assertNotIn(name, SIZING_ENV)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mantic.yaml'
            path.write_text(json.dumps({'model_dir': 'weights', 'env': {'MANTIC_DS41_ENGRAM_IO': 'legacy'}}))
            with self.assertRaisesRegex(ValueError, 'MANTIC_DS41_ENGRAM_IO: env holds only this machine.s sizing'):
                load(path)
            # the rows are staged on the GPU inside MANTIC_DS41_ENGRAM_GPU_MB: 20 MiB of it at least
            for value, ok in (('320', True), ('20', True), ('19', False), ('321', False)):
                path.write_text(json.dumps({'model_dir': 'weights', 'env': {'MANTIC_DS41_ENGRAM_GPU_MB': value}}))
                with self.subTest(value=value):
                    if ok:
                        self.assertEqual(load(path)['env']['MANTIC_DS41_ENGRAM_GPU_MB'], value)
                    else:
                        with self.assertRaisesRegex(ValueError, 'must be between 20 and 320'):
                            load(path)

    def test_the_pack_builder_writes_only_the_rows_the_engine_reads(self):
        import contextlib
        import io
        from types import SimpleNamespace
        from tools import iq_pack
        primes = [1000 + i for i in range(48)]
        offsets = [sum(primes[:i]) for i in range(48)]                  # (one tensor: the offsets run on across both)
        meta = {'deepseek41.block_count': 40, 'deepseek41.ple.layers': [1, 14],
                'deepseek41.ple.head_vocab_sizes': primes, 'deepseek41.ple.layer_multipliers': list(range(1, 9)),
                'deepseek41.ple.head_offsets': offsets, 'deepseek41.ple.heads_per_ngram': 8,
                'deepseek41.ple.ngram_size': 4, 'deepseek41.embedding_length_per_layer_input': 256,
                'deepseek41.engram.token_map': [0, 1, 2], 'deepseek41.engram.pad_token_id': 1}
        rows = sum(primes)
        with tempfile.TemporaryDirectory() as d:
            for kind, (type_id, row_bytes) in fixture.ROWS.items():
                table = SimpleNamespace(type_name=kind, type_id=type_id, shape=[256, rows], offset=64,
                                        expected_bytes=lambda row_bytes=row_bytes: rows * row_bytes)
                model = SimpleNamespace(where={'per_layer_token_embd.weight': (SimpleNamespace(data_start=4096), table,
                                                                               None, Path(d) / 'tables.gguf')})
                out = Path(d) / kind
                out.mkdir()
                said = io.StringIO()
                with self.subTest(kind=kind), contextlib.redirect_stdout(said):
                    code = iq_pack.write_engram(out, SimpleNamespace(metadata=meta), model)
                    if kind in S.ENGRAM_ROWS:
                        self.assertEqual(code, 0, said.getvalue())
                        text = (out / 'engram.txt').read_text().splitlines()
                        self.assertEqual(text[1], f'format ggml {type_id} {row_bytes}')
                        self.assertEqual(text[2].split()[:5], ['table', '0', '1', str(4096 + 64), str(sum(primes[:24]))])
                        self.assertEqual(text[3].split()[:5], ['table', '1', '14', str(4096 + 64 + sum(primes[:24]) *
                                                                                      row_bytes), str(sum(primes[24:]))])
                    else:                                               # no decoder for it: nothing is written
                        self.assertEqual(code, 1)
                        self.assertFalse((out / 'engram.txt').exists())
                        if kind == 'Q8_0':                              # (a quantized row; F32's is no row format at all)
                            self.assertIn('rows are Q8_0 (ggml 8 272): this engine reads IQ4_NL, Q5_K and Q6_K tables',
                                          said.getvalue())
        self.assertEqual({f'ggml {t} {b}' for k, (t, b) in fixture.ROWS.items() if k in S.ENGRAM_ROWS},
                         set(iq_pack.ENGRAM_FORMATS))

    def test_a_models_own_table_in_another_format_is_refused_when_it_is_added(self):
        with checkout(with_pack=False) as (root, config, folder, tables):
            last = folder / (fixture.PREFIX + '-00005-of-00005.gguf')
            fixture.write_table(last, 'per_layer_token_embd.weight', 'Q8_0')
            with self.assertRaisesRegex(ValueError, '00005-of-00005.gguf holds the Engram table as Q8_0 rows: the engine '
                                                    'reads IQ4_NL, Q5_K and Q6_K tables .without that shard'):
                S.inspect_folder(folder, root / 'models/base')
            last.unlink()                                               # without it: the installed IQ4_NL table
            self.assertEqual(S.inspect_folder(folder, root / 'models/base')['engram'], root / 'models/base' / ENGRAM)
            fixture.write_table(last, 'per_layer_token_embd.weight', 'Q6_K')
            self.assertTrue(S.inspect_folder(folder, root / 'models/base')['own_engram'])

    def test_one_file_holds_both_tables_or_a_folder_a_file_each(self):
        with checkout('whole') as (root, config, folder, tables):
            self.assertEqual(len(tables), 1)
            self.assertEqual(model_files(load(config, model='ud', engram='q6'))[1], tables)
            settings = dict(json.loads(config.read_text()), engrams={'q6': str(tables[0])})   # the file itself
            config.write_text(json.dumps(settings))
            self.assertEqual(model_files(load(config, model='ud', engram='q6'))[1], tables)

    def test_a_pack_with_another_engram_is_held_to_its_own_record(self):
        with checkout() as (root, config, folder, tables):
            cfg = load(config, model='ud', engram='q6')
            fixture.pack(folder, [*shards_of(folder), *tables], 'pack-engram-q6')
            files = validate_assets(cfg, binary=False)
            self.assertEqual(files[:6], [*shards_of(folder), *tables])
            os.utime(tables[1], ns=(3, 3))                              # a table that is not the file that was hashed
            with self.assertRaisesRegex(StalePack, 'Tables-Q6_K-00002-of-00002.gguf is not the file'):
                validate_assets(cfg, binary=False)
            file_hash(tables[1])
            validate_assets(cfg, binary=False)
            # the pack with the checkpoint's own table knows nothing of these files, and the other way round
            validate_assets(load(config, model='ud'), binary=False)
            (folder / 'pack-engram-q6/shards.txt').write_text((folder / 'pack/shards.txt').read_text())
            with self.assertRaisesRegex(StalePack, 'Shard manifest does not match'):
                validate_assets(cfg, binary=False)

    def test_a_built_in_models_shards_stay_pinned_under_another_engram(self):
        with checkout() as (root, config, folder, tables):
            base = root / 'models/base'
            shards = fixture.shards(base, 6, prefix='DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS')
            fixture.pack(base, [*shards, *tables], 'pack-engram-q6')
            cfg = load(config, engram='q6')
            catalog = root / 'config/downloads.yaml'
            pins = json.loads(catalog.read_text())
            files = pins['models']['base']['files']
            for shard in shards:
                files[shard.name].update(bytes=shard.stat().st_size, sha256=file_hash(shard))
            files[shards[2].name]['sha256'] = 'f' * 64
            catalog.write_text(json.dumps(pins))
            with self.assertRaisesRegex(ValueError, 'Source differs from the pinned checkpoint.*00003-of-00006'):
                validate_assets(cfg, binary=False)
            files[shards[2].name]['sha256'] = file_hash(shards[2])
            catalog.write_text(json.dumps(pins))
            validate_assets(cfg, binary=False)


class Setup(unittest.TestCase):
    def test_a_model_needs_a_pack_and_a_calibration_for_each_engram(self):
        with checkout() as (root, config, folder, tables):
            own, other = load(config, model='ud'), load(config, model='ud', engram='q6')
            calibrated(root, own)
            self.assertEqual(S.pending(own), ([], None))
            self.assertEqual(S.pending(other), (['pack', 'calibration'], None))
            command = S.pack_command(other, config)
            self.assertEqual(command[1:], ['-m', 'tools.prepare_assets', '--config', str(config), '--model', 'ud',
                                           '--engram', 'q6'])
            # (the checkpoint's own table needs no flag: the command it always was)
            self.assertNotIn('--engram', S.pack_command(dict(own, args=['--glm-pack', str(folder / 'none')]), config))
            fixture.pack(folder, [*shards_of(folder), *tables], 'pack-engram-q6')
            self.assertEqual(S.pending(other), (['calibration'], None))
            self.assertEqual(S.calibration_file(other), root / 'runtime/calibration/ud+q6.json')
            self.assertEqual(S.unmeasurable_file(other), root / 'runtime/calibration/none/ud+q6.json')
            calibrated(root, other)
            self.assertEqual(S.pending(other), ([], None))
            self.assertEqual(S.pending(own), ([], None))                # the other one's files are untouched
            # a table that changed: that pack is built again (kept beside it), the model's own pack is not
            os.utime(tables[0], ns=(9, 9))
            self.assertEqual(S.pending(other), (['pack', 'calibration'], None))
            self.assertEqual(S.pending(own), ([], None))
            S.pack_command(other, config)
            self.assertEqual(len(list(folder.glob('pack-engram-q6.stale-*'))), 1)
            self.assertTrue((folder / 'pack').is_dir())

    def test_an_engram_that_is_gone_says_so(self):
        with checkout() as (root, config, folder, tables):
            for table in tables:
                table.unlink()
            steps, why = S.pending(load(config, model='ud', engram='q6'))
            self.assertEqual(steps, [])
            self.assertIn('the Engram q6 has no GGUF file', why)

    def test_a_folder_of_tables_is_described(self):
        with checkout() as (root, config, folder, tables):
            found = S.inspect_engram(root / 'tables')
            self.assertEqual((found['path'], found['files'], found['quant']), (root / 'tables', tables, 'Q6_K'))
            self.assertEqual(found['bytes'], sum(p.stat().st_size for p in tables))
            self.assertEqual(S.engram_label(tables), 'Q6_K')
            self.assertEqual(S.inspect_engram(root / 'models/base' / ENGRAM)['quant'], 'IQ4_NL')   # the pinned file
            self.assertEqual(S.engram_label([root / 'absent.gguf']), '')
        with checkout('whole') as (root, config, folder, tables):
            self.assertEqual(S.inspect_engram(tables[0])['files'], tables)   # the one file, named itself

    def test_what_is_not_the_two_tables_says_why(self):
        with checkout() as (root, config, folder, tables):
            where = root / 'tables'
            with self.assertRaisesRegex(ValueError, 'not Engram tables only .DeepSeek'):
                S.inspect_engram(folder)                                # a model's shards
            with self.assertRaisesRegex(ValueError, 'is not a folder or a GGUF file'):
                S.inspect_engram(root / 'absent')
            (root / 'empty').mkdir()
            with self.assertRaisesRegex(ValueError, 'holds no GGUF file'):
                S.inspect_engram(root / 'empty')
            tables[1].rename(root / 'away.gguf')
            with self.assertRaisesRegex(ValueError, 'does not hold the two Engram tables.*found blk.1.engram_embd'):
                S.inspect_engram(where)
            tables[1].symlink_to(root / 'away.gguf')
            with self.assertRaisesRegex(ValueError, 'these are links'):
                S.inspect_engram(where)
            tables[1].unlink()
            write_gguf(tables[1], [], [('blk.14.engram_embd.weight', np.zeros((2, 128), np.float32))])
            with self.assertRaisesRegex(ValueError, 'rows of 256 values in one format'):
                S.inspect_engram(where)
            write_gguf(tables[1], [], [('blk.1.engram_embd.weight', np.zeros((2, 256), np.float32))])
            with self.assertRaisesRegex(ValueError, 'is in two files'):
                S.inspect_engram(where)
            tables[1].write_text('not a gguf')
            with self.assertRaisesRegex(ValueError, 'not a readable GGUF'):
                S.inspect_engram(where)
            # the two tables, well formed, in a row format the engine has no decoder for
            for kind in ('Q8_0', 'F32'):
                other = fixture.engram(root / kind, kind=kind)
                with self.subTest(kind=kind), self.assertRaisesRegex(
                        ValueError, f'holds the Engram tables as {kind} rows: the engine reads IQ4_NL, Q5_K and Q6_K'):
                    S.inspect_engram(other[0].parent)

    def test_an_engram_and_the_default_are_written_into_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mantic.yaml'
            text = '# mine\nmodel_dir: /models/base\nmodels:\n  ud: /models/ud\n\nport: 18030   # the port\n'
            path.write_text(text)
            self.assertEqual(S.register_engram(path, 'q6_k', '/maya/Engram-Q6_K'), {'q6_k': '/maya/Engram-Q6_K'})
            self.assertEqual(path.read_text(), text + '\nengrams:\n  q6_k: /maya/Engram-Q6_K\n')
            S.set_default_engram(path, 'q6_k')
            self.assertEqual(path.read_text(), text + '\nengrams:\n  q6_k: /maya/Engram-Q6_K\n\nengram: q6_k\n')
            self.assertEqual(load(path, model='ud')['setup'], 'ud+q6_k')
            S.set_default_engram(path, OWN_ENGRAM)                      # back: only that line changes
            self.assertEqual(path.read_text(), text + '\nengrams:\n  q6_k: /maya/Engram-Q6_K\n\nengram: iq4_nl\n')
            self.assertEqual(yaml.safe_load(path.read_text())['models'], {'ud': '/models/ud'})
            with self.assertRaisesRegex(ValueError, 'q8 is not an Engram'):
                S.set_default_engram(path, 'q8')
            with self.assertRaisesRegex(ValueError, 'already an Engram'):
                S.register_engram(path, 'q6_k', '/elsewhere')
            for name in (OWN_ENGRAM, 'Not A Name', ''):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'not a usable name'):
                    S.register_engram(path, name, '/elsewhere')
            # (a key that is a line is not mistaken for a longer one that begins like it: engram / engrams)
            path.write_text('engrams:\n  a: /a\nengram: a\nport: 1\n')
            S.register_engram(path, 'b', '/b')
            self.assertEqual(path.read_text(), 'engrams:\n  a: /a\n  b: /b\nengram: a\nport: 1\n')
            S.set_default_engram(path, 'b')
            self.assertEqual(path.read_text(), 'engrams:\n  a: /a\n  b: /b\nengram: b\nport: 1\n')


class Screen(unittest.TestCase):
    def setUp(self):
        gone = patch.object(T, 'service_gone', return_value=True)
        gone.start()
        self.addCleanup(gone.stop)

    def test_the_engram_is_asked_for_when_there_is_a_choice(self):
        with checkout(default='q6') as (root, config, folder, tables):
            calibrated(root, load(config, model='ud', engram=OWN_ENGRAM))
            rows = T.engram_rows(config, 'ud')
            self.assertEqual([(r['name'], r['quant'], r['default'], T.state_text(r)) for r in rows],
                             [('iq4_nl', 'IQ4_NL', False, 'ready'), ('q6', 'Q6_K', True, 'first run: pack and calibration')])
            self.assertEqual(rows[1]['where'], str(root / 'tables'))
            self.assertEqual(rows[0]['where'], str(root / 'models/base' / ENGRAM))
            label, state, about = T.engram_option(rows[1])
            self.assertEqual(label.split(), ['q6', 'Q6_K', '0', 'GB', 'default'])
            self.assertEqual(about, str(root / 'tables'))               # where the tables are, nothing to warn of
            # the model's own row tells of the default Engram
            self.assertEqual(T.state_text(next(row for row in T.model_rows(config) if row['name'] == 'ud')), 'first run: pack and calibration')

            def build(cmd):
                if 'tools.prepare_assets' in cmd:
                    fixture.pack(folder, [*shards_of(folder), *tables], 'pack-engram-q6')

            def measure(cfg, run, note):
                self.assertEqual(cfg['setup'], 'ud+q6')
                calibrated(root, cfg)
                note('calibration: 2 expert type pairs measured')
                return S.calibration_file(cfg)
            ui = ScriptedUI(['ud', DEFAULT, 'Quit'], on_serve=stopped_here, on_run=build)
            with patch.object(T, 'running_service', return_value=None), patch.object(S, 'calibrate', measure), \
                 patch('cli.tui.time.sleep'):
                self.assertEqual(T.flow(ui, config), 0)
            asked = ui.did('choose')
            self.assertEqual(asked[1][0], ['iq4_nl', 'q6', 'Back'])
            self.assertEqual(asked[1][2:], (1, {'b': 2}))               # the default under the cursor
            ran = [cmd for cmd, in ui.did('run')]
            self.assertEqual(ran[0][-4:], ['--model', 'ud', '--engram', 'q6'])
            self.assertEqual(ran[1][5:], ['serve', '--model', 'ud', '--engram', 'q6', '--detach', '--no-wait'])
            self.assertEqual(ui.did('model')[0], ('ud (UD-IQ1_M) · Engram Q6_K',))
            info = ui.did('serve')[0][1]
            self.assertEqual((info['model'], info['engram']), ('ud', 'Q6_K'))
            self.assertTrue((root / 'runtime/calibration/ud+q6.json').is_file())
            self.assertEqual(asked[2][1][asked[2][0].index('ud')], 'ready')                   # the next time: nothing to set up

    def test_the_other_engram_is_picked_and_back_goes_back(self):
        with checkout(default='q6') as (root, config, folder, tables):
            calibrated(root, load(config, model='ud', engram=OWN_ENGRAM))
            ui = ScriptedUI(['ud', 'Back', 'ud', 'iq4_nl', 'Quit'], on_serve=stopped_here)
            with patch.object(T, 'running_service', return_value=None):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertEqual(ui.did('step'), [(1, 'Model'), (4, 'Start'), (1, 'Model')])   # ready with its own table
            self.assertEqual(ui.did('run')[0][0][5:], ['serve', '--model', 'ud', '--engram', 'iq4_nl', '--detach',
                                                       '--no-wait'])
            self.assertEqual(ui.did('model')[0], ('ud (UD-IQ1_M) · Engram IQ4_NL',))

    def test_an_engram_folder_is_added_from_the_picker_and_made_the_default(self):
        with checkout() as (root, config, folder, tables):
            other = fixture.engram(root / 'more', 'whole', prefix='Tables-Whole')
            config.write_text(yaml.safe_dump(json.loads(config.read_text())))   # (a file as a person keeps it)
            ui = ScriptedUI(['Add an Engram', '', str(folder), str(root / 'tables'), str(root / 'more'),
                             'iq4_nl', 'q6', DEFAULT, 'y', 'Quit'])
            with patch.object(T, 'running_service', return_value=None):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertIn('type the folder', ui.checked[0])
            self.assertIn('not Engram tables only', ui.checked[1])
            self.assertEqual(ui.checked[2], 'that is the Engram q6 already')
            self.assertIsNone(ui.checked[3])
            self.assertIn('and not iq4_nl', ui.checked[4])
            self.assertEqual(ui.checked[5], 'q6 is an Engram already')
            self.assertIsNone(ui.checked[6])
            self.assertEqual(ui.did('text')[-1][1:], ('q6_k', 'q6_k'))  # the name it proposed: the rows' format
            saved = yaml.safe_load(config.read_text())
            self.assertEqual(saved['engrams'], {'q6': 'tables', 'q6_k': str(root / 'more')})
            self.assertEqual(saved['engram'], 'q6_k')
            self.assertEqual(saved['models'], {'ud': 'models/ud'})
            self.assertIn('q6_k is the default Engram now', ui.did('ok')[1][0])
            self.assertEqual(model_files(load(config, model='ud'))[1], other)
            # asked and answered no: added, the default stays
            ui = ScriptedUI(['Add an Engram', str(fixture.engram(root / 'third', prefix='Tables-Q5')[0].parent),
                             'q5', 'n', 'Quit'])
            with patch.object(T, 'running_service', return_value=None):
                T.flow(ui, config)
            saved = yaml.safe_load(config.read_text())
            self.assertEqual((list(saved['engrams']), saved['engram']), (['q6', 'q6_k', 'q5'], 'q6_k'))

    def test_a_model_without_its_folder_is_not_asked_for_an_engram(self):
        with checkout() as (root, config, folder, tables):
            folder.rename(root / 'moved')
            ui = ScriptedUI(['Quit'])
            with patch.object(T, 'running_service', return_value=None):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertEqual(len(ui.did('choose')), 1)
            self.assertNotIn('ud', ui.did('choose')[0][0])
            self.assertEqual(ui.did('ask'), [])
            self.assertIn('q6', yaml.safe_load(config.read_text())['engrams'])

    def test_the_card_names_the_engram(self):
        from cli.tui_look import serving_card
        import time
        card = serving_card({'model': 'base', 'quant': 'GSQ-RCO-IQ2_XXS', 'engram': 'Q6_K', 'context': 524288,
                             'api': 'http://127.0.0.1:18030/v1', 'state': 'ready', 'since': time.monotonic(),
                             'speed': None}, '-')
        self.assertIn('Model: base · GSQ-RCO-IQ2_XXS · Engram Q6_K · 512K context', card.plain)


if __name__ == '__main__':
    unittest.main()
