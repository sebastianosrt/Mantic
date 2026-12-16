"""The first-run setup of a model (tools/setup_model.py): what it still needs, the calibration run, adding a folder."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

import model_fixture as fixture
from mantic_config import ENGRAM, load
from tools import setup_model as S


@contextmanager
def checkout(**kwargs):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        config, folder = fixture.checkout(root, **kwargs)
        with patch('mantic_config.ROOT', root):
            yield root, config, folder


def calibration(root, cfg, name='ud.json', **changes):
    path = root / 'runtime/calibration' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'identity': dict(S.host_identity(cfg), cuda_driver='595', **changes), 'pairs': []}))
    return path


class Pending(unittest.TestCase):
    def test_a_new_folder_needs_its_pack_then_its_calibration(self):
        with checkout(with_pack=False) as (root, config, folder):
            self.assertEqual(S.pending(load(config, model='ud')), (['pack', 'calibration'], None))

    def test_a_model_with_its_pack_needs_a_calibration_that_fits(self):
        with checkout() as (root, config, folder):
            cfg = load(config, model='ud')
            self.assertEqual(S.calibration_state(cfg), 'missing')
            self.assertEqual(S.pending(cfg), (['calibration'], None))
            path = calibration(root, cfg)
            self.assertEqual(S.calibration_state(cfg), 'current')
            self.assertEqual(S.pending(cfg), ([], None))
            # made for another engine build, another Radeon library, other model files: not the service's any more
            for change in ({'engine_sha256': 'another build'}, {'hip_sha256': 'another library'},
                           {'model_id': 'other files'}):
                with self.subTest(change=change):
                    calibration(root, cfg, **change)
                    self.assertEqual(S.calibration_state(cfg), 'stale')
                    self.assertEqual(S.pending(cfg), (['calibration'], None))
            path.write_text('not json')
            self.assertEqual(S.calibration_state(cfg), 'stale')
            # the pack's files changed (the tokenizer's template, say): the model is another one to the calibration
            calibration(root, cfg)
            (folder / 'pack/index.txt').write_text('another index')
            self.assertEqual(S.calibration_state(cfg), 'stale')

    def test_a_measurement_without_figures_is_not_asked_for_again(self):
        with checkout() as (root, config, folder):
            cfg = load(config, model='ud')
            calibration(root, cfg, 'none/ud.json')
            self.assertEqual(S.calibration_state(cfg), 'none')
            self.assertEqual(S.pending(cfg), ([], None))
            calibration(root, cfg, 'none/ud.json', engine_sha256='another build')   # ... until the build changes
            self.assertEqual(S.pending(cfg), (['calibration'], None))

    def test_what_cannot_be_set_up_is_said(self):
        with checkout() as (root, config, folder):
            cfg = load(config, model='ud')
            shard = S.model_files(cfg)[0][2]
            shard.rename(shard.with_suffix('.away'))
            self.assertEqual(S.pending(cfg), ([], f'missing: {shard}'))
            shard.with_suffix('.away').rename(shard)
            (root / 'build/mantic-engine').unlink()
            self.assertEqual(S.pending(cfg), ([], f"missing: {root / 'build/mantic-engine'}"))
        with checkout() as (root, config, folder):
            for p in folder.glob('*.gguf'):
                p.unlink()
            steps, why = S.pending(load(config, model='ud'))
            self.assertEqual(steps, [])
            self.assertIn('no <name>-00001-of-0000N.gguf shard set', why)
        with checkout(experts=192) as (root, config, folder):
            self.assertEqual(S.pending(load(config, model='ud')),
                             ([], 'GGUF geometry differs from the supported DS4.1 checkpoint'))

    def test_a_pack_of_other_files_is_built_again_and_the_old_one_kept(self):
        with checkout() as (root, config, folder):
            cfg = load(config, model='ud')
            calibration(root, cfg)
            shard = S.model_files(cfg)[0][0]
            os.utime(shard, ns=(7, 7))                                  # not the file that was hashed any more
            self.assertEqual(S.pending(cfg), (['pack', 'calibration'], None))
            command = S.pack_command(cfg, config)
            self.assertEqual(command[1:], ['-m', 'tools.prepare_assets', '--config', str(config), '--model', 'ud'])
            self.assertFalse((folder / 'pack').exists())
            kept = list(folder.glob('pack.stale-*'))
            self.assertEqual(len(kept), 1)
            self.assertTrue((kept[0] / 'shards.txt').is_file())

    def test_a_pinned_model_is_never_repacked_on_its_own(self):
        with checkout() as (root, config, folder):
            base = root / 'models/base'
            prefix = 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS'
            sources = fixture.shards(base, 6, prefix=prefix)
            fixture.pack(base, [*sources[1:], sources[0], base / ENGRAM])   # (a manifest in another order)
            steps, why = S.pending(load(config))
            self.assertEqual((steps, why), ([], 'Shard manifest does not match the configured model'))


class Calibrate(unittest.TestCase):
    def measure(self, root, cfg, built, code=0, identity=True):
        """calibrate() with the container replaced by `run`: -> (its result, the command it ran, what it said)."""
        ran, said = [], []

        def run(cmd):
            ran.append(cmd)
            out = root / 'runtime/calibration/work/ud/run'
            out.mkdir(parents=True)
            if code == 0:
                (out / 'result.json').write_text(json.dumps(
                    {'calibration_identity': {'engine_sha256': 'e'} if identity else None,
                     'calibration': {'reason': 'calibration requires one unambiguous HIP device'}}))
            return code

        @contextmanager
        def free_gpu():
            yield

        def prompts(cfg, out):
            Path(out).write_text('{}')
            return ['agent4096', 'agent32768']
        with patch('tools.launch.ensure_image'), patch('tools.launch.command', return_value=[
                'podman', 'run', '--name', 'mantic', 'image', '-c', 'script', '--', 'python', '-m', 'serve.server']), \
             patch.object(S, 'gpu', free_gpu), patch.object(S, 'calibration_prompts', prompts), \
             patch.object(S, 'build', side_effect=built):
            return S.calibrate(cfg, run=run, note=said.append), ran, said

    def test_the_engine_is_measured_as_the_service_runs_it(self):
        with checkout() as (root, config, folder):
            cfg = load(config, model='ud')
            old = calibration(root, cfg, engine_sha256='another build')
            calibration(root, cfg, 'none/ud.json', engine_sha256='another build')
            work = root / 'runtime/calibration/work/ud'
            (work / 'run').mkdir(parents=True)                           # (the run before: replaced)
            artifact = {'identity': S.host_identity(cfg), 'pairs': [{'gu_type': 16, 'down_type': 17}]}
            path, ran, said = self.measure(root, cfg, [artifact])
            self.assertEqual(ran, [[
                'podman', 'run', '--name', 'mantic-calibrate', 'image', '-c', 'script', '--',
                'python', '-m', 'tools.bench_ds41_prefill', '--config', str(work / 'config.json'),
                '--prompts', str(work / 'prompts.json'), '--out', str(work / 'run'),
                '--cases', 'agent4096', 'agent32768', '--output-tokens', '64', '--warmups', '0',
                '--repetitions', '2', '--idle-timeout', '3600', '--record-calibration-identity']])
            measured = json.loads((work / 'config.json').read_text())
            self.assertEqual(measured['env']['MANTIC_PREFILL_STATS'], str(work / 'profile.jsonl'))
            self.assertNotIn('MANTIC_PREFILL_EXECUTOR_CALIBRATION', measured['env'])   # measured without the old one
            self.assertEqual(measured['args'], cfg['args'])
            self.assertEqual(path, root / 'runtime/calibration/ud.json')
            self.assertEqual(json.loads(path.read_text()), artifact)
            self.assertEqual(S.calibration_state(cfg), 'current')
            self.assertEqual(len(list((root / 'runtime/calibration/old').glob('ud-*.json'))), 1)   # the old one: kept
            self.assertFalse((root / 'runtime/calibration/none/ud.json').exists())
            self.assertIn('1 expert type pairs measured', said[0])
            self.assertIn('MANTIC_PREFILL_EXECUTOR_CALIBRATION', load(config, model='ud')['env'])

    def test_nothing_usable_is_recorded_and_the_model_starts_without(self):
        for built, identity, reason in (([ValueError('calibration must contain one to 64 pairs')], True, 'one to 64 pairs'),
                                        ([AssertionError('not reached')], False, 'one unambiguous HIP device')):
            with self.subTest(reason=reason), checkout() as (root, config, folder):
                cfg = load(config, model='ud')
                path, ran, said = self.measure(root, cfg, built, identity=identity)
                self.assertIsNone(path)
                self.assertIn(reason, said[0])
                self.assertFalse((root / 'runtime/calibration/ud.json').exists())
                self.assertIn(reason, json.loads((root / 'runtime/calibration/none/ud.json').read_text())['reason'])
                self.assertEqual(S.pending(cfg), ([], None))

    def test_a_run_that_did_not_finish_never_keeps_the_model_from_starting(self):
        with checkout() as (root, config, folder):
            cfg = load(config, model='ud')
            path, ran, said = self.measure(root, cfg, [AssertionError('not reached')], code=3)
            self.assertIsNone(path)
            self.assertRegex(said[0], 'no calibration for ud: the measurement did not finish .exit code 3.*engine.log')
            self.assertEqual(S.pending(cfg), ([], None))                # served without one, not measured again ...
            (root / 'runtime/calibration/none/ud.json').unlink()
            self.assertEqual(S.pending(cfg), (['calibration'], None))   # ... until the record is deleted

    def test_a_gpu_in_use_is_an_error_and_nothing_is_recorded(self):
        with checkout() as (root, config, folder):
            cfg = load(config, model='ud')

            @contextmanager
            def busy():
                raise RuntimeError('The GPU is in use by another process: the calibration needs it to itself')
                yield
            with patch('tools.launch.ensure_image'), patch.object(S, 'gpu', busy), \
                 patch.object(S, 'calibration_prompts', return_value=['agent4096']), \
                 self.assertRaisesRegex(RuntimeError, 'in use'):
                S.calibrate(cfg, run=lambda cmd: self.fail('ran with a busy GPU'), note=print)
            self.assertEqual(S.pending(cfg), (['calibration'], None))

    def test_a_busy_gpu_is_refused(self):
        with tempfile.TemporaryDirectory() as d, patch('tools.launch.GPU_LOCK', Path(d) / 'gpu.lock'):
            with patch('tools.launch.capture', return_value='4242\n'), self.assertRaisesRegex(RuntimeError, 'in use'):
                with S.gpu():
                    self.fail('entered with a busy GPU')
            with patch('tools.launch.capture', return_value='\n'), S.gpu():
                with self.assertRaisesRegex(RuntimeError, 'owns the lock'), S.gpu():
                    self.fail('entered a held lock')

    def test_the_tool_container_is_the_services_under_another_name(self):
        from tools.launch import tool_command
        service = ['podman', 'run', '--rm', '--name', 'mantic', '--memory', '119g', 'image', '-c', 'script', '--',
                   'python', '-m', 'serve.server', '--config', '']
        with patch('tools.launch.command', return_value=list(service)) as command:
            cmd = tool_command({'variant': 'ud'}, 'mantic-calibrate', ['python', '-m', 'tool', 7])
        self.assertEqual(cmd, ['podman', 'run', '--rm', '--name', 'mantic-calibrate', '--memory', '119g', 'image',
                               '-c', 'script', '--', 'python', '-m', 'tool', '7'])
        self.assertEqual(command.call_args.args[0], {'variant': 'ud'})


class AddAFolder(unittest.TestCase):
    def test_1214_companions_are_verified_against_the_bundle(self):
        import hashlib
        from mantic_config import DRAFT_1214, StalePack, verify_1214
        with checkout() as (root, config, folder):
            cfg = {'draft_dir': str(root)}
            draft = root / DRAFT_1214
            draft.write_bytes(b'drafter')
            digest = hashlib.sha256(draft.read_bytes()).hexdigest()
            checksums = root / 'SHA256SUMS'
            checksums.write_text(f'{digest}  {draft.name}\n')
            with self.assertRaises(StalePack):
                verify_1214(cfg, [draft])
            verify_1214(cfg, [draft], prepare=True)
            verify_1214(cfg, [draft])
            draft.write_bytes(b'changed')
            with self.assertRaises(StalePack):
                verify_1214(cfg, [draft])
            with self.assertRaisesRegex(ValueError, 'content changed'):
                verify_1214(cfg, [draft], prepare=True)
            checksums.write_text('')
            with self.assertRaisesRegex(ValueError, 'Missing SHA256SUMS entry'):
                verify_1214(cfg, [draft], prepare=True)

    def test_prune_preserves_existing_models_comments_and_settings(self):
        with checkout() as (root, config, folder):
            (root / 'empty').mkdir()
            config.write_text("""# local configuration
models:
  absent: removed
  ud: models/ud  # keep me
  downloading: empty
default_model: ud
port: 8345
""")
            self.assertEqual(S.prune_missing_models(config), ['absent'])
            self.assertIn('ud: models/ud  # keep me', config.read_text())
            self.assertEqual(S.configured(config), dict(default_model='ud', port=8345,
                             models={'ud': 'models/ud', 'downloading': 'empty'}))
            self.assertEqual(load(config)['model'], 'ud')
            self.assertEqual(load(config, model='base')['model'], 'base')
            self.assertEqual(S.prune_missing_models(config), [])
            for models in ['{gone: absent}', '\n  gone: absent']:
                config.write_text(f'models: {models}\ndefault_model: gone\n')
                self.assertEqual(S.prune_missing_models(config), ['gone'])
                self.assertEqual(S.configured(config), dict(default_model='base', models={}))

    def test_prune_ignores_access_errors(self):
        with checkout() as (_, config, folder):
            with patch.object(Path, 'lstat', side_effect=PermissionError):
                self.assertEqual(S.prune_missing_models(config), [])
            self.assertIn('ud', S.configured(config)['models'])

    def test_1214_parent_separate_table_and_companions(self):
        from mantic_config import PREFIX_1214, DRAFT_1214, PROJECTOR_1214, draft_path
        with checkout() as (root, config, folder):
            parent = root / 'new'
            quant = parent / 'IQ2_XXS'
            shards = fixture.shards(quant, 7, present=range(1, 8), prefix=PREFIX_1214)
            last = shards[-1].read_bytes()
            shards[-1].write_bytes(shards[2].read_bytes())
            with self.assertRaisesRegex(ValueError, 'expected one Engram'):
                S.inspect_folder(parent, root / 'models/base')
            shards[2].write_bytes(last)
            found = S.inspect_folder(parent, root / 'models/base')
            self.assertEqual(found['folder'], quant)
            self.assertEqual(found['engram'], shards[2])
            self.assertEqual(found['shards'], shards[:2] + shards[3:])
            self.assertEqual(found['quant'], '1214-IQ2_XXS')
            S.register_model(config, 'new', quant)
            S.write_key(config, 'mmproj_file', 'old.gguf', '')
            cfg = load(config, model='new')
            self.assertEqual(cfg['checkpoint'], '1214')
            self.assertEqual(draft_path(cfg), parent / DRAFT_1214)
            self.assertEqual(cfg['mmproj_file'], str(parent / PROJECTOR_1214))
            shards[-1].unlink()
            with self.assertRaisesRegex(ValueError, 'missing shard'):
                S.inspect_folder(parent, root / 'models/base')
            fixture.shards(parent / 'another')
            with self.assertRaisesRegex(ValueError, 'Choose a quantization'):
                S.inspect_folder(parent, root / 'models/base')

    def test_a_folder_of_shards_is_described(self):
        with checkout(with_pack=False) as (root, config, folder):
            found = S.inspect_folder(folder, root / 'models/base')
            self.assertEqual((found['quant'], len(found['shards']), found['own_engram']), ('UD-IQ1_M', 4, False))
            self.assertEqual(found['engram'], root / 'models/base' / ENGRAM)
            self.assertEqual(found['bytes'], sum(p.stat().st_size for p in found['shards']))
            fixture.shards(folder, 5, present=[5])                      # with its own last shard: that one
            found = S.inspect_folder(folder, root / 'models/base')
            self.assertEqual((found['engram'].name, found['own_engram']), (fixture.PREFIX + '-00005-of-00005.gguf', True))

    def test_folders_that_cannot_be_a_model_say_why(self):
        with checkout(with_pack=False) as (root, config, folder):
            base = root / 'models/base'
            shards = sorted(folder.glob('*.gguf'))
            shards[2].rename(root / 'away.gguf')
            with self.assertRaisesRegex(ValueError, 'shards are missing.*00003-of-00005'):
                S.inspect_folder(folder, base)
            shards[2].symlink_to(root / 'away.gguf')
            with self.assertRaisesRegex(ValueError, 'these are links.*00003-of-00005'):
                S.inspect_folder(folder, base)
            shards[2].unlink()
            (root / 'away.gguf').rename(shards[2])
            (base / ENGRAM).rename(base / 'elsewhere')
            with self.assertRaisesRegex(ValueError, 'no Engram table'):
                S.inspect_folder(folder, base)
            (folder / ENGRAM).write_bytes(shards[1].read_bytes())       # a GGUF, but not the table's
            with self.assertRaisesRegex(ValueError, 'does not hold the Engram table'):
                S.inspect_folder(folder, base)
            shards[0].write_text('not a model')
            with self.assertRaisesRegex(ValueError, 'not a readable GGUF'):
                S.inspect_folder(folder, base)
        with checkout(with_pack=False, experts=192) as (root, config, folder):
            with self.assertRaisesRegex(ValueError, r'384 experts: expert_count 192 \(needs 384\)'):
                S.inspect_folder(folder, root / 'models/base')
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, 'no <name>-00001-of-0000N.gguf shard set'):
                S.inspect_folder(d, d)

    def test_names(self):
        self.assertEqual(S.quant_label('DeepSeek-V4.1-Flash-1017-UD-IQ1_M'), 'UD-IQ1_M')
        self.assertEqual(S.quant_label('Some-Other-Model-Q4'), 'Some-Other-Model-Q4')
        self.assertEqual(S.suggested_name('UD-IQ1_M'), 'ud-iq1_m')
        self.assertEqual(S.suggested_name('UD-IQ1_M', taken=('ud-iq1_m', 'ud-iq1_m-2')), 'ud-iq1_m-3')
        self.assertEqual(S.suggested_name('GSQ RCO (IQ2 XXS)'), 'gsq-rco-iq2-xxs')
        self.assertEqual(S.suggested_name('small'), 'small-2')         # (a built-in model's name)
        self.assertEqual(S.suggested_name('???'), 'model')

    def test_only_the_models_block_of_the_file_is_written(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mantic.yaml'
            text = ('# my settings\nmodel_dir: /models/base   # the served checkpoint\nport: 18030\n'
                    'sampling:\n  temperature: 1.0\n  top_k: 0\n')
            path.write_text(text)
            path.chmod(0o640)
            self.assertEqual(S.register_model(path, 'ud-iq1_m', '/models/UD/UD-IQ1_M'), {'ud-iq1_m': '/models/UD/UD-IQ1_M'})
            self.assertEqual(path.read_text(), text + '\nmodels:\n  ud-iq1_m: /models/UD/UD-IQ1_M\n')
            self.assertEqual(path.stat().st_mode & 0o777, 0o640)
            self.assertEqual(load(path, model='ud-iq1_m')['model_dir'], '/models/UD/UD-IQ1_M')
            # a second one, into a block that has other keys after it
            path.write_text('models:\n  ud-iq1_m: /models/UD/UD-IQ1_M\n\n# the port\nport: 18030\n')
            S.register_model(path, 'ud-iq2_xxs', '/models/UD/UD IQ2: XXS')
            self.assertEqual(path.read_text(), "models:\n  ud-iq1_m: /models/UD/UD-IQ1_M\n"
                                               "  ud-iq2_xxs: '/models/UD/UD IQ2: XXS'\n\n# the port\nport: 18030\n")
            self.assertEqual(yaml.safe_load(path.read_text())['models']['ud-iq2_xxs'], '/models/UD/UD IQ2: XXS')
            with self.assertRaisesRegex(ValueError, 'already a model'):
                S.register_model(path, 'ud-iq1_m', '/elsewhere')
            for name in ('base', 'ablate', 'Not A Name', ''):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'not a usable name'):
                    S.register_model(path, name, '/elsewhere')
            # an empty block, a block written on one line, a file that is JSON
            for text in ('port: 18030\nmodels:\nhost: 127.0.0.1\n', 'port: 18030\nmodels: {}\nhost: 127.0.0.1\n'):
                path.write_text(text)
                S.register_model(path, 'ud', '/models/ud')
                self.assertEqual(path.read_text(), 'port: 18030\nmodels:\n  ud: /models/ud\nhost: 127.0.0.1\n')
            path.write_text(json.dumps({'port': 18030, 'models': {'a': '/a'}}))
            S.register_model(path, 'ud', '/models/ud')
            self.assertEqual(json.loads(path.read_text()), {'port': 18030, 'models': {'a': '/a', 'ud': '/models/ud'}})
            path.write_text('- a list\n')
            with self.assertRaisesRegex(ValueError, 'must be a YAML mapping'):
                S.register_model(path, 'ud', '/models/ud')


if __name__ == '__main__':
    unittest.main()
