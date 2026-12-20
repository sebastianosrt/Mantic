import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from mantic_config import load
from tools.launch import launch
from serve.lifecycle import FifoGate


class Config(unittest.TestCase):
    def config(self, root, **changes):
        p = Path(root) / 'mantic.yaml'
        p.write_text(json.dumps(changes))
        return p

    def test_relative_paths_follow_config(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = load(self.config(d, model_dir='weights', draft_dir='draft'))
            self.assertEqual(cfg['model_dir'], str(Path(d) / 'weights'))
            self.assertEqual(cfg['draft_dir'], str(Path(d) / 'draft'))
            self.assertEqual(cfg['model_name'], 'ds41')
            self.assertEqual(cfg['args'][1], str(Path(d) / 'weights/pack'))

    def test_overlay_and_execution_paths_follow_pinned_model_root(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = load(self.config(d, model_dir='weights', env={'MANTIC_EXECUTION_PACK': 'weights/native.mep'}), ablate=True)
            self.assertEqual(cfg['args'][1], str(Path(d)/'weights/ablate/pack'))
            self.assertEqual(cfg['env']['MANTIC_EXECUTION_PACK'], str(Path(d)/'weights/native.mep'))

    def test_the_engine_profile_is_code_not_configuration(self):
        from mantic_config import ENGINE_ENV, SIZING_ENV
        with tempfile.TemporaryDirectory() as d:
            # no env at all: the profile and this hardware's sizing
            env = load(self.config(d))['env']
            for table in (ENGINE_ENV, SIZING_ENV):
                self.assertEqual({k: env[k] for k in table}, table)
            self.assertEqual(env['MANTIC_RAM_GB'], '100')
            self.assertEqual(env['MANTIC_DEFER'], '0')
            self.assertEqual(env['MANTIC_MV_SPLIT'], '0')
            self.assertEqual(env['MANTIC_PROMOTE'], '0')
            self.assertEqual(env['MANTIC_DS41_WIN_ROUTE_XQ'], '1')
            # a file cannot set, change or switch off a profile name - not even to the value it already has
            for name, value in (('MANTIC_DS41_DECODE_INDEX', '0'), ('MANTIC_HC3_V41', '1'), ('MANTIC_MV_SPLIT', '4'), ('MANTIC_IGPU', 0),
                                ('MANTIC_DS41_SPEC_COST', '1'), ('MANTIC_PRIOR', '/tmp/p'),
                                ('CUDA_VISIBLE_DEVICES', '1'), ('MANTIC_PREFILL_EXECUTOR_CALIBRATION', '/old/calibration')):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'fixed by the engine profile'):
                    load(self.config(d, env={name: value}))
            # ... nor add any other engine switch
            for name in ('MANTIC_PROF', 'MANTIC_DS4_SPEC', 'MANTIC_MV_Q6K_SPLIT', 'PATH'):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'holds only this machine'):
                    load(self.config(d, env={name: '0'}))
            # sizing is the file's to set, as positive whole numbers that fit the container
            sized = load(self.config(d, container_memory_gb=110, env={'MANTIC_RAM_GB': 92, 'MANTIC_CPU_LANE': '8'}))
            self.assertEqual((sized['env']['MANTIC_RAM_GB'], sized['env']['MANTIC_CPU_LANE']), ('92', '8'))
            self.assertEqual(sized['env']['MANTIC_DISK_READERS'], '8')
            for bad in ({'env': {'MANTIC_RAM_GB': '0'}}, {'env': {'MANTIC_RAM_GB': '92.5'}},
                        {'env': {'MANTIC_CPU_LANE': '-1'}}, {'env': {'MANTIC_RAM_GB': 110}},
                        {'container_memory_gb': 110}, {'env': ['MANTIC_RAM_GB']}, {'env': {'MANTIC_RAM_GB': True}}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load(self.config(d, **bad))
            # recording which experts traffic uses changes nothing the engine computes: the file with the seed off
            recording = load(self.config(d, env={'MANTIC_USAGE': '/data/usage.txt', 'MANTIC_USAGE_SEED': '0'}))
            self.assertEqual((recording['env']['MANTIC_USAGE'], recording['env']['MANTIC_USAGE_SEED']),
                             ('/data/usage.txt', '0'))
            for bad in ({'MANTIC_USAGE': '/data/usage.txt'}, {'MANTIC_USAGE': '/data/usage.txt', 'MANTIC_USAGE_SEED': '1'},
                        {'MANTIC_USAGE_SEED': '0'}, {'MANTIC_USAGE': '0', 'MANTIC_USAGE_SEED': '0'}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    load(self.config(d, env=bad))

    def test_cli_passes_the_checkpoint_flags_to_the_loader(self):
        from cli.main import main
        for argv, expected in ((['mantic', 'serve', '--dry-run'], None), (['mantic', 'serve', '--small', '--dry-run'], 'small'),
                               (['mantic', 'serve', '--coder', '--dry-run'], 'coder'), (['mantic', 'check', '--coder'], 'coder')):
            with self.subTest(argv=argv), patch('sys.argv', argv), \
                 patch('cli.main.load', side_effect=ValueError('stop here')) as loader, patch('sys.stderr', io.StringIO()):
                self.assertEqual(main(), 1)
                self.assertEqual(loader.call_args.kwargs['model'], expected)
        with patch('sys.argv', ['mantic', 'serve', '--small', '--coder']), patch('sys.stderr', io.StringIO()), \
             self.assertRaises(SystemExit):
            main()

    def test_small_and_coder_serve_their_own_folder_and_pack(self):
        from mantic_config import model_files
        with tempfile.TemporaryDirectory() as d:
            prior = Path(d) / 'prior.txt'
            prior.write_text('')
            with patch('mantic_config.ROOT', Path(d) / 'root'):
                (Path(d) / 'root/runtime/usage').mkdir(parents=True)
                (Path(d) / 'root/runtime/usage/prior.txt').write_text('')
                path = self.config(d, model_dir='models/base')
                base = load(path)
                self.assertEqual(base['model'], 'base')
                self.assertIn('MANTIC_PRIOR', base['env'])
                for model, folder, experts in (('small', 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M', 384),
                                               ('coder', 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder', 192)):
                    with self.subTest(model=model):
                        cfg = load(path, model=model)
                        self.assertEqual(cfg['model_dir'], str(Path(d) / 'models' / folder))   # beside model_dir
                        self.assertEqual(cfg['base_model_dir'], str(Path(d) / 'models/base'))
                        self.assertEqual(cfg['variant'], model)      # its own calibration and manifest names
                        self.assertEqual(cfg['args'][1], str(Path(d) / 'models' / folder / 'pack'))
                        # the routing prior numbers 384 experts: the Coder's only through its selection file
                        self.assertEqual('MANTIC_PRIOR' in cfg['env'], experts == 384)
                        shards, engram = model_files(cfg)
                        # no Engram copy of its own: the base folder's
                        self.assertEqual(engram, [Path(d) / 'models/base/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf'])
                        self.assertEqual(len(shards), 5)
                # the Coder's prior: each layer's counts picked through the release's kept-experts list
                (Path(d) / 'root/runtime/usage/prior.txt').write_text(
                    ''.join(f'{il} ' + ' '.join(str(il * 1000 + e) for e in range(384)) + '\n' for il in range(40)))
                selection = Path(d) / 'models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder/expert-selection'
                selection.mkdir(parents=True)
                kept = {str(il): list(range(383, -1, -2)) for il in range(40)}
                (selection / 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json').write_text(
                    json.dumps({'kept_experts': kept}))
                remapped = Path(load(path, model='coder')['env']['MANTIC_PRIOR'])
                self.assertEqual(remapped, Path(d) / 'root/runtime/usage/prior-coder.txt')
                rows = remapped.read_text().splitlines()
                self.assertEqual(len(rows), 40)
                self.assertEqual(rows[2].split()[:3], ['2', '2383', '2381'])
                self.assertEqual(len(rows[2].split()), 193)
                kept['7'] = kept['7'][:-1]                              # a selection that does not fit: no prior
                (selection / 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json').write_text(
                    json.dumps({'kept_experts': kept}))
                self.assertNotIn('MANTIC_PRIOR', load(path, model='coder')['env'])
                coder = load(path, model='coder')
                self.assertEqual(model_files(coder)[0][0].parent, Path(d) / 'models/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder/IQ2_XXS')
                own = Path(coder['model_dir']) / 'DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf'
                own.parent.mkdir(parents=True, exist_ok=True)
                own.write_text('')
                self.assertEqual(model_files(coder)[1], [own])          # a copy of its own wins
                # configured folders, and what cannot be combined
                self.assertEqual(load(self.config(d, model_dir='models/base', small_dir='elsewhere'), model='small')['model_dir'],
                                 str(Path(d) / 'elsewhere'))
                with self.assertRaisesRegex(ValueError, 'base checkpoint only'):
                    load(path, model='coder', ablate=True)
                with self.assertRaisesRegex(ValueError, 'unknown model'):
                    load(path, model='other')

    def test_the_vision_projector_is_a_path_and_serves_every_checkpoint(self):
        from mantic_config import ROOT
        with tempfile.TemporaryDirectory() as d:
            cfg = load(self.config(d, model_dir='weights'))
            self.assertNotIn('mmproj_file', cfg)
            projector = Path(d) / 'weights/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf'
            projector.parent.mkdir(exist_ok=True)
            projector.touch()
            for model in ('base', 'small', 'coder'):
                auto = load(self.config(d, model_dir='weights'), model=model)
                self.assertEqual(auto['mmproj_file'], str(projector))
            self.assertNotIn('vision_exe', load(self.config(d, model_dir='weights', mmproj_file=None)))
            for model, shards in (('base', 'weights/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf'),
                                  ('coder', 'DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder/IQ2_XXS/'
                                            'DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf')):
                with self.subTest(model=model):
                    cfg = load(self.config(d, model_dir='weights', mmproj_file='enc/mmproj.gguf'), model=model)
                    self.assertEqual(cfg['mmproj_file'], str(Path(d) / 'enc/mmproj.gguf'))
                    self.assertEqual(cfg['vision_model'], str(Path(d) / shards))   # the served checkpoint's vocabulary
                    self.assertEqual(cfg['vision_exe'], str(ROOT / 'build/mantic-vision'))
                    self.assertEqual(cfg['vision_dir'], str(ROOT / 'runtime/vision'))
            with self.assertRaises(ValueError):
                load(self.config(d, mmproj_file=''))

    def test_invalid_context_and_environment(self):
        with tempfile.TemporaryDirectory() as d:
            for changes in ({'max_context': True}, {'max_context': 1048577}, {'max_context': 4095},
                            {'max_context': -1}, {'max_context': 1048576.0}, {'max_context': '1048576'}, {'port': 'bad'},
                            {'env': {'STRATA_GLM_RAM_GB': '92'}}, {'env': {'MANTIC_RAM_GB': True}},
                            {'vision': {'exe': 'anything'}}, {'model_name': 'coder'}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    load(self.config(d, **changes))

    def test_context_capacity_is_passed_to_engine_for_both_variants(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(load(self.config(d))['max_context'], 262144)
            for context in (4096, 262144, 262145, 524288, 1048576):
                for ablate in (False, True):
                    with self.subTest(context=context, ablate=ablate):
                        cfg = load(self.config(d, max_context=context), ablate=ablate)
                        self.assertEqual(cfg['max_context'], context)
                        self.assertEqual(cfg['args'][cfg['args'].index('--max-context') + 1], str(context))
                        # DeepSeek's recommended sampling, and an output cap the context cannot hold served as its room
                        self.assertEqual(cfg['sampling'], {'temperature': 1.0, 'top_p': 1.0, 'top_k': 0,
                                                           'max_tokens': 262144})
                        self.assertIs(cfg['fit_max_tokens'], True)
                        self.assertEqual(cfg['context_pool'], 4 * context)
                        self.assertIs(cfg['dynamic_pool'], True)
                        self.assertIs(cfg['dynamic_kv'], True)
                        self.assertNotIn('--context-pool', cfg['args'])
                        self.assertIn('--dynamic-pool', cfg['args'])
                        self.assertIn('--dynamic-kv', cfg['args'])

    def test_dynamic_kv_and_pool_are_independent(self):
        with tempfile.TemporaryDirectory() as d:
            for kv in (True, False):
                for pool in (True, False):
                    with self.subTest(kv=kv, pool=pool):
                        cfg = load(self.config(d, dynamic_kv=kv, dynamic_pool=pool))
                        self.assertEqual('--dynamic-kv' in cfg['args'], kv)
                        self.assertEqual('--dynamic-pool' in cfg['args'], pool)
                        self.assertEqual(cfg['context_pool'], (4 if pool else 1) * cfg['max_context'])
                        self.assertNotIn('--context-pool', cfg['args'])
            for value in (1, 0, 'true', 'yes', None):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'dynamic_kv'):
                    load(self.config(d, dynamic_kv=value))
            with self.assertWarnsRegex(UserWarning, 'dynamic_pool: false'):
                cfg = load(self.config(d, context_pool=524288))
            self.assertIn('--dynamic-pool', cfg['args'])
            self.assertNotIn('--context-pool', cfg['args'])

    def test_the_context_pool_is_at_least_one_conversation_and_is_passed_to_the_engine(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = load(self.config(d, max_context=524288, dynamic_pool=False, context_pool=1048576))
            self.assertEqual((cfg['max_context'], cfg['context_pool']), (524288, 1048576))
            self.assertEqual(cfg['args'][cfg['args'].index('--context-pool') + 1], '1048576')
            self.assertEqual(cfg['args'][cfg['args'].index('--max-context') + 1], '524288')
            self.assertEqual(cfg['args'][:2], ['--glm-pack', cfg['args'][1]])      # (the pack stays the second word)
            # (a pool of exactly one conversation is the default: the engine is not told)
            cfg = load(self.config(d, max_context=524288, dynamic_pool=False, context_pool=524288))
            self.assertNotIn('--context-pool', cfg['args'])
            for pool in (262144, True, '1048576', 1048576.0, 4 * 1048576 + 1):
                with self.subTest(pool=pool), self.assertRaisesRegex(ValueError, 'context_pool'):
                    load(self.config(d, max_context=524288, dynamic_pool=False, context_pool=pool))

    def test_dynamic_pool_reserves_nothing_and_does_not_use_the_context_pool(self):
        with tempfile.TemporaryDirectory() as d:
            for extra in ({}, {'context_pool': 1048576}):
                with self.subTest(extra=extra):
                    if extra:
                        with self.assertWarnsRegex(UserWarning, 'context_pool is ignored'):
                            cfg = load(self.config(d, max_context=524288, dynamic_pool=True, **extra))
                    else:
                        cfg = load(self.config(d, max_context=524288, dynamic_pool=True))
                    self.assertIs(cfg['dynamic_pool'], True)
                    self.assertIn('--dynamic-pool', cfg['args'])
                    self.assertNotIn('--context-pool', cfg['args'])
                    # (what the conversations may hold together then: every one of them its max_context)
                    self.assertEqual(cfg['context_pool'], 4 * 524288)
                    self.assertEqual(cfg['args'][:2], ['--glm-pack', cfg['args'][1]])
                    self.assertEqual(cfg['args'][-2:], ['--prefill', 'auto'])
            # An explicit false reserves the pool, and passed when it is more than one conversation
            cfg = load(self.config(d, max_context=524288, dynamic_pool=False, context_pool=1048576))
            self.assertIs(cfg['dynamic_pool'], False)
            self.assertNotIn('--dynamic-pool', cfg['args'])
            self.assertEqual(cfg['args'][cfg['args'].index('--context-pool') + 1], '1048576')
            for value in (1, 0, 'true', 'yes', None):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'dynamic_pool'):
                    load(self.config(d, max_context=524288, dynamic_pool=value))
            # (a context_pool that is not valid is refused in either mode: a typo does not hide behind the switch)
            with self.assertRaisesRegex(ValueError, 'context_pool'):
                load(self.config(d, max_context=524288, dynamic_pool=True, context_pool=262144))

    def test_old_calibration_is_never_relabelled(self):
        with tempfile.TemporaryDirectory() as d:
            # a calibration belongs to the binaries it was measured with: the loader adds this checkout's own and a
            # file cannot name another
            with self.assertRaisesRegex(ValueError, 'fixed by the engine profile'):
                load(self.config(d, env={'MANTIC_PREFILL_EXECUTOR_CALIBRATION': '/old/calibration'}))
            self.assertNotEqual(load(self.config(d))['env'].get('MANTIC_PREFILL_EXECUTOR_CALIBRATION'), '/old/calibration')


class Deployment(unittest.TestCase):
    def test_busy_gpu_never_stops_process_or_writes_config(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch('tools.launch.ROOT', Path(directory)), \
             patch('tools.launch.GPU_LOCK', Path(directory) / 'gpu.lock'), \
             patch('tools.launch.check', return_value={'ready':True}), \
             patch('tools.launch.ensure_image'), \
             patch('tools.launch.capture', return_value='12345'), \
             patch('tools.launch.write_effective') as write, \
             patch('tools.launch.run_foreground') as call:
            with self.assertRaisesRegex(RuntimeError, 'left running'):
                launch({})
            write.assert_not_called(); call.assert_not_called()

    def runtime_root(self, directory):
        root = Path(directory)
        (root / 'config').mkdir()
        (root / 'containers').mkdir()
        (root / 'containers/Containerfile').write_text('FROM scratch\n')
        pin = {'image': 'sha256:' + 'a' * 64, 'cuda': '13.0.0', 'rocm': '7.2.4', 'tag': 'localhost/mantic-runtime:test'}
        (root / 'config/runtime.lock.yaml').write_text(json.dumps(pin, indent=2) + '\n')
        return root, pin

    def podman(self, *, present=False, build_exit=0, built='sha256:' + 'b' * 64):
        calls = []

        def run(argv, **kwargs):
            calls.append((argv, kwargs))
            if argv[:3] == ['podman', 'image', 'exists']:
                return subprocess.CompletedProcess(argv, 0 if present else 1, '', '')
            self.assertEqual(argv[:2], ['podman', 'build'])
            if not build_exit:
                Path(argv[argv.index('--iidfile') + 1]).write_text(built)
            return subprocess.CompletedProcess(argv, build_exit)
        return run, calls

    def test_missing_runtime_image_is_built_and_pinned(self):
        from tools import launch as launcher
        with tempfile.TemporaryDirectory() as directory, patch('sys.stderr', io.StringIO()) as err:
            root, pin = self.runtime_root(directory)
            run, calls = self.podman()
            with patch('tools.launch.ROOT', root), patch('tools.launch.subprocess.run', side_effect=run):
                built = launcher.ensure_image()
            self.assertEqual(built, 'sha256:' + 'b' * 64)
            # The local rebuild never changes the release lock.
            self.assertEqual(json.loads((root / 'config/runtime.lock.yaml').read_text()), pin)
            self.assertEqual(json.loads((root / 'runtime/image.json').read_text())['image'], built)
            argv = calls[1][0]
            self.assertEqual(argv[argv.index('--file') + 1], str(root / 'containers/Containerfile'))
            self.assertEqual(argv[argv.index('--tag') + 1], pin['tag'])
            # the build context is an empty folder, never the checkout with its weights
            self.assertFalse(Path(argv[-1]).is_relative_to(root))
            self.assertIn('not in local storage', err.getvalue())
            # the next start finds the recorded image and builds nothing
            run, calls = self.podman(present=True)
            with patch('tools.launch.ROOT', root), patch('tools.launch.subprocess.run', side_effect=run):
                self.assertEqual(launcher.ensure_image(), built)
            self.assertEqual([argv[:3] for argv, _ in calls], [['podman', 'image', 'exists']])
            self.assertEqual(calls[0][0][3], built)
            with patch('tools.launch.ROOT', root):
                (root / 'containers/Containerfile').write_text('FROM another-image\n')
                self.assertEqual(launcher.image(), pin['image'])
                (root / 'runtime/image.json').write_text('broken')
                self.assertEqual(launcher.image(), pin['image'])

    def test_failed_runtime_image_build_keeps_the_pin(self):
        from tools import launch as launcher
        with tempfile.TemporaryDirectory() as directory, patch('sys.stderr', io.StringIO()):
            root, pin = self.runtime_root(directory)
            run, _ = self.podman(build_exit=125)
            with patch('tools.launch.ROOT', root), patch('tools.launch.subprocess.run', side_effect=run), \
                 self.assertRaisesRegex(RuntimeError, r'podman build of containers/Containerfile failed \(exit 125\)'):
                launcher.ensure_image()
            self.assertEqual(json.loads((root / 'config/runtime.lock.yaml').read_text()), pin)

    def test_podman_errors_are_not_taken_for_a_missing_image(self):
        from tools import launch as launcher
        broken = subprocess.CompletedProcess([], 125, '', 'cannot connect to the storage')
        with patch('tools.launch.subprocess.run', return_value=broken), \
             self.assertRaisesRegex(RuntimeError, 'cannot connect to the storage'):
            launcher.image_exists('sha256:' + 'a' * 64)

    def test_check_names_the_missing_image(self):
        from tools import launch as launcher
        with tempfile.TemporaryDirectory() as directory:
            root, pin = self.runtime_root(directory)
            run, _ = self.podman()
            cfg = {'variant': 'base', 'model_name': 'ds41', 'max_context': 1}
            with patch('tools.launch.ROOT', root), patch('tools.launch.subprocess.run', side_effect=run), \
                 patch('tools.launch.validate_assets'), \
                 patch('tools.launch.capture', return_value='RTX 3090, 01:00.0'), \
                 patch('serve.server.amd_gpu_nodes', return_value=[{'arch': 'gfx1151'}]), \
                 patch('tools.launch.Path.exists', return_value=True):
                self.assertEqual(launcher.check(cfg)['errors'],
                                 [f"Runtime image {pin['image']} is not in local storage; "
                                  "`mantic serve` builds it from containers/Containerfile"])
                self.assertEqual(launcher.check(cfg, need_image=False)['errors'], [])

    def test_serve_reports_other_problems_before_building_the_image(self):
        with patch('tools.launch.check', return_value={'ready': False, 'errors': ['model missing']}) as checked, \
             patch('tools.launch.ensure_image') as ensure:
            with self.assertRaisesRegex(RuntimeError, 'model missing'):
                launch({})
            ensure.assert_not_called()
            self.assertEqual(checked.call_args.kwargs, {'need_image': False})

    def test_ready_service_must_be_the_one_that_was_asked_for(self):
        from tools import launch as launcher
        cfg = {'host': '127.0.0.1', 'port': 1, 'model_name': 'ds41', 'max_context': 262144, 'engine_ready_s': 5}
        health = {'status': 'ok', 'model': 'ds41', 'service': 'mantic', 'max_context': 262144}

        def ready(**answered):
            out = io.StringIO()
            body = json.dumps(dict(health, **answered)).encode()
            with patch('tools.launch.subprocess.run', return_value=type('R', (), {'returncode': 0})()), \
                 patch('tools.launch.urllib.request.urlopen', return_value=io.BytesIO(body)), \
                 patch('sys.stdout', out):
                launcher.wait_ready(cfg)
            return json.loads(out.getvalue())

        self.assertEqual(ready(), {'ready': True, 'model': 'ds41', 'service': 'mantic', 'max_context': 262144})
        for answered in ({'max_context': 524288}, {'service': 'strata'}, {'model': 'other'}):
            with self.subTest(answered=answered), self.assertRaisesRegex(RuntimeError, 'Unexpected service identity'):
                ready(**answered)


class Admission(unittest.TestCase):
    def test_poll_timeout_keeps_order_and_cancelled_middle_is_removed(self):
        gate = FifoGate()
        gate.acquire()
        first, cancelled, last = (gate.waiter() for _ in range(3))
        self.assertFalse(first.acquire(timeout=0))
        self.assertFalse(last.acquire(timeout=0))
        cancelled.close()
        gate.release()
        self.assertFalse(last.acquire(timeout=0))
        self.assertTrue(first.acquire(timeout=0))
        first.close()
        gate.release()
        self.assertTrue(last.acquire(timeout=0))
        last.close()
        gate.release()
        self.assertFalse(gate.locked())
        self.assertEqual(len(gate.pending), 0)

    def test_timed_shutdown_probe_leaves_no_queued_ticket(self):
        gate = FifoGate()
        gate.acquire()
        self.assertFalse(gate.acquire(timeout=0))
        gate.release()
        self.assertTrue(gate.acquire(timeout=0))
        gate.release()


if __name__ == '__main__':
    unittest.main()
