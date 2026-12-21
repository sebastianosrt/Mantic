"""./mantic.sh's screen (cli/tui.py): the flow against a scripted screen, the dashboard's boxes against /metrics, and
the screen itself driven by Textual's pilot."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from rich.console import Console
import yaml

import model_fixture as fixture
from mantic_config import PREFIX, load, validate_assets
import cli.tui as T
from cli import tui_dash as D
from cli.tui_bridge import Bridge, LoadWatch, describe
from cli.tui_look import EntryScreen, StopScreen, complete_folder
from tools import setup_model as S

DEFAULT = object()   # a typed answer: what the question proposes


@contextmanager
def checkout(**kwargs):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        config, folder = fixture.checkout(root, **kwargs)
        with patch('mantic_config.ROOT', root):
            yield root, config, folder


def calibrated(root, cfg):
    path = root / 'runtime/calibration' / (cfg['setup'] + '.json')
    path.write_text(json.dumps({'identity': S.host_identity(cfg), 'pairs': []}))


class ScriptedUI:
    """The Bridge's side of the flow, answered from a script: what the flow said, asked and ran is in `calls`."""

    def __init__(self, answers, codes=(), on_serve=None, on_run=None):
        self.answers, self.codes, self.on_serve, self.on_run = list(answers), list(codes), on_serve, on_run
        self.calls, self.checked = [], []
        self.stop_asked = threading.Event()

    def note(self, *call):
        self.calls.append(call)
        return True

    def step(self, n, title):
        return self.note('step', n, title)

    def say(self, msg=''):
        return self.note('say', msg)

    def ok(self, msg):
        return self.note('ok', msg)

    def warn(self, msg):
        return self.note('warn', msg)

    def model(self, name):
        return self.note('model', name)

    def progress(self, msg=None, frac=None):
        return True

    def again(self):
        return self.note('again')

    def fail(self, msg, hint=None):
        self.note('fail', msg, hint)
        raise SystemExit(1)

    def ask(self, question, choices, default):
        self.note('ask', question, choices)
        return self.answers.pop(0)

    def choose(self, question, intro, options, default, outro=(), keys=None):
        self.note('choose', [o[0].split()[0] for o in options], [o[1] for o in options], default, keys)
        answer = self.answers.pop(0)
        if answer is DEFAULT:                                       # Enter on the row under the cursor
            return default
        return next(i for i, o in enumerate(options) if o[0].startswith(answer)) if isinstance(answer, str) else answer

    def text(self, question, intro, default='', check=None, folders=False):
        while True:   # (as the screen: an answer that is refused is said, and the question stays)
            answer = self.answers.pop(0)
            answer = default if answer is DEFAULT else answer
            self.note('text', question, default, answer)
            if answer is None:
                return None
            try:
                problem = check(answer) if check else None
            except Exception as e:   # noqa: BLE001
                problem = str(e)
            self.checked.append(problem)
            if not problem:
                return answer

    def run(self, cmd, cwd=None, env=None, keep=True):
        cmd = [str(c) for c in cmd]
        self.note('run', cmd)
        if self.on_run:
            self.on_run(cmd)
        return subprocess.CompletedProcess(cmd, self.codes.pop(0) if self.codes else 0)

    def serve(self, cmd, info):
        self.note('serve', cmd, info)
        if self.on_serve:
            self.on_serve(self)
        return 0

    def did(self, kind):
        return [c[1:] for c in self.calls if c[0] == kind]


def stopped_here(ui):
    ui.stop_asked.set()


class Flow(unittest.TestCase):
    def setUp(self):
        gone = patch.object(T, 'service_gone', return_value=True)   # (no Podman in these tests)
        self.gone = gone.start()
        self.addCleanup(gone.stop)

    def test_a_ready_model_is_started_and_watched(self):
        with checkout() as (root, config, folder):
            calibrated(root, load(config, model='ud'))
            ui = ScriptedUI(['ud', 'Quit'], on_serve=stopped_here)
            with patch.object(T, 'running_service', return_value=None):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertEqual(ui.did('step'), [(1, 'Model'), (4, 'Start'), (1, 'Model')])   # no pack, no calibration
            self.assertEqual(ui.did('run'), [([sys.executable, '-m', 'cli.main', '--config', str(config), 'serve',
                                               '--model', 'ud', '--engram', 'iq4_nl', '--detach', '--no-wait'],)])
            (follow, info), = ui.did('serve')
            self.assertEqual(follow, ['podman', 'logs', '--follow', '--tail', '400', 'mantic'])
            self.assertEqual((info['model'], info['quant'], info['api'], info['metrics']),
                             ('ud', 'UD-IQ1_M', 'http://127.0.0.1:18030/v1', 'http://127.0.0.1:18030/metrics'))
            self.assertEqual(info['log'], str(root / 'logs/engine.log'))
            self.gone.assert_called_once_with()                         # (once its container is really gone)
            self.assertEqual(ui.did('again'), [()])                     # stopped on the screen: the picker again,
            names, states, default, keys = ui.did('choose')[1]
            self.assertEqual(default, names.index('ud'))                # with the model it served under the cursor
            self.assertEqual(keys, {'d': names.index('Download'), 'a': names.index('Add'),
                                    'e': names.index('Add') + 1, 'q': names.index('Quit')})
            self.assertEqual(len(ui.did('choose')), 2)                  # one Engram only: no second question

    def test_a_model_never_served_here_gets_its_pack_and_calibration_first(self):
        with checkout(with_pack=False) as (root, config, folder):
            def build(cmd):
                if 'tools.prepare_assets' in cmd:
                    fixture.pack(folder, [*sorted(folder.glob('*.gguf')), root / 'models/base' / fixture.ENGRAM])

            def measure(cfg, run, note):
                self.assertEqual(cfg['variant'], 'ud')
                self.assertEqual(run(['podman', 'run', 'mantic-calibrate']), 0)
                calibrated(root, cfg)
                note('calibration: 3 expert type pairs measured')
                return root / 'runtime/calibration/ud.json'
            ui = ScriptedUI(['ud', 'Quit'], on_serve=stopped_here, on_run=build)
            with patch.object(T, 'running_service', return_value=None), patch.object(S, 'calibrate', measure), \
                 patch('cli.tui.time.sleep') as slept:
                self.assertEqual(T.flow(ui, config, port=18031), 0)
            self.assertEqual(ui.did('choose')[0][1][1], 'first run: pack and calibration')
            self.assertEqual(ui.did('step'), [(1, 'Model'), (2, 'Pack'), (3, 'Calibration'), (4, 'Start'), (1, 'Model')])
            ran = [cmd for cmd, in ui.did('run')]
            self.assertEqual(ran[0][1:], ['-m', 'tools.prepare_assets', '--config', str(config), '--model', 'ud'])
            self.assertEqual(ran[1], ['podman', 'run', 'mantic-calibrate'])
            self.assertEqual(ran[2][-9:], ['serve', '--model', 'ud', '--engram', 'iq4_nl', '--port', '18031',
                                           '--detach', '--no-wait'])
            self.assertEqual(slept.call_count, S.SETTLE_S)              # the pause between the two loads of the model
            self.assertIn(('calibration: 3 expert type pairs measured',), ui.did('ok'))
            self.assertEqual(ui.did('serve')[0][1]['api'], 'http://127.0.0.1:18031/v1')
            self.assertEqual(ui.did('choose')[1][1][1], 'ready')        # the next time: nothing to set up

    def test_a_measurement_without_figures_is_said_and_the_model_starts(self):
        with checkout() as (root, config, folder):
            def measure(cfg, run, note):
                note('no calibration for ud: calibration must contain one to 64 pairs')
            ui = ScriptedUI(['ud', 'Quit'], on_serve=stopped_here)
            with patch.object(T, 'running_service', return_value=None), patch.object(S, 'calibrate', measure), \
                 patch('cli.tui.time.sleep'):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertIn('plans its prompts from what it measures', ui.did('warn')[0][0])
            self.assertEqual(len(ui.did('serve')), 1)

    def test_a_step_that_fails_ends_the_flow_with_its_reason(self):
        with checkout(with_pack=False) as (root, config, folder):
            ui = ScriptedUI(['ud'], codes=[2])
            with patch.object(T, 'running_service', return_value=None), self.assertRaises(SystemExit):
                T.flow(ui, config)
            self.assertIn('pack of ud could not be built (exit code 2)', ui.did('fail')[0][0])
            self.assertEqual(ui.did('serve'), [])
        with checkout() as (root, config, folder):
            def busy(cfg, run, note):
                raise RuntimeError('The GPU is in use by another process: the calibration needs it to itself')
            ui = ScriptedUI(['ud'])
            with patch.object(T, 'running_service', return_value=None), patch.object(S, 'calibrate', busy), \
                 self.assertRaises(SystemExit):
                T.flow(ui, config)
            self.assertEqual(ui.did('fail')[0], ('The calibration of ud did not run',
                                                 'The GPU is in use by another process: the calibration needs it to itself'))
        with checkout() as (root, config, folder):
            calibrated(root, load(config, model='ud'))
            ui = ScriptedUI(['ud'], codes=[1])
            with patch.object(T, 'running_service', return_value=None), self.assertRaises(SystemExit):
                T.flow(ui, config)
            self.assertIn('Mantic did not start (exit code 1)', ui.did('fail')[0][0])

    def test_add_with_deleted_default_and_vision_enabled(self):
        with checkout() as (root, config, folder):
            folder.rename(root / 'models/elsewhere')
            (root / 'models/base').rename(root / 'models/gone')
            cfg = dict(json.loads(config.read_text()), mmproj_file='old.gguf', default_model='ud')
            config.write_text(json.dumps(cfg))
            other = root / 'new/IQ2_XXS'
            fixture.shards(other, 5, present=range(1, 6))
            ui = ScriptedUI(['Add', str(other.parent), DEFAULT, 'Quit'])
            with patch.object(T, 'running_service', return_value=None):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertEqual(ui.checked, [None, None])
            self.assertEqual(ui.did('choose')[0][0], ['Download', 'Add', 'Add', 'Quit'])
            result = S.configured(config)
            self.assertEqual(result['models'], {'ud-iq1_m': str(other)})
            self.assertEqual(result['default_model'], 'base')
            self.assertEqual(result['mmproj_file'], 'old.gguf')

    def test_download_confirms_and_starts_the_1214_model_without_another_prompt(self):
        for name, label in [('1214-iq2_xxs', 'Flash 1214 Uncensored'), ('1214-standard-iq2_xxs', 'Flash 1214 Standard')]:
            with self.subTest(model=name):
                self.check_1214_download(name, label)

    def check_1214_download(self, name, label):
        from mantic_config import DRAFT_1214, PREFIX_1214, model_files, verify_1214
        with checkout() as (root, config, folder):
            plan = T.restore_assets.inventory(config, name)
            quant = plan.folder
            parent = quant.parent

            def run(cmd):
                if 'tools.restore_assets' in cmd:
                    self.assertEqual(cmd[3:], ['--config', str(config), '--model', name])
                    shards = fixture.shards(quant, 7, present=range(1, 8), prefix=PREFIX_1214)
                    draft = parent / DRAFT_1214
                    draft.write_bytes(b'draft')
                    sources = [*shards, draft]
                    (parent / 'SHA256SUMS').write_text(''.join(
                        f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(parent)}\n' for p in sources))
                    verify_1214({'draft_dir': parent}, sources, prepare=True)
                    S.register_model(config, name, quant)
                elif 'tools.prepare_assets' in cmd:
                    self.assertEqual(cmd[-2:], ['--model', name])
                    shards, tables = model_files(load(config, model=name))
                    fixture.pack(quant, [*shards, *tables])

            ui = ScriptedUI(['Download', label, 'y', 'Quit'], on_run=run, on_serve=stopped_here)
            with patch.object(T, 'running_service', return_value=None), patch.object(S, 'SETTLE_S', 0), \
                 patch.object(S, 'calibrate', side_effect=lambda cfg, run, note: note('measured')), \
                 patch.object(T, 'disk_space', return_value=[(root, sum(a.size for a in plan.files), 400000000000)]):
                self.assertEqual(T.flow(ui, config, port=18031), 0)
            self.assertEqual(len(ui.did('ask')), 1)
            for detail in (str(quant), '257.50 GB', '400.00 GB', 'start?'):
                self.assertIn(detail, ui.did('ask')[0][0])
            self.assertEqual(ui.did('choose')[1][1], [
                f'{sum(a.size for a in T.restore_assets.inventory(config, key).files) / 1e9:.1f} GB'
                for key in T.restore_assets.catalog()['models']] + [None])
            self.assertEqual([s for _, s in ui.did('step')], ['Model', 'Pack', 'Calibration', 'Start', 'Model'])
            self.assertEqual(ui.did('run')[-1][0][-9:], ['serve', '--model', name, '--engram', 'iq4_nl',
                                                         '--port', '18031', '--detach', '--no-wait'])
            self.assertEqual(ui.did('serve')[0][1]['model'], name)

    def test_derisked_download_starts_with_dmtp_without_packing(self):
        with checkout() as (root, config, _):
            plan = T.restore_assets.inventory(config, 'nemochonk-derisked')
            for name in T.mantic_config.nemochonk.BINARIES:
                (root / 'build' / name).touch()

            def run(cmd):
                if 'tools.restore_assets' in cmd:
                    self.assertEqual(cmd[-2:], ['--model', plan.model])
                    for asset in plan.files:
                        asset.path.parent.mkdir(parents=True, exist_ok=True)
                        asset.path.touch()
                    S.register_model(config, plan.model, plan.folder)

            ui = ScriptedUI(['Download', 'NemoChonk Nano Derisked', 'y', 'Quit'],
                            on_run=run, on_serve=stopped_here)
            with patch.object(T, 'running_service', return_value=None), \
                 patch.object(T, 'disk_space', return_value=[(root, 10, 20)]):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertEqual([s for _, s in ui.did('step')], ['Model', 'Start', 'Model'])
            self.assertEqual(ui.did('serve')[0][1]['model'], plan.model)
            self.assertEqual(load(config, model=plan.model)['args'][3], str(plan.files[-1].path))
            self.assertEqual(load(config)['model'], 'base')

    def test_dmtp_only_returns_to_picker_without_starting(self):
        with checkout() as (root, config, _):
            before = config.read_bytes()
            ui = ScriptedUI(['Download', 'NemoChonk DMTP-5', 'y', 'Quit'])
            with patch.object(T, 'running_service', return_value=None), \
                 patch.object(T, 'disk_space', return_value=[(root, 10, 20)]):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertEqual(ui.did('run')[0][0][-2:], ['--model', 'nemochonk-dmtp5'])
            self.assertNotIn('start?', ui.did('ask')[0][0])
            self.assertFalse(ui.did('serve'))
            self.assertEqual(config.read_bytes(), before)

    def test_download_cancel_space_and_transfer_errors_return_to_picker(self):
        with checkout() as (root, config, folder):
            config.write_text('{}')
            ui = ScriptedUI(['Download', 'Back', 'Download', 'Flash 1017 Base', 'n',
                             'Download', 'Flash 1017 Small', 'Back', 'Download', 'Flash 1017 Coder', 'y',
                             'Back', 'Quit'], codes=[2])
            space = [[(root, 10, 20)], [(root, 20, 10)], [(root, 10, 20)]]
            with patch.object(T, 'running_service', return_value=None), patch.object(T, 'disk_space', side_effect=space):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertIn('Insufficient disk space', ui.did('ask')[1][0])
            self.assertIn('failed', ui.did('ask')[-1][0])
            self.assertEqual(ui.did('run'), [([sys.executable, '-m', 'tools.restore_assets',
                                               '--config', str(config), '--model', 'coder'],)])
            self.assertEqual(ui.did('serve'), [])
            self.assertEqual(config.read_text(), '{}')

    def test_configured_1214_destination_survives_before_first_download(self):
        with checkout() as (root, config, _):
            before = 'default_model: 1214-iq2_xxs\nmodels:\n  1214-iq2_xxs: extra/drive/IQ2_XXS\n'
            config.write_text(before)
            ui = ScriptedUI(['Download', 'Flash 1214 Uncensored', 'n', 'Quit'])
            with patch.object(T, 'running_service', return_value=None), \
                 patch.object(T, 'disk_space', return_value=[(root, 10, 20)]):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertIn(str(root / 'extra/drive/IQ2_XXS'), ui.did('ask')[0][0])
            self.assertFalse((root / 'extra').exists())
            self.assertEqual(config.read_text(), before)

    def test_yaml_only_model_is_downloaded_registered_and_selected(self):
        with checkout() as (root, config, _), patch.object(T.restore_assets, 'ROOT', root):
            catalog = T.restore_assets.catalog()
            # A different publisher can reuse the base filenames with different bytes.
            shards = fixture.shards(root / 'source', 6, present=range(1, 7), prefix=PREFIX)
            blobs = {'subdir/' + p.name: p.read_bytes() for p in shards}
            catalog['models']['extra'] = {
                'label': 'Extra quant', 'checkpoint': 1017, 'folder': 'alternate/extra',
                'repo': 'owner/extra', 'revision': 'a' * 40,
                'files': {n: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for n, b in blobs.items()},
            }
            (root / 'config/downloads.yaml').write_text(yaml.safe_dump(catalog, sort_keys=False))

            def fetch(asset, stream, progress):
                self.assertEqual(asset.repo, 'owner/extra')
                stream.write(blobs[asset.filename])

            def run(cmd):
                self.assertEqual(cmd[-2:], ['--model', 'extra'])
                with patch.object(sys, 'argv', cmd[2:]), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    T.restore_assets.main()

            ui = ScriptedUI(['Download', 'Extra quant', 'y'], on_run=run)
            with patch('tools.hub_download.transfer', side_effect=fetch) as transfer:
                row, table = T.pick_model(ui, config)
            self.assertEqual(transfer.call_count, len(shards))
            self.assertEqual(row['name'], 'extra')
            self.assertEqual(row['folder'], str(root / 'models/alternate/extra'))
            self.assertEqual(table['steps'], ['pack', 'calibration'])
            cfg = load(config, model='extra')
            self.assertEqual(cfg['model_dir'], row['folder'])
            installed = [Path(row['folder']) / p.name for p in shards]
            fixture.pack(row['folder'], installed)
            self.assertEqual(validate_assets(cfg)[:len(shards)], installed)
            self.assertEqual(load(config)['model'], 'base')
            self.assertIn('ud', load(config)['models'])

    def test_a_folder_is_added_from_the_picker(self):
        with checkout() as (root, config, folder):
            other = root / 'models/other'
            fixture.shards(other, 6, prefix='DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS')
            ui = ScriptedUI(['Add', str(other), DEFAULT, 'Quit'])
            with patch.object(T, 'running_service', return_value=None):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertEqual(ui.checked, [None, None])                  # both answers were acceptable
            self.assertEqual(ui.did('text')[0][1], str(root / 'models') + '/')   # the folder field starts beside model_dir
            self.assertEqual(ui.did('text')[1][1:], ('ud-iq2_xxs', 'ud-iq2_xxs'))
            self.assertEqual(yaml.safe_load(config.read_text())['models'],
                             {'ud': 'models/ud', 'ud-iq2_xxs': str(other)})
            self.assertIn('ud-iq2_xxs added', ui.did('ok')[0][0])
            names, states, default, _ = ui.did('choose')[1]
            self.assertEqual((names[default], states[default]), ('ud-iq2_xxs', 'first run: pack and calibration'))
            # what the questions refuse, each said while the question stays
            third = root / 'models/third'
            fixture.shards(third, 6, prefix='DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL')
            ui = ScriptedUI(['Add', '', str(root / 'absent'), str(folder), str(other), str(third),
                             'Bad Name', 'base', 'ud', None, 'Quit'])
            with patch.object(T, 'running_service', return_value=None):
                self.assertEqual(T.flow(ui, config), 0)
            self.assertIn('type the folder', ui.checked[0])
            self.assertIn('is not a folder', ui.checked[1])
            self.assertEqual(ui.checked[2:5], ['that folder is the model ud already',
                                               'that folder is the model ud-iq2_xxs already', None])
            self.assertIn('lowercase letters', ui.checked[5])
            self.assertIn('not a built-in model', ui.checked[6])
            self.assertEqual(ui.checked[7], 'ud is a model already')
            self.assertEqual(ui.did('text')[-2][1], 'ud-q2_k_xl')       # the name it proposed
            self.assertEqual(len(yaml.safe_load(config.read_text())['models']), 2)   # given up: nothing added

    def test_a_model_that_cannot_start_says_why_and_the_picker_stays(self):
        with checkout() as (root, config, folder):
            ui = ScriptedUI(['base', 'Back', 'Quit'])
            with patch.object(T, 'running_service', return_value=None):
                self.assertEqual(T.flow(ui, config), 0)
            asked = [q for q, _ in ui.did('ask')]
            self.assertIn('base cannot be started: missing: ', asked[0])
            self.assertNotIn('small', ui.did('choose')[0][0])
            self.assertEqual(ui.did('run'), [])

    def test_a_mantic_that_runs_already_is_watched_without_a_picker(self):
        with checkout() as (root, config, folder):
            running = dict(load(config, model='ud', port=18099), api_key='secret,second')
            (root / 'runtime/effective-config.json').write_text(json.dumps(running))
            ui = ScriptedUI(['Quit'])                                   # it ends by itself: pick again, or quit
            with patch.object(T, 'running_service', return_value='ud'):
                self.assertEqual(T.flow(ui, config), 1)
            self.assertEqual(ui.did('step'), [])
            info = ui.did('serve')[0][1]
            self.assertEqual((info['model'], info['api'], info['key']), ('ud', 'http://127.0.0.1:18099/v1', 'secret'))
            self.assertIn('Mantic stopped', ui.did('ask')[0][0])

    def test_the_running_service_is_the_container_named_mantic(self):
        listing = json.dumps([{'Names': ['mantic'], 'Labels': {'local.ds41.checkpoint': 'ud-iq1_m'}}])
        for out, code, expected in ((listing, 0, 'ud-iq1_m'), ('[]', 0, None), ('', 125, None),
                                    (json.dumps([{'Names': ['mantic'], 'Labels': None}]), 0, 'base')):
            with patch('cli.tui.subprocess.run', return_value=subprocess.CompletedProcess([], code, out, '')) as run:
                self.assertEqual(T.running_service(), expected)
            self.assertEqual(run.call_args.args[0][:4], ['podman', 'ps', '--filter', 'name=^mantic$'])
        with patch('cli.tui.subprocess.run', side_effect=OSError('no podman')):
            self.assertIsNone(T.running_service())

    def test_the_rows_of_the_picker(self):
        with checkout(with_pack=False) as (root, config, folder):
            rows = {row['name']: row for row in T.model_rows(config)}
            self.assertEqual(list(rows), ['base', 'ud'])
            self.assertEqual([T.state_text(r) for r in rows.values()],
                             ['cannot start', 'first run: pack and calibration'])
            self.assertEqual(rows['ud']['quant'], 'UD-IQ1_M')
            self.assertEqual(rows['ud']['bytes'], sum(p.stat().st_size for p in folder.glob('*.gguf')))
            label, state, about = T.row_option(rows['ud'])
            self.assertEqual(label.split(), ['ud', 'UD-IQ1_M', '0', 'GB'])
            self.assertIn(str(folder), about)
            self.assertIn('its pack is built', about)
            # A folder with an incomplete download stays visible.
            for p in folder.glob('*.gguf'):
                p.unlink()
            self.assertIn('no <name>-00001-of-0000N.gguf shard set', T.model_rows(config)[1]['blocked'])

    def test_what_the_screen_shows_of_a_service(self):
        with checkout() as (root, config, folder):
            info = T.service_info(dict(load(config, model='ud'), host='0.0.0.0', port=9000, api_key=''))
            self.assertEqual((info['api'], info['key'], info['context'], info['gpus']),
                             ('http://127.0.0.1:9000/v1', '', 262144, [0]))
        self.assertIsNone(T.service_info({'host': '127.0.0.1', 'port': 1, 'model_dir': '/absent', 'model': 'x',
                                          'base_model_dir': '/absent'})['quant'])

    def test_a_containers_command_is_said_without_its_mounts(self):
        ui = ScriptedUI([])
        cmd = ['podman', 'run', '--rm', '--name', 'mantic-calibrate', '-v', '/a:/a:ro', '--device', '/dev/kfd',
               'image', '-c', 'script', '--', 'python', '-m', 'tools.bench_ds41_prefill', '--cases', 'agent4096']
        self.assertEqual(T.command(ui, cmd), 0)
        self.assertEqual(ui.did('say'), [('  > podman run --name mantic-calibrate ... -- python -m '
                                          'tools.bench_ds41_prefill --cases agent4096',)])
        self.assertEqual(ui.did('run'), [(cmd,)])                       # (what runs is the whole of it)
        T.command(ui, ['python', '-m', 'tools.prepare_assets', '--model', 'ud'])
        self.assertEqual(ui.did('say')[1], ('  > python -m tools.prepare_assets --model ud',))

    def test_what_a_command_is_called_on_the_card(self):
        self.assertEqual(describe(['python', '-m', 'tools.prepare_assets', '--model', 'ud']), 'Building the pack')
        self.assertEqual(describe(['podman', 'run', 'x', 'python', '-m', 'tools.bench_ds41_prefill']), 'Measuring the prefill')
        self.assertEqual(describe(['python', '-m', 'cli.main', 'serve', '--detach']), 'Starting Mantic')
        self.assertEqual(describe(['podman', 'logs', '--follow', 'mantic']), 'Running podman')

    def test_a_typed_folder_is_completed(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('models/UD-IQ1_M', 'models/UD-IQ2_XXS', 'models/.cache', 'other'):
                (Path(d) / name).mkdir(parents=True)
            (Path(d) / 'models/UD-file').write_text('')
            self.assertEqual(complete_folder(f'{d}/mod'), f'{d}/models/')
            self.assertEqual(complete_folder(f'{d}/models/'), f'{d}/models/UD-IQ1_M/')   # (hidden folders: not offered)
            self.assertEqual(complete_folder(f'{d}/models/UD-IQ2'), f'{d}/models/UD-IQ2_XXS/')
            self.assertEqual(complete_folder(f'{d}/models/.c'), f'{d}/models/.cache/')
            self.assertIsNone(complete_folder(f'{d}/models/UD-f'))      # a file is not a folder
            self.assertIsNone(complete_folder(f'{d}/nothing/'))
            self.assertIsNone(complete_folder(''))


class Containers(unittest.TestCase):
    def test_a_stopped_service_is_waited_for_until_its_container_is_gone(self):
        answers = iter([0, 0, 1])                                   # exists, exists, gone
        with patch('cli.tui.subprocess.run',
                   side_effect=lambda *a, **k: subprocess.CompletedProcess(a, next(answers))) as run, \
             patch('cli.tui.time.sleep'):
            self.assertTrue(T.service_gone())
        self.assertEqual(run.call_count, 3)
        self.assertEqual(run.call_args.args[0], ['podman', 'container', 'exists', 'mantic'])
        with patch('cli.tui.subprocess.run', return_value=subprocess.CompletedProcess([], 0)), patch('cli.tui.time.sleep'):
            self.assertFalse(T.service_gone(seconds=0))

    def test_a_stop_gives_the_service_a_minute(self):
        with patch('cli.tui.subprocess.run') as run:
            T.stop_service()
        self.assertEqual(run.call_args.args[0], ['podman', 'stop', '--time', '60', 'mantic'])


METRICS = {
    'engine': {'model': 'ds41', 'max_context': 524288, 'engine_kind': 'glm-fast', 'experts': 15360, 'vram_slots': 1326,
               'ram_gb': '97.6'},
    'live': {'state': 'generating', 'tok_s': 58.4, 'generated': 812, 'max_tokens': 4096, 'elapsed_s': 21.3,
             'prompt_tokens': 48211, 'prefill_tok_s_mean': 1820.0, 'in_flight': 1, 'capacity': 4,
             'phase': 'answering', 'queued': 2},
    'tiers': {'now': {'ms_tok': 17.1, 'vram_hit': 0.4747, 'disk': 0.42, 'promo': 0.45, 'vram_used': 1204,
                      'ram_used': 12434, 'ram_gb': 97.6, 'vram_gb': 11.9, 'lane': 148.1, 'spec_acc': 310,
                      'spec_offered': 520, 'time': 0.0},
              'history': {'lane': [100, 148.1], 'disk': [0.1, 0.42], 'promo': [None, 0.45]}},
    'requests': [{'time': 1795735684.0, 'duration_s': 31.2, 'finish': 'length', 'api': 'anthropic',
                  'prompt_tokens': 48211, 'reused': 47000, 'output_tokens': 1500, 'prompt_ms': 2100.0,
                  'decode_tok_s': 57.7, 'hit_rate': 0.47, 'prefill_tok_s': None}],
    'totals': {'since': 1795735000.0, 'requests': 42, 'prompt_tokens': 1800000, 'reused': 1650000,
               'output_tokens': 61000, 'prompt_ms': 90000.0, 'decode_ms': 1060000.0},
    'hardware': {'gpu_util': 97, 'gpu_mem_used': 24.1 * 2**30, 'gpu_mem_total': 24 * 2**30, 'gpu_temp': 88,
                 'gpu_power': 341.0, 'gpu_power_limit': 350.0, 'gpu_pcie_gen_max': 4, 'gpu_pcie_width': 4,
                 'gpu_pcie_rx_mb': 1480.0, 'cpu': 41.0, 'cpu_temp': 71.5, 'ram_used': 118 * 2**30,
                 'ram_total': 124 * 2**30, 'disk_read_mb': 220.0, 'disk_write_mb': 0.0,
                 'gpus': [{'index': 0, 'role': 'main', 'name': 'NVIDIA GeForce RTX 3090', 'util': 97,
                           'mem_used': 24.1 * 2**30, 'mem_total': 24 * 2**30, 'temp': 88, 'power': 341.0,
                           'power_limit': 350.0, 'pcie_gen_max': 4, 'pcie_width': 4, 'pcie_rx_mb': 1480.0},
                          # (the Radeon the expert lane computes on, as the server lists it: no number, shared memory)
                          {'index': None, 'role': 'igpu', 'name': 'AMD Radeon (gfx1151)', 'shared_memory': True,
                           'util': 31, 'mem_used': 0.2 * 2**30, 'mem_total': 2**30, 'temp': 37.0, 'power': 15.9,
                           'power_limit': None, 'pcie_gen_max': 4, 'pcie_width': 16, 'pcie_rx_mb': None}]},
    'hardware_static': {'gpu_name': 'NVIDIA GeForce RTX 3090', 'cores': 16, 'threads': 32},
    'history': {'tok_s': [0, 12, 58.4], 'gpu_util': [10, 97]}, 'reload': None}


def text_of(renderable, width=120):
    console = Console(width=width, record=True, file=io.StringIO(), color_system=None)
    console.print(renderable)
    return '\n'.join(' '.join(line.split()) for line in console.export_text().splitlines())   # (columns: one space)


class Boxes(unittest.TestCase):
    def test_the_boxes_show_the_servers_numbers(self):
        now = dict(METRICS, tiers=dict(METRICS['tiers'], now=dict(METRICS['tiers']['now'], time=time.time())))
        speed = text_of(D.speed(now, 70))
        for part in ('decode · writing now', 'prefill 1,820 tok/s', 'Answering · 2 queued', '812 tokens · 21s',
                     '17.1 ms', '47.5%', '49k / 512K', 'Requests 42', 'Calibration – Answering 1 of 4'):
            self.assertIn(part, speed)
        for calibration, said in (({'accepted': True, 'pairs': 4}, 'Calibration 4 type pairs'),
                                  ({'accepted': False, 'reason': 'identity mismatch'}, 'Calibration not used')):
            used = dict(now, engine=dict(now['engine'], prefill_calibration=calibration))
            self.assertIn(said, text_of(D.speed(used, 70)))
        tiers = text_of(D.tiers(now, 70))
        for part in ('VRAM 1,204 experts · 11.9 GB', 'Pinned RAM 12,434 experts · 97.6 GB', 'SSD only 1,722 experts',
                     '148.10/tok', '0.42/tok', '59.6%', '310 of 520 drafted tokens'):
            self.assertIn(part, tiers)
        self.assertEqual(D.tiers_sub(now).plain, 'live · 15,360 routed experts')
        self.assertIn('last reading', D.tiers_sub(METRICS).plain)       # (a reading from long ago)
        gpus = text_of(D.gpus(now))
        for part in ('0 RTX 3090', ' 97%', '24.1 / 24 GB', '341 / 350 W', '88 °C', 'Gen4 x4', '1.4 GB/s',
                     'Radeon (gfx1151) · the expert lane', ' 31%', '0.2 GB of the RAM', '16 W', '37 °C'):
            self.assertIn(part, gpus)
        self.assertNotIn('None', gpus)
        self.assertNotIn('x16', gpus)                                   # (the lane's Radeon has no PCIe link to show)
        self.assertNotIn('mean of', text_of(D.hardware(now, 150), 156))   # one card: the Radeon is not a second
        one = dict(now, hardware={k: v for k, v in now['hardware'].items() if k != 'gpus'})
        self.assertIn('RTX 3090', text_of(D.gpus(one)))                 # (a server that sends its one card's gpu_* only)
        hardware = text_of(D.hardware(now, 150), 156)
        for part in ('1,326 expert slots', '16 cores · 32 threads', '118.0 / 124 GB', '97.6 GB pinned for experts',
                     '220 MB/s', 'to GPU 1.4 GB/s'):
            self.assertIn(part, hardware)
        requests = text_of(D.requests(now, 115))
        for part in ('Max tokens', 'Anthropic', '48,211', '47,000', '577', '57.7', '47.0%', '31.2 s',
                     '42 requests · 150,000 prompt tokens read at 1,667 tok/s (1,650,000 reused) · 61,000 written at 57.5'):
            self.assertIn(part, requests)
        notes = D.banners(now, 3).plain
        self.assertIn('GPU 0 is at 88 °C', notes)
        self.assertIn('The server does not answer', notes)
        self.assertEqual(D.banners(dict(now, hardware={'gpu_temp': 60}), 0).plain, '')

    def test_a_server_that_just_started_has_nothing_to_show_yet(self):
        self.assertIn('waiting for a request', text_of(D.speed({}, 60)))
        self.assertIn('while it writes an answer', text_of(D.tiers({}, 60)))
        self.assertIn('no GPU readings', text_of(D.gpus({})))
        self.assertIn('GPU load', text_of(D.hardware({}, 100)))
        self.assertIn('No requests yet', text_of(D.requests({}, 100)))
        reading = dict(METRICS, live={'state': 'reading', 'prompt_read': 16384, 'prompt_total': 65536})
        self.assertIn('Reading 16,384 / 65,536 prompt tokens', text_of(D.speed(reading, 70)))

    def test_the_load_is_read_from_the_engines_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / 'engine.log'
            log.write_text('an earlier start\nglm fast: CUDA0 tiers warm: 1326 experts (11.9 GB) in 29 s\n')
            watch = LoadWatch(log, [0])                                  # (reads from where the log stood)
            self.assertEqual(watch.fraction(), 0.0)
            self.assertIn('Reading the model', text_of(D.loading(watch, 80)))
            with log.open('a') as f:
                f.write('glm fast: CUDA0 warming the expert tiers 40% (4.8 of 11.9 GB, 11 s)\nhalf a li')
            watch.read()
            self.assertAlmostEqual(watch.fraction(), 4.8 / 11.9)
            shown = text_of(D.loading(watch, 80))
            self.assertIn('4.8 of 11.9 GB of experts warm', shown)
            self.assertIn('Warming the experts on GPU 0', shown)
            with log.open('a') as f:
                f.write('ne\nglm fast: CUDA0 tiers warm: 1326 experts (11.9 GB) in 29 s\n')
            watch.read()
            self.assertEqual(watch.fraction(), 1.0)
            self.assertIn('almost ready', text_of(D.loading(watch, 80)))
            self.assertIsNone(LoadWatch(None, []).fraction())


class Server:
    """GET /metrics and /health as the service answers them."""

    def __enter__(self):
        outer = self
        self.ready = False

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                metrics = self.path.startswith('/metrics')
                body = json.dumps(METRICS if metrics else {'status': 'ok' if outer.ready else 'loading'}).encode()
                self.send_response(200 if metrics or outer.ready else 503)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.base = f'http://127.0.0.1:{self.httpd.server_address[1]}'
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class Screen(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import asyncio
        asyncio.get_running_loop().slow_callback_duration = 10   # (the test loop's debug notes: not about the screen)

    async def until(self, pilot, condition, what, seconds=15):
        for _ in range(int(seconds / 0.05)):
            if condition():
                return
            await pilot.pause(0.05)
        self.fail(f'the screen never got to: {what}')

    def app(self, body):
        self.bridge = Bridge(None)
        self.addCleanup(self.bridge.log.close)
        return T.ManticApp(self.bridge, body, '0.0.0', None)

    async def test_download_hotkey_and_progress(self):
        with checkout() as (root, config, _):
            config.write_text('{}')
            app = self.app(lambda ui: T.flow(ui, config))
            with patch.object(T, 'running_service', return_value=None):
                async with app.run_test(size=(80, 24)) as pilot:
                    await self.until(pilot, lambda: 'd' in app.hotkeys, 'download in the picker')
                    self.assertIn('Download', str(app.query_one('#main').border_subtitle))
                    await pilot.press('d')
                    await self.until(pilot, lambda: 'b' in app.hotkeys, 'the download catalog')
                    self.assertEqual(len(app.abouts), len(T.restore_assets.catalog()['models']) + 1)
                    await pilot.press('b')
                    await self.until(pilot, lambda: 'd' in app.hotkeys, 'the picker again')
                    app.ev_status('Downloading 2/9 2500000000/10000000000 bytes')
                    self.assertEqual(app.doing, 'Downloading file 2/9')
                    self.assertEqual(app.bar, (0.25, '2.50 of 10.00 GB'))
                    app.ev_out('Verifying 2/9 10000000000/10000000000 bytes')
                    self.assertEqual(app.doing, 'Verifying file 2/9')
                    self.assertEqual(app.bar[0], 1)
                    await pilot.press('q')
                    await self.until(pilot, lambda: app.return_value is not None, 'quit')

    async def test_questions_are_answered_with_keys(self):
        got = []

        def body(ui):
            ui.step(1, 'Model')
            options = [('base', 'ready', '/models/base'), ('ud', 'first run: pack', '/models/ud'),
                       ('Add a model folder ...', None, ''), ('Quit', None, '')]
            got.append(ui.choose('Which model?', ['Enter starts it.'], options, 0, keys={'a': 2, 'q': 3}))
            got.append(ui.text('Add a model folder', 'The folder.', '/tmp/', lambda v: None if v == '/tmp/x' else 'no shards', True))
            got.append(ui.text('Its name', 'A name.', 'ud-2'))
            got.append(ui.choose('Which model?', [], options, 0, keys={'a': 2, 'q': 3}))
            got.append(ui.ask('ud cannot be started: its folder is missing', ['Back'], 'Back'))
            got.append(ui.choose('Which model?', [], options, 0, keys={'a': 2, 'q': 3}))
            return 7
        app = self.app(body)
        async with app.run_test(size=(140, 50)) as pilot:
            await self.until(pilot, lambda: app.pending is not None, 'the picker')
            self.assertIn('Add a model', str(app.query_one('#main').border_subtitle))
            await pilot.press('a')                                      # the key of "Add a model folder ..."
            await self.until(pilot, lambda: isinstance(app.screen, EntryScreen), 'the folder question')
            await pilot.press('y', 'enter')                             # "/tmp/y": refused, and said
            await pilot.pause(0.2)
            self.assertEqual(str(app.screen.query_one('#problem').render()), 'no shards')
            await pilot.press('backspace', 'x', 'enter')
            await self.until(pilot, lambda: len(got) == 2, 'the folder answered')
            await self.until(pilot, lambda: isinstance(app.screen, EntryScreen), 'the name question')
            await pilot.press('escape')                                 # given up
            await self.until(pilot, lambda: len(got) == 3 and app.pending is not None, 'the picker again')
            await pilot.press('down', 'enter')                          # the second row, with the arrows
            await self.until(pilot, lambda: len(got) == 4 and app.pending is not None, 'why it cannot start')
            await pilot.press('enter')
            await self.until(pilot, lambda: len(got) == 5 and app.pending is not None, 'the picker a third time')
            await pilot.press('1')                                      # a row's number
            await self.until(pilot, lambda: app.return_value is not None, 'the end of the flow')
        self.assertEqual(got, [2, '/tmp/x', None, 1, 'Back', 0])
        self.assertEqual(app.return_value, ('done', 7))

    async def test_a_setup_shows_its_steps_and_a_failure_until_it_is_read(self):
        script = ("print('deepseek41: packing')\nprint('hashing the model files: 70.0 of 140.0 GB', flush=True)\n"
                  "import time; time.sleep(30)")

        def body(ui):
            ui.step(2, 'Pack')
            ui.say('Building the pack of ud ...')
            code = ui.run([sys.executable, '-u', '-c', script]).returncode
            ui.fail(f'The pack of ud could not be built (exit code {code})', 'the output above says why')
        app = self.app(body)
        async with app.run_test(size=(140, 50)) as pilot:
            await self.until(pilot, lambda: app.bar is not None, 'the progress bar')
            self.assertEqual((app.doing, app.bar), ('Building the pack of ud', (0.5, '70 of 140 GB hashed')))
            await pilot.pause(0.3)
            self.assertIn('Progress:', app.query_one('#card').plain)
            self.assertIn(' 50%', app.query_one('#card').plain)
            self.bridge.proc.kill()                                     # the command ends badly
            await self.until(pilot, lambda: app.pending is not None and app.pending[2] == 'fail', 'the failure')
            self.assertEqual(app.state[2], 'fail')
            await pilot.press('enter')                                  # read: Exit
            await self.until(pilot, lambda: app.return_value is not None, 'the end')
        self.assertEqual(app.return_value[0], 'fail')
        self.assertEqual(app.return_value[1], ('The pack of ud could not be built (exit code -9)', 'the output above says why'))
        self.assertIn('  [ok]', '\n'.join(['  [ok] x'] + self.bridge.summary(True)))
        self.assertIn('hashing the model files: 70.0 of 140.0 GB', self.bridge.summary(True))

    async def test_a_setup_is_stopped_with_ctrl_c_after_a_question(self):
        def body(ui):
            ui.step(3, 'Calibration')
            ui.run([sys.executable, '-c', 'import time; time.sleep(60)'])
        app = self.app(body)
        async with app.run_test(size=(140, 50)) as pilot:
            await self.until(pilot, lambda: self.bridge.proc is not None, 'the command')
            await pilot.press('ctrl+c')
            await self.until(pilot, lambda: isinstance(app.screen, StopScreen), 'the stop question')
            await pilot.press('enter')                                  # "Keep going"
            await pilot.pause(0.2)
            self.assertIsNone(app.return_value)
            await pilot.press('ctrl+c', 'ctrl+c')                       # twice: yes
            await self.until(pilot, lambda: app.return_value is not None, 'the stop')
        self.assertEqual(app.return_value, ('stopped', None))
        self.assertTrue(self.bridge.stopped.is_set())
        self.bridge.finish(10)
        self.assertEqual(self.bridge.interrupted.returncode, -2)        # the command got Ctrl+C's signal

    async def test_the_dashboard_follows_the_service_until_it_is_stopped_or_left(self):
        follow = [sys.executable, '-u', '-c', "import sys, time\nprint('[mantic] engine: loading', flush=True)\n"
                  "sys.stdin.close()\nwhile not __import__('os').path.exists(sys.argv[1]): time.sleep(0.05)\n"
                  "print('ready: http://127.0.0.1/v1  (OpenAI)', flush=True)\n"
                  "print('[mantic] done: 812 tokens in 14 s (58.0 tok/s) ', flush=True)\ntime.sleep(60)"]
        with Server() as server, tempfile.TemporaryDirectory() as d:
            info = {'model': 'ud', 'quant': 'UD-IQ1_M', 'context': 524288, 'api': server.base + '/v1',
                    'metrics': server.base + '/metrics', 'key': '', 'log': None, 'gpus': [0], 'vram': {0: 24}}
            rounds = []

            def body(ui):
                for _ in range(2):
                    ui.step(4, 'Start')
                    ui.serve([*follow, str(Path(d) / 'ready')], info)
                    rounds.append(ui.stop_asked.is_set())
                    ui.stop_asked.clear()
                    ui.again()
                    Path(d, 'ready').unlink(missing_ok=True)
                return 0
            app = self.app(body)

            def stop(name='mantic'):
                self.bridge.proc.terminate()                            # the container ends: so does its log
            with patch.object(T, 'stop_service', stop):
                async with app.run_test(size=(150, 60)) as pilot:
                    await self.until(pilot, lambda: app.serving is not None, 'the service')
                    await pilot.pause(1.2)
                    self.assertEqual(app.serving['state'], 'Loading the model')
                    self.assertTrue(app.query_one('#dash-load').display)   # no numbers before it is ready
                    self.assertFalse(app.query_one('#dash-row').display)
                    Path(d, 'ready').write_text('')
                    server.ready = True
                    await self.until(pilot, lambda: app.serving['state'] == 'ready', 'ready')
                    await self.until(pilot, lambda: app.serving['speed'] is not None, 'the last answer')
                    self.assertEqual(app.serving['speed'], '812 tokens at 58.0 tok/s')
                    dash = app.query_one(D.Dashboard)
                    await self.until(pilot, lambda: dash.drawn is not None, 'the numbers')
                    self.assertTrue(app.query_one('#dash-row').display)
                    self.assertIn('Ready', app.query_one('#dash-card').plain)
                    self.assertIn('Stop Mantic', str(app.query_one('#main').border_subtitle))
                    await pilot.press('tab')                            # the server's output
                    await pilot.pause(0.3)
                    self.assertEqual(app.view, T.LOG)
                    self.assertIn('ready: http://127.0.0.1/v1  (OpenAI)', list(app.served))
                    await pilot.press('escape')
                    self.assertIsNone(app.view)
                    await pilot.press('s')                              # stop it: asked first
                    await self.until(pilot, lambda: isinstance(app.screen, StopScreen), 'the stop question')
                    await pilot.press('escape')
                    await pilot.pause(0.2)
                    self.assertFalse(app.stopping)
                    server.ready = False                                # (the next one loads from the start)
                    await pilot.press('s', 'down', 'enter')             # "Stop Mantic"
                    await self.until(pilot, lambda: len(rounds) == 1, 'the stop')
                    self.assertEqual(rounds, [True])
                    # the picker's screen again, then a second service: left running with q
                    await self.until(pilot, lambda: app.serving is not None and not app.stopping, 'the second service')
                    self.assertEqual(app.serving['state'], 'Loading the model')
                    await pilot.pause(0.3)
                    await pilot.press('q')
                    await self.until(pilot, lambda: app.return_value is not None, 'the screen closed')
            self.assertEqual(app.return_value, ('left', None))
            self.bridge.finish(10)

    async def test_a_mantic_that_ran_already_is_ready_by_its_health(self):
        with Server() as server:
            server.ready = True
            info = {'model': 'base', 'quant': None, 'context': 262144, 'api': server.base + '/v1',
                    'metrics': server.base + '/metrics', 'key': 'k', 'log': None, 'gpus': [0]}

            def body(ui):   # (its "ready:" line was printed long before the screen opened)
                ui.serve([sys.executable, '-c', 'import time; time.sleep(60)'], info)
            app = self.app(body)
            with patch.object(T, 'PROBE_S', 0.2):
                async with app.run_test(size=(120, 40)) as pilot:
                    await self.until(pilot, lambda: app.serving is not None and app.serving['state'] == 'ready', 'ready')
                    await pilot.press('q')
                    await self.until(pilot, lambda: app.return_value is not None, 'the screen closed')
            self.bridge.finish(10)


if __name__ == '__main__':
    unittest.main()
