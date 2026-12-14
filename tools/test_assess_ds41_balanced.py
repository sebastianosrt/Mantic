import copy
import json
from pathlib import Path
import tempfile
import unittest
from tools.assess_ds41_balanced import assess, confirm
from tools.bench_ds41_prefill import ids_hash
from tools.calibrate_ds41_prefill import kernel_contract
from tools.check_ds41_prefix_reuse import runtime_chunk


class BalancedAssessment(unittest.TestCase):
    def fixture(self, start, cost):
        row = dict(name='code4k', workload='code', warmup=False, prompt_tokens=4096,
                   cached_tokens=0, processed_tokens=4096, output_tokens=64,
                   requested_output_tokens=64, finish='length', prompt_ids_sha256='a' * 64,
                   output_ids=list(range(64)), output_sha256=ids_hash(list(range(64))),
                   sampling={'temperature': 0, 'top_p': 1, 'top_k': 0, 'seed': 1017, 'spec': 1},
                   wall_s=cost, ttft_s=cost / 2, prefill_ms=cost * 500, decode_tps=100 / cost)
        return dict(passed=True, engine_exit_code=0, context=524288,
                    config={'args': ['--max-context', '524288'], 'env': {}},
                    ready='READY 524288', prompt_manifest_sha256='c' * 64, binary_sha256={'engine': 'b' * 64},
                    binary_sha256_after={'engine': 'b' * 64}, host_settings={'thp': 'madvise'},
                    host_settings_stable=True, started_at=start, finished_at=start+1,
                    warmups=1, repetitions=3, environment_overrides={}, runs=[dict(copy.deepcopy(row), repetition=i, warmup=i == 0) for i in range(4)])

    def compare(self, a, b, screen=True, retention=False):
        with tempfile.TemporaryDirectory() as d:
            folders = [Path(d) / name for name in ('a', 'b')]
            for folder, data in zip(folders, (a, b)):
                folder.mkdir(); (folder / 'result.json').write_text(json.dumps(data))
            return assess([folders[0]], [folders[1]], screen=screen, retention=retention)

    def full_fixture(self, start, cost):
        d = self.fixture(start, cost)
        d['repetitions'] = 5
        d['config']['exe'] = '/engine'
        d['config']['env']['MANTIC_IGPU_LIB'] = '/libmantic_igpu.so'
        d['binary_sha256'] = d['binary_sha256_after'] = {'/engine': 'b' * 64, '/libmantic_igpu.so': 'd' * 64}
        d['calibration_identity'] = dict(engine_sha256='b' * 64, hip_sha256='d' * 64, model_id='e' * 64,
                                        cuda_device='3090', cuda_driver='cuda', hip_device='8060S', hip_driver='rocm',
                                        kernel_contract=kernel_contract(d['config']['env']))
        template = d['runs'][1]
        d['runs'] = []
        cases = [('fresh', n, 0) for n in (512, 4096, 16384, 32768, 131072, 262144, 523768)]
        cases += [('cached', n + suffix, n) for n in (32768, 131072, 262144) for suffix in (128, 512, 4096)]
        cases += [('decode', n, n - 1) for n in (32768, 131072, 262144)]
        for family, n, cached in cases:
            for workload in ('code', 'prose'):
                for rep in range(6):
                    row = copy.deepcopy(template)
                    row.update(name=f'{family}-{n}-{cached}-{workload}', workload=workload,
                               prompt_tokens=n, cached_tokens=cached, processed_tokens=n-cached,
                               repetition=rep, warmup=rep == 0, output_tokens=512, requested_output_tokens=512,
                               output_ids=list(range(512)), output_sha256=ids_hash(list(range(512))))
                    d['runs'].append(row)
        return d

    def test_final_matrix_and_runtime_identity_are_binding(self):
        a, b = self.full_fixture(0, 10), self.full_fixture(2, 9)
        result = self.compare(a, b, screen=False)
        self.assertTrue(result['passed'])
        self.assertFalse(result['deployment_qualified'])
        b['calibration_identity']['model_id'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'runtime/model'):
            self.compare(a, b, screen=False)
        b['calibration_identity'] = dict(a['calibration_identity'], engine_sha256='c' * 64)
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            self.compare(a, b, screen=False)
        b['calibration_identity'] = a['calibration_identity']
        for d in (a, b):
            d['runs'] = [r for r in d['runs'] if not r['name'].startswith('decode-262144')]
        with self.assertRaisesRegex(ValueError, 'sustained-decode'):
            self.compare(a, b, screen=False)

    def test_latency_gate_and_screen_cannot_qualify(self):
        r = self.compare(self.fixture(0, 10), self.fixture(2, 9))
        self.assertTrue(r['passed']); self.assertAlmostEqual(r['latency_ratio'], .9)
        with self.assertRaisesRegex(ValueError, 'screens'):
            confirm(r, r)

    def test_retention_preserves_regression_and_confirmation_guards(self):
        a, b = self.fixture(0, 10), self.fixture(2, 10.1)
        self.assertFalse(self.compare(a, b)['passed'])
        self.assertFalse(self.compare(a, b, retention=True)['passed'])
        self.assertFalse(self.compare(a, self.fixture(2, 10), retention=True)['passed'])
        b = self.fixture(2, 9.99)
        initial = self.compare(a, b, retention=True)
        self.assertTrue(initial['passed'])
        self.assertFalse(initial['deployment_qualified'])
        self.assertFalse(self.compare(a, self.fixture(2, 10.3), retention=True)['passed'])
        reverse = self.compare(self.fixture(6, 10), self.fixture(4, 9.99), retention=True)
        with self.assertRaisesRegex(ValueError, 'screens'):
            confirm(initial, reverse)
        initial['screen'] = reverse['screen'] = False
        self.assertTrue(confirm(initial, reverse)['performance_passed'])
        reverse['latency_ratio'] = 1.0
        self.assertFalse(confirm(initial, reverse)['performance_passed'])
        reverse['acceptance'] = 'five_percent_gain'
        with self.assertRaisesRegex(ValueError, 'acceptance'):
            confirm(initial, reverse)

    def test_rejects_early_stop_and_context_reduction(self):
        for field, value in [('output_tokens', 63), ('finish', 'eos')]:
            b = self.fixture(2, 9); b['runs'][1][field] = value
            with self.assertRaisesRegex(ValueError, 'output budget'):
                self.compare(self.fixture(0, 10), b)
        b = self.fixture(2, 9); b['context'] = 262144
        with self.assertRaisesRegex(ValueError, '512K'):
            self.compare(self.fixture(0, 10), b)

    def test_rejects_overlap_diagnostics_and_model_change(self):
        b = self.fixture(.5, 9)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            self.compare(self.fixture(0, 10), b)
        for key, value, message in [('MANTIC_PREFILL_STATS', 'trace', 'instrumented'),
                                    ('MANTIC_DS41_EXPERT_DETAIL_LAYER', '0', 'instrumented'),
                                    ('MANTIC_DS4_DSPARK_FORCE', '/forced', 'instrumented'),
                                    ('MANTIC_DS41_CACHE_SCORE_TARGETS', '/targets', 'instrumented'),
                                    ('MANTIC_RAM_GB', '120', 'arguments differ')]:
            b = self.fixture(2, 9); b['environment_overrides'][key] = value
            with self.assertRaisesRegex(ValueError, message):
                self.compare(self.fixture(0, 10), b)

    def test_latest_runtime_geometry_is_authoritative(self):
        self.assertEqual(runtime_chunk('glm prefill: CUDA0 chunks of 32768 tokens\n'
                                       'glm prefill: CUDA0 actual pool 38 slots/layer: chunks of 26880 tokens'), 26880)
        with self.assertRaisesRegex(RuntimeError, 'geometry'):
            runtime_chunk('')

    def test_confirmation_rejects_drift_and_repeated_regression(self):
        a = self.compare(self.fixture(0, 10), self.fixture(2, 9))
        b = self.compare(self.fixture(6, 10), self.fixture(4, 9))
        # Exercise confirmation independently of the final matrix validator.
        a['screen'] = b['screen'] = False
        self.assertTrue(confirm(a, b)['performance_passed'])
        b['cases']['fresh/code4k']['medians']['baseline']['wall_s'] *= 1.06
        self.assertFalse(confirm(a, b)['performance_passed'])
        b['cases']['fresh/code4k']['medians']['baseline']['wall_s'] /= 1.06
        a['regressions'] = b['regressions'] = [(('fresh', 'code4k'), 'decode_tps')]
        self.assertFalse(confirm(a, b)['performance_passed'])

    def test_rejects_duplicate_repetitions_and_corrupt_output(self):
        for change, message in [(lambda d: d['runs'][1].update(repetition=2), 'duplicate'),
                                (lambda d: d['runs'][1].update(output_sha256='d' * 64), 'output identity')]:
            b = self.fixture(2, 9)
            change(b)
            with self.assertRaisesRegex(ValueError, message):
                self.compare(self.fixture(0, 10), b)

    def test_request_history_is_part_of_the_comparison(self):
        a, b = self.fixture(0, 10), self.fixture(2, 9)
        b['runs'].reverse()
        with self.assertRaisesRegex(ValueError, 'request schedules'):
            self.compare(a, b)
        b = self.fixture(2, 9)
        b['repetitions'] = 4
        b['runs'].append(dict(b['runs'][-1], repetition=4))
        with self.assertRaisesRegex(ValueError, 'request schedules'):
            self.compare(a, b)
        b = self.fixture(2, 9)
        b['trajectory_reset_ids'] = [0, 1, 2]
        with self.assertRaisesRegex(ValueError, 'request schedules'):
            self.compare(a, b)
        initial = self.compare(a, self.fixture(2, 9))
        reverse = self.compare(self.fixture(6, 10), self.fixture(4, 9))
        initial['screen'] = reverse['screen'] = False
        reverse['request_schedules'] = []
        with self.assertRaisesRegex(ValueError, 'request_schedules'):
            confirm(initial, reverse)


if __name__ == '__main__':
    unittest.main()
