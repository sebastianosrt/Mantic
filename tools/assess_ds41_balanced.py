"""Assess matched 512K performance cohorts; screens never authorize deployment.

Each --baseline/--candidate directory is bench_ds41_prefill output. Families
are derived from measured reuse: fresh, cached suffix, and one-token reuse
(decode dominated). Confirmation uses new processes in reverse cohort order.
Numerical and lifecycle qualification are deliberately separate.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from tools.assess_ds41_speed import DIAGNOSTICS, CONTROLS
from tools.calibrate_ds41_prefill import identity_id, kernel_contract
from tools.bench_ds41_prefill import context_from_args, ids_hash
from tools.compare_ds41_prefill import digest, integer, number


# Include retired knobs so archived experiments remain assessable.
EXPERIMENTS = CONTROLS | {
    'MANTIC_DS41_EXPERT_POLICY', 'MANTIC_NATIVE_F16_ROWS', 'MANTIC_NATIVE_F16_TILE',
    'MANTIC_DS41_DEMOTE_FREQUENCY',
    'MANTIC_DS41_DENSE_CACHE_MB',
    'MANTIC_DS41_COMPACT_TILE', 'MANTIC_DS41_REFINE_TILE',
    'MANTIC_DS41_INDEX_MMA_TILE', 'MANTIC_DS41_REFINE_SELECT',
    'MANTIC_DS41_CACHED_PREFILL_MIN', 'MANTIC_STREAM_FETCH', 'MANTIC_READ_CHUNKS',
    'MANTIC_DS4_DSPARK_K', 'MANTIC_NO_REUSE',
}
METRICS = ('wall_s', 'ttft_s', 'prefill_ms', 'decode_tps')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(folder, screen):
    raw = (Path(folder) / 'result.json').read_bytes()
    d = json.loads(raw)
    require(d.get('passed') is True and d.get('engine_exit_code') == 0 and
            not d.get('forced_cleanup') and not d.get('error'), 'incomplete benchmark')
    require(d['context'] == context_from_args(d['config']['args']) == 524288 and
            d['ready'].split()[:2] == ['READY', '524288'], '512K capacity required')
    require(d['binary_sha256'] == d['binary_sha256_after'], 'binary changed during run')
    require(d.get('host_settings_stable') is True and d.get('host_settings'), 'unstable host')
    require(d['finished_at'] > d['started_at'], 'invalid process interval')
    require(d['warmups'] >= 1 and d['repetitions'] >= (3 if screen else 5), 'insufficient repetitions')
    env = dict(d['config'].get('env', {}), **d['environment_overrides'])
    require(not DIAGNOSTICS.intersection(env), 'instrumented benchmark')
    if not screen:
        require(d.get('calibration_identity'), 'missing runtime identity')
        identity = d['calibration_identity']
        identity_id(identity)
        exe = Path(d['config']['exe'])
        library = Path(env.get('MANTIC_IGPU_LIB', exe.parent / 'libmantic_igpu.so'))
        if not library.is_absolute():
            library = Path(d['config'].get('cwd', exe.parent)) / library
        require(d['binary_sha256'].get(str(exe)) == identity['engine_sha256'] and
                d['binary_sha256'].get(str(library)) == identity['hip_sha256'] and
                kernel_contract(env) == identity['kernel_contract'], 'runtime identity disagrees with run')
    cases = defaultdict(list)
    repetitions = defaultdict(list)
    digest(d['prompt_manifest_sha256'])
    for value in d['binary_sha256'].values():
        digest(value)
    for row in d['runs']:
        rep = integer(row['repetition'], 'repetition')
        require(type(row['warmup']) is bool and row['warmup'] == (rep < d['warmups']), 'invalid warmup')
        repetitions[row['name']].append(rep)
        require(row['output_tokens'] == row['requested_output_tokens'] and row['finish'] == 'length',
                'incomplete output budget')
        require(row['output_tokens'] >= (64 if screen else 512), 'response too short')
        for field in ('output_tokens', 'requested_output_tokens', 'prompt_tokens', 'processed_tokens', 'cached_tokens'):
            integer(row[field], field)
        require(row['prompt_tokens'] + row['output_tokens'] + 8 <= 524288, 'capacity exceeded')
        require(len(row['output_ids']) == row['output_tokens'] and
                all(type(x) is int and 0 <= x < 129280 for x in row['output_ids']) and
                digest(row['output_sha256']) == ids_hash(row['output_ids']), 'output identity mismatch')
        digest(row['prompt_ids_sha256'])
        require(row['ttft_s'] <= row['wall_s'], 'TTFT exceeds response time')
        require(row['processed_tokens'] + row['cached_tokens'] == row['prompt_tokens'], 'invalid reuse counts')
        require(set(row['sampling']) == {'temperature', 'top_p', 'top_k', 'seed', 'spec'}, 'incomplete sampling')
        family = 'fresh' if not row['cached_tokens'] else 'decode' if row['processed_tokens'] == 1 else 'cached'
        key = family, row['name']
        for metric in METRICS:
            value = row.get(metric)
            require(type(value) in (int, float) and math.isfinite(value) and value > 0, 'invalid metric: ' + metric)
        if not row['warmup']:
            cases[key].append(row)
    require(cases, 'no measured cases')
    for seen in repetitions.values():
        require(sorted(seen) == list(range(d['warmups'] + d['repetitions'])), 'incomplete or duplicate repetitions')
    for rows in cases.values():
        require(len(rows) >= (3 if screen else 5), 'incomplete case')
        require(len({signature(r) for r in rows}) == 1, 'case inputs changed')
    return d, cases, hashlib.sha256(raw).hexdigest()


def signature(row):
    return json.dumps({k: row[k] for k in ('prompt_ids_sha256', 'prompt_tokens', 'cached_tokens',
                                         'output_tokens', 'sampling', 'workload')}, sort_keys=True)


def assess(baseline, candidate, screen=False, *, retention=False):
    cohorts, intervals, hashes, hosts, contracts, identities = {}, [], [], set(), set(), {}
    schedules = {}
    runtimes = set()
    for label, folders in [('baseline', baseline), ('candidate', candidate)]:
        merged, cohort_ids, groups = {}, set(), []
        for folder in folders:
            d, cases, digest = load(folder, screen)
            require(not merged.keys() & cases.keys(), 'duplicate case in cohort')
            merged.update(cases)
            intervals.append((d['started_at'], d['finished_at'], label))
            hashes.append(digest)
            # Earlier requests train the scheduler and populate expert tiers.
            # Equal per-case IDs/cache counts cannot establish equal histories
            # when cases, warmups or repetitions are grouped differently.
            groups.append(json.dumps([d.get('scenario', 'legacy'), d.get('reuse'),
                                      d.get('trajectory_reset_ids'), d['warmups'], d['repetitions'],
                                      [(r['name'], r['repetition'], r['warmup']) for r in d['runs']]]))
            hosts.add(json.dumps(d['host_settings'], sort_keys=True))
            env = dict(d['config'].get('env', {}), **d['environment_overrides'])
            contracts.add(json.dumps({'args': d['config']['args'],
                                      'env': {k: v for k, v in env.items() if k not in EXPERIMENTS}}, sort_keys=True))
            cohort_ids.add(json.dumps({'binary': d['binary_sha256'],
                                      'env': {k: v for k, v in env.items() if k != 'MANTIC_NO_REUSE'},
                                      'runtime': d.get('calibration_identity')}, sort_keys=True))
            if not screen:
                runtimes.add(json.dumps({k: v for k, v in d['calibration_identity'].items()
                                        if k not in ('engine_sha256', 'hip_sha256', 'kernel_contract')}, sort_keys=True))
        require(len(cohort_ids) == 1, 'cohort binary identity changed')
        identities[label] = next(iter(cohort_ids))
        cohorts[label] = merged
        schedules[label] = sorted(groups)
    require(len(hashes) == len(set(hashes)), 'reused benchmark process')
    require(len(hosts) == len(contracts) == 1, 'host/model arguments differ')
    require(screen or len(runtimes) == 1, 'runtime/model identity differs')
    ordered = sorted(intervals)
    require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])), 'overlapping processes')
    require(cohorts['baseline'].keys() == cohorts['candidate'].keys(), 'case matrix differs')
    require(schedules['baseline'] == schedules['candidate'], 'request schedules or process grouping differ')
    families, report, regressions = defaultdict(list), {}, []
    for key, base in cohorts['baseline'].items():
        cand = cohorts['candidate'][key]
        require(signature(base[0]) == signature(cand[0]), 'unmatched input or sampling')
        ratios = {}
        for metric in METRICS:
            a, b = (statistics.median(r[metric] for r in rows) for rows in (base, cand))
            ratio = a / b if metric == 'decode_tps' else b / a
            ratios[metric] = ratio
            if ratio > 1.02:
                regressions.append((key, metric))
        families[key[0]].append(math.log(ratios['wall_s']))
        report['/'.join(key)] = {'latency_ratios': ratios, 'fixture': signature(base[0]),
                                'medians': {label: {m: statistics.median(r[m] for r in rows) for m in METRICS}
                                            for label, rows in [('baseline', base), ('candidate', cand)]},
                                'output_hashes': {label: dict(Counter(r['output_sha256'] for r in rows))
                                                  for label, rows in [('baseline', base), ('candidate', cand)]}}
    require(families, 'empty matrix')
    if not screen:
        require(set(families) == {'fresh', 'cached', 'decode'}, 'all three workload families required')
        fresh = {(rows[0]['prompt_tokens'], rows[0]['workload']) for (f, _), rows in cohorts['baseline'].items() if f == 'fresh'}
        require({(n, w) for n in (512, 4096, 16384, 32768, 131072, 262144, 523768)
                 for w in ('code', 'prose')} <= fresh, 'incomplete fresh-context matrix')
        cached = {(rows[0]['cached_tokens'], rows[0]['processed_tokens'], rows[0]['workload'])
                  for (f, _), rows in cohorts['baseline'].items() if f == 'cached'}
        require({(n, suffix, w) for n in (32768, 131072, 262144) for suffix in (128, 512, 4096)
                 for w in ('code', 'prose')} <= cached, 'incomplete cached matrix')
        decode = {(rows[0]['prompt_tokens'], rows[0]['workload'])
                  for (f, _), rows in cohorts['baseline'].items() if f == 'decode'}
        require({(n, w) for n in (32768, 131072, 262144) for w in ('code', 'prose')} <= decode,
                'incomplete sustained-decode matrix')
    ratio = math.exp(statistics.mean(statistics.mean(v) for v in families.values()))
    # Retention allows a gain smaller than 5%, but neutrality alone cannot pass.
    # Identity, repetition, matrix, confirmation, drift and qualification guards
    # remain unchanged, including the 2% per-metric regression margin.
    maximum_ratio = 1.0 if retention else .95
    improved = ratio < maximum_ratio if retention else ratio <= maximum_ratio
    return {'schema': 1, 'screen': screen, 'passed': improved and not regressions,
            'acceptance': 'any_gain' if retention else 'five_percent_gain',
            'maximum_latency_ratio': maximum_ratio,
            'deployment_qualified': False, 'confirmation_required': not screen,
            'latency_ratio': ratio, 'cases': report, 'regressions': regressions,
            'input_sha256': hashes, 'intervals': ordered, 'identities': identities,
            'request_schedules': schedules['baseline'],
            'host': next(iter(hosts)), 'contract': next(iter(contracts)),
            'scope': 'Performance only; numerical, coding and lifecycle qualification remain separate.'}


def confirm(a, b):
    require(not a['screen'] and not b['screen'], 'screens cannot qualify performance')
    require(not set(a['input_sha256']) & set(b['input_sha256']), 'confirmation reuses processes')
    require([x[2] for x in a['intervals']] == list(reversed([x[2] for x in b['intervals']])),
            'confirmation must reverse process order')
    intervals = sorted(a['intervals'] + b['intervals'])
    require(all(x[1] <= y[0] for x, y in zip(intervals, intervals[1:])), 'confirmation processes overlap')
    for field in ('identities', 'host', 'contract', 'acceptance', 'maximum_latency_ratio', 'request_schedules'):
        require(a[field] == b[field], 'confirmation changed ' + field)
    require({k: v['fixture'] for k, v in a['cases'].items()} ==
            {k: v['fixture'] for k, v in b['cases'].items()}, 'confirmation matrix differs')
    repeated = sorted(set((tuple(k), m) for k, m in a['regressions']) &
                      set((tuple(k), m) for k, m in b['regressions']))
    drift = []
    for name in a['cases']:
        for side in ('baseline', 'candidate'):
            for metric in METRICS:
                x, y = (r['cases'][name]['medians'][side][metric] for r in (a, b))
                if max(x, y) / min(x, y) > 1.05:
                    drift.append((name, side, metric))
    maximum_ratio = a['maximum_latency_ratio']
    improved = all(r['latency_ratio'] < maximum_ratio if a['acceptance'] == 'any_gain' else
                   r['latency_ratio'] <= maximum_ratio for r in (a, b))
    return {'performance_passed': improved and not repeated and not drift,
            'acceptance': a['acceptance'], 'maximum_latency_ratio': maximum_ratio,
            'aa_drift': drift,
            'repeatable_regressions': repeated, 'initial': a, 'confirmation': b,
            'deployment_qualified': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('baseline', 'candidate', 'confirmation-baseline', 'confirmation-candidate'):
        p.add_argument('--' + name, action='append', type=Path, required=name in ('baseline', 'candidate'))
    p.add_argument('--screen', action='store_true')
    p.add_argument('--retention', action='store_true',
                   help='require a positive gain of any size, retaining all regression and qualification guards')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    require(bool(args.confirmation_baseline) == bool(args.confirmation_candidate), 'incomplete confirmation')
    result = assess(args.baseline, args.candidate, args.screen, retention=args.retention)
    if args.confirmation_baseline:
        result = confirm(result, assess(args.confirmation_baseline, args.confirmation_candidate,
                                        retention=args.retention))
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('passed', 'performance_passed', 'latency_ratio') if k in result}))


if __name__ == '__main__':
    main()
