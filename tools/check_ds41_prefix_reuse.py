#!/usr/bin/env python3
"""Qualify V4.1 canonical prefix checkpoints. Acquire the deployment GPU lock externally.

Scores fixed, teacher-forced continuation tokens through GEN's actual cache and
prompt-skip path, including all vocabulary entries. Diagnostic timings include
scoring and MUST NOT be used as throughput measurements.
"""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import time

import numpy as np

try:
    from .check_ds41_lifecycle import Engine, digest, output_comparison, require, context_from_args
except ImportError:
    from check_ds41_lifecycle import Engine, digest, output_comparison, require, context_from_args


def runtime_chunk(log):
    values = re.findall(r"glm prefill: CUDA0 .*?chunks of (\d+) tokens", log)
    require(bool(values) and int(values[-1]) > 0, 'Missing runtime prefill geometry')
    return int(values[-1])


def score_comparison(fresh_path, cached_path, targets, vocabulary=129280):
    require(vocabulary > 0 and len(targets) > 0 and
            all(isinstance(t, (int, np.integer)) and 0 <= t < vocabulary for t in targets),
            'Invalid score targets or vocabulary')
    size = len(targets) * vocabulary * 4
    require(Path(fresh_path).stat().st_size == Path(cached_path).stat().st_size == size,
            'Incomplete or non-finite full-vocabulary score dump')
    kl = np.empty(len(targets), dtype=np.float64)
    nll = np.empty(len(targets), dtype=np.float64)
    same_top1 = np.empty(len(targets), dtype=bool)
    # Keep comparison scratch bounded while the model occupies most host RAM.
    # Streaming also avoids retaining all score-file pages in mapped RSS.
    with open(fresh_path, 'rb') as fresh, open(cached_path, 'rb') as cached:
        for start in range(0, len(targets), 8):
            stop = min(start + 8, len(targets))
            count = (stop - start) * vocabulary
            a = np.fromfile(fresh, dtype='<f4', count=count).astype(np.float64).reshape(-1, vocabulary)
            b = np.fromfile(cached, dtype='<f4', count=count).astype(np.float64).reshape(-1, vocabulary)
            require(a.size == b.size == count and np.isfinite(a).all() and np.isfinite(b).all(),
                    'Incomplete or non-finite full-vocabulary score dump')
            for x in (a, b):
                x -= x.max(axis=1, keepdims=True)
                x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
            kl[start:stop] = np.sum(np.exp(a) * (a - b), axis=1)
            nll[start:stop] = (a - b)[np.arange(stop - start), targets[start:stop]]
            same_top1[start:stop] = a.argmax(1) == b.argmax(1)
    return {'positions': len(targets), 'vocabulary': vocabulary, 'kl': float(kl.mean()),
            'nll_delta': float(nll.mean()), 'first_row_kl': float(kl[0]), 'first_row_nll_delta': float(nll[0]),
            'max_row_kl': float(kl.max()), 'same_top1_fraction': float(same_top1.mean()),
            'per_position_kl': kl.tolist(), 'per_position_nll_delta': nll.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--prompts', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--cases', nargs='+', default=['pp4096', 'pp32768', 'pp65536'])
    parser.add_argument('--placement', choices=['cuda', 'mixed'], default='cuda')
    parser.add_argument('--lifecycle', action='store_true')
    parser.add_argument('--output-tokens', type=int, default=32)
    args = parser.parse_args()
    args.out = args.out.resolve(); args.out.mkdir(parents=True, exist_ok=False)
    args.write_timeout, args.ready_timeout, args.request_timeout = 60, 900, 900
    args.cancel_timeout, args.shutdown_timeout, args.cleanup_timeout = 15, 60, 15
    args.stop_after_tokens, args.spec = 8, 0
    config = json.loads(args.config.read_text())
    capacity = context_from_args(config['args'])
    cases = {c['name']: c['ids'] for c in json.loads(args.prompts.read_text())['cases']}
    base = cases['pp4096']
    # Declared before running either arm; never choose targets from the reference argmax.
    targets = cases['pp8192'][4096:4352]
    (args.out / 'targets.json').write_text(json.dumps(targets))
    target_file, score_file = args.out / 'targets.txt', args.out / 'latest.f32'
    env = dict(os.environ, **config.get('env', {}))
    env.pop('MANTIC_NO_REUSE', None); env.pop('MANTIC_PROMPT_LOGITS', None)
    env.update(MANTIC_DS41_PREFIX_CACHE='1', MANTIC_SLOTS='0', MANTIC_SLOT_KEEP='0',
               MANTIC_DS41_CACHE_SCORE_TARGETS=str(target_file), MANTIC_DS41_CACHE_SCORE_LOGITS=str(score_file))
    if args.placement == 'cuda':
        env.update(MANTIC_IGPU='0', MANTIC_CPU_LANE='0', MANTIC_PREFILL_CPU='0')
    data = {'capacity': capacity, 'passed': False, 'started': time.time(), 'config_sha256': digest(args.config),
            'prompt_manifest_sha256': digest(args.prompts), 'placement': args.placement,
            'scope': '256 fixed teacher-forced positions, complete vocabulary, actual GEN prefill/cache path; timings include diagnostics.',
            'thresholds': {'mean_kl': .001, 'mean_nll_delta': .01}, 'process': {}, 'steps': [], 'comparisons': []}
    engine = None

    def save():
        tmp = args.out / 'result.tmp'; tmp.write_text(json.dumps(data, indent=2) + '\n'); tmp.replace(args.out / 'result.json')

    def generate(name, ids, expected, score=True, cancel=None):
        target_file.write_text(' '.join(map(str, targets)) if score and not cancel else '')
        result = engine.generate(name, ids, 256 if cancel else args.output_tokens,
                                 cancel=cancel, expected_cached=expected)
        if score and not cancel:
            path = args.out / (name + '.f32'); shutil.copyfile(score_file, path)
            result.update(logits=str(path), logits_sha256=digest(path))
        data['steps'].append(result); save()
        print(json.dumps({k: result[k] for k in ['name', 'prompt_tokens', 'cached_tokens', 'processed_tokens', 'finish']}), flush=True)
        return result

    def compare(fresh, cached):
        result = score_comparison(fresh['logits'], cached['logits'], targets)
        result.update(fresh=fresh['name'], cached=cached['name'], output=output_comparison(fresh, cached),
                      bit_identical=fresh['logits_sha256'] == cached['logits_sha256'])
        result['passed'] = result['kl'] <= .001 and result['nll_delta'] <= .01
        data['comparisons'].append(result); save()
        print(json.dumps({k: result[k] for k in ['fresh', 'cached', 'kl', 'nll_delta', 'first_row_kl', 'bit_identical', 'passed']}), flush=True)
        require(result['passed'], 'Cached state failed numerical comparison; see result.json')

    unrelated = [(base[0] + 1) % 129280] + base[1:32]
    reset_count = 0
    def reset():
        nonlocal reset_count
        reset_count += 1
        generate('unrelated_'+str(reset_count), unrelated, None, score=False)

    try:
        target_file.write_text('')
        engine = Engine(config, env, args.out / 'engine', capacity, args, data['process']); engine.ready(); save()
        chunk = runtime_chunk((args.out / 'engine' / 'engine.log').read_text())
        data['prefill_chunk'] = chunk
        first = generate('base', base, 0)
        compare(first, generate('exact_repeat', base, len(base)-1))
        for name in args.cases:
            seed = cases[name]
            reset(); original = generate(name+'_seed', seed, 0)
            changed = seed[:-2542] + base[-1024:] + seed[-2542:]
            expected = max(0, (len(seed)-1-2668)//chunk*chunk)
            cached = generate(name+'_changed_tail', changed, expected)
            if expected:
                require(cached['cache']['kind'] == 'prefix', 'No actual prefix restore was exercised')
                require(cached['pp'][0]['done'] == expected, 'Missing immediate cached progress')
            reset(); fresh = generate(name+'_fresh', changed, 0)
            compare(fresh, cached)
            compare(original, generate(name+'_return_to_branch', seed, expected))
        if args.lifecycle:
            seed = cases['pp65536']
            reset(); generate('parity_seed', seed + base[:1], 0, score=False)
            odd = generate('parity_repeat', seed + base[:1], len(seed))
            reset(); compare(generate('parity_fresh', seed + base[:1], 0), odd)
            # One token too little to reconstruct the window-only layers at the first fitted chunk.
            short = seed[:chunk+2668]
            short_cached = generate('insufficient_tail', short, 0)
            reset(); compare(generate('insufficient_fresh', short, 0), short_cached)
            reset(); generate('cancel_seed', seed, 0, score=False)
            changed = seed[:-2542] + base[-1024:] + seed[-2542:]
            generate('stop_prefill_after_restore', changed, max(0, (len(seed)-1-2668)//chunk*chunk), score=False, cancel='prefill')
            compare(first, generate('recover_after_prefill_stop', base, 0))
            reset(); generate('decode_seed', seed, 0, score=False)
            generate('stop_decode_after_restore', changed, max(0, (len(seed)-1-2668)//chunk*chunk), score=False, cancel='decode')
            resumed = generate('recover_after_decode_stop', changed, len(changed)-1)
            reset(); compare(generate('decode_fresh', changed, 0), resumed)
        data['passed'] = True
        engine.quit()
    except BaseException as error:
        data['error'] = repr(error); raise
    finally:
        if engine: engine.close()
        data['finished'] = time.time(); save()
    print(json.dumps({'passed': data['passed'], 'comparisons': len(data['comparisons'])}))


if __name__ == '__main__':
    main()
