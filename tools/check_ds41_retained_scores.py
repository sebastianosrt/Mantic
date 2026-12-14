#!/usr/bin/env python3
"""Compare retained prompt boundaries with ordinary reuse; acquire the GPU lock externally.

Uses full-vocabulary, fixed teacher-forced scores. Timings include diagnostics
and are not performance measurements.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

try:
    from .check_ds41_lifecycle import Engine, digest, require, require_requested_calibration
    from .check_ds41_prefix_reuse import score_comparison
except ImportError:
    from check_ds41_lifecycle import Engine, digest, require, require_requested_calibration
    from check_ds41_prefix_reuse import score_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lengths', type=int, nargs='+', default=[33216, 80001])
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    corpus = max(json.loads(args.prompts.read_text())['cases'], key=lambda c: len(c['ids']))['ids']
    targets = json.loads(args.targets.read_text())['ids']
    require(len(targets) == 256 and all(type(t) is int and 0 <= t < 129280 for t in targets),
            'Expected 256 predeclared target tokens')
    require(all(32768 <= n and n + 952 <= len(corpus) and n + 952 + 264 <= 262144
                for n in args.lengths), 'Prompt corpus does not cover requested lengths')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    args.write_timeout, args.ready_timeout, args.request_timeout = 60, 900, 900
    args.cancel_timeout, args.shutdown_timeout, args.cleanup_timeout = 20, 90, 15
    args.stop_after_tokens, args.spec = 2, 0
    target_file, score_file = args.out / 'targets.txt', args.out / 'latest.f32'
    target_file.write_text('')
    env = dict(os.environ, **config.get('env', {}))
    env.pop('MANTIC_NO_REUSE', None)
    env.pop('MANTIC_PROMPT_LOGITS', None)
    env.update(MANTIC_DS41_PREFIX_CACHE='1', MANTIC_SLOTS='0', MANTIC_SLOT_KEEP='0',
               MANTIC_DS41_CACHE_SCORE_TARGETS=str(target_file), MANTIC_DS41_CACHE_SCORE_LOGITS=str(score_file))
    data = {'passed': False, 'started': time.time(), 'config_sha256': digest(args.config),
            'prompts_sha256': digest(args.prompts), 'targets_sha256': digest(args.targets),
            'thresholds': {'mean_kl': .002, 'mean_nll_delta': .01},
            'process': {}, 'steps': [], 'comparisons': []}
    engine = None

    def save():
        temporary = args.out / 'result.tmp'
        temporary.write_text(json.dumps(data, indent=2) + '\n')
        temporary.replace(args.out / 'result.json')

    def generate(name, ids, expected, score=False, cancel=None):
        target_file.write_text(' '.join(map(str, targets)) if score else '')
        score_file.unlink(missing_ok=True)
        result = engine.generate(name, ids, 128 if cancel else 1, cancel=cancel, expected_cached=expected)
        if score:
            path = args.out / (name + '.f32')
            shutil.move(score_file, path)
            result.update(logits=str(path), logits_sha256=digest(path))
        data['steps'].append(result)
        save()
        print(json.dumps({k: result[k] for k in ['name', 'prompt_tokens', 'cached_tokens', 'finish']}), flush=True)
        return result

    def compare(reference, observed):
        result = score_comparison(reference['logits'], observed['logits'], targets)
        result.update(reference=reference['name'], observed=observed['name'],
                      bit_identical=reference['logits_sha256'] == observed['logits_sha256'])
        result['passed'] = result['kl'] <= .002 and result['nll_delta'] <= .01
        data['comparisons'].append(result)
        save()
        print(json.dumps({k: result[k] for k in ['reference', 'observed', 'kl', 'nll_delta', 'passed']}), flush=True)

    try:
        engine = Engine(config, env, args.out / 'engine', 262144, args, data['process'])
        engine.ready()
        require_requested_calibration(env, data['process'])
        for length in args.lengths:
            name = str(length)
            parent = corpus[:length]
            extended, shortened = corpus[:length + 952], corpus[:length + 911]
            unrelated = [(parent[0] + 1) % 129280] + parent[1:17]
            generate(name + '_reset', unrelated, 0)
            generate(name + '_parent', parent, 0)
            reference = generate(name + '_ordinary', shortened, length - 1, score=True)
            generate(name + '_return_parent', parent, length - 1)
            generate(name + '_disconnect', extended, length - 1, cancel='decode')
            compare(reference, generate(name + '_shorter_after_disconnect', shortened, length - 1, score=True))
            generate(name + '_return_parent_again', parent, length - 1)
            generate(name + '_cancel_prefill', extended, length - 1, cancel='prefill')
            compare(reference, generate(name + '_shorter_after_cancel', shortened, length - 1, score=True))
        engine.quit()
        data['passed'] = all(row['passed'] for row in data['comparisons'])
        require(data['passed'], 'Retained boundary failed numerical comparison; all planned cases collected')
    except BaseException as error:
        data['error'] = repr(error)
        raise
    finally:
        try:
            if engine:
                engine.close()
        finally:
            data['finished'] = time.time()
            save()


if __name__ == '__main__':
    main()
