#!/usr/bin/env python3
"""Matched follow-ups with and without generated-token reuse in one engine.

The cached arm runs first. Returning to the parent prompt then invalidates later
checkpoints, so the second arm uses ordinary prompt-only reuse on identical IDs.
This order gives the replay arm warmer expert weights. Acquire the GPU lock
externally. --score enables diagnostics; those timings are not speed evidence.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import time

try:
    from .check_ds41_lifecycle import Engine, digest, require, require_requested_calibration, context_from_args
    from .check_ds41_prefix_reuse import score_comparison
except ImportError:
    from check_ds41_lifecycle import Engine, digest, require, require_requested_calibration, context_from_args
    from check_ds41_prefix_reuse import score_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lengths', type=int, nargs='+', default=[33216, 80000])
    parser.add_argument('--suffixes', type=int, nargs='+', default=[64, 512, 1024])
    parser.add_argument('--generated-tokens', type=int, default=256)
    parser.add_argument('--followup-tokens', type=int, default=1,
                        help='output budget for matched follow-ups; use more than one to check decode')
    parser.add_argument('--warmups', type=int, default=1)
    parser.add_argument('--repetitions', type=int, default=2)
    parser.add_argument('--spec', type=int, choices=[0, 1], default=1)
    parser.add_argument('--score', action='store_true')
    parser.add_argument('--score-repeats', type=int, default=1,
                        help='rescore each fixed snapshot this many times to measure decoder variation')
    parser.add_argument('--repeat-control', action='store_true',
                        help='also rescore the same ordinary snapshot to measure decoder variation')
    parser.add_argument('--retained-repetitions', type=int, default=0,
                        help='append retained-boundary score trials in the same engine')
    parser.add_argument('--force-history', action='store_true',
                        help='score fixed corpus continuation IDs; seeding uses single-token DSpark steps')
    parser.add_argument('--targets', type=Path)
    args = parser.parse_args()
    require(args.repetitions > 0 and args.warmups >= 0 and args.generated_tokens >= 2 and args.followup_tokens > 0,
            'Invalid repetition/output budget')
    config = json.loads(args.config.read_text())
    capacity = context_from_args(config['args'])
    corpus = max(json.loads(args.prompts.read_text())['cases'], key=lambda c: len(c['ids']))['ids']
    require(all(n >= 32768 and n + max(args.suffixes) <= len(corpus) and
                n + max(args.suffixes) + args.generated_tokens + max(256, args.followup_tokens) + 8 <= capacity
                for n in args.lengths)
            and min(args.suffixes) > 0, 'Invalid fixture geometry')
    targets = json.loads(args.targets.read_text())['ids'] if args.score and args.targets else []
    require(not args.score or (len(targets) == 256 and all(type(t) is int and 0 <= t < 129280 for t in targets)),
            'Scoring needs 256 predeclared targets')
    require(not args.force_history or args.score, 'Forced history is for numerical checks only')
    require(not args.score or args.followup_tokens == 1, 'Scoring uses one output token')
    require(args.score_repeats > 0 and (args.score or args.score_repeats == 1),
            'Repeated scores require scoring')
    require(not args.repeat_control or args.score, 'Repeat control needs scoring')
    require(args.retained_repetitions >= 0 and (args.score or not args.retained_repetitions),
            'Retained trials need scoring and a nonnegative repetition count')
    if args.retained_repetitions:
        require(all(n + 953 <= len(corpus) for n in args.lengths), 'Retained trials exceed the corpus')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    args.profile = args.score
    args.write_timeout, args.ready_timeout, args.request_timeout = 60, 900, 900
    args.cancel_timeout, args.shutdown_timeout, args.cleanup_timeout = 20, 90, 15
    args.stop_after_tokens = 2
    env = dict(os.environ, **config.get('env', {}))
    require(env.get('MANTIC_DS41_CACHE_GENERATED') == '1', 'Generated cache must be enabled')
    env.pop('MANTIC_NO_REUSE', None)
    env.pop('MANTIC_PROMPT_LOGITS', None)
    env.update(MANTIC_SLOTS='0', MANTIC_SLOT_KEEP='0')
    if args.force_history:
        require(all(n + args.generated_tokens <= len(corpus) for n in args.lengths), 'Forced history exceeds corpus')
        force_file = args.out / 'force-history.txt'
        force_file.write_text(','.join(map(str, corpus)))
        args.spec = 1
        env.update(MANTIC_DS4_DSPARK_FORCE=str(force_file), MANTIC_DS4_DSPARK_NGRAM='0',
                   MANTIC_DS4_DSPARK_CHAIN='0', MANTIC_DS4_DSPARK_THR='2', MANTIC_DS41_SPEC_COST='0')
    target_file, score_file = args.out / 'targets.txt', args.out / 'latest.f32'
    if args.score:
        target_file.write_text('')
        env.update(MANTIC_DS41_CACHE_SCORE_TARGETS=str(target_file), MANTIC_DS41_CACHE_SCORE_LOGITS=str(score_file))
    data = {'capacity': capacity, 'passed': False, 'started': time.time(), 'config_sha256': digest(args.config),
            'settings': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            'prompts_sha256': digest(args.prompts), 'diagnostic_scoring': args.score,
            'forced_history': args.force_history,
            'targets_sha256': digest(args.targets) if args.score else None,
            'thresholds': {'mean_kl': .002, 'mean_nll_delta': .01},
            'order': 'generated reuse then ordinary replay of identical IDs', 'process': {}, 'steps': [],
            'pairs': [], 'repeat_controls': [], 'retained_comparisons': []}
    engine = None

    def save():
        temporary = args.out / 'result.tmp'
        temporary.write_text(json.dumps(data, indent=2) + '\n')
        temporary.replace(args.out / 'result.json')

    def generate(name, ids, output, expected=None, score=False, cancel=None):
        if args.score:
            target_file.write_text(' '.join(map(str, targets)) if score else '')
            score_file.unlink(missing_ok=True)
        row = engine.generate(name, ids, output, cancel=cancel, expected_cached=expected)
        if score:
            path = args.out / (name + '.f32')
            shutil.move(score_file, path)
            row.update(logits=str(path), logits_sha256=digest(path))
        data['steps'].append(row)
        if score:
            row['score_samples'] = [{'path': row['logits'], 'sha256': row['logits_sha256']}]
            for repetition in range(1, args.score_repeats):
                score_file.unlink(missing_ok=True)
                repeated_name = name + f'_rescore_{repetition}'
                repeated = engine.generate(repeated_name, ids, 1, expected_cached=len(ids) - 1)
                path = args.out / (repeated_name + '.f32')
                shutil.move(score_file, path)
                repeated.update(logits=str(path), logits_sha256=digest(path))
                data['steps'].append(repeated)
                row['score_samples'].append({'path': str(path), 'sha256': repeated['logits_sha256']})
                save()
        save()
        return row

    try:
        engine = Engine(config, env, args.out / 'engine', capacity, args, data['process'])
        engine.ready()
        require_requested_calibration(env, data['process'])
        for length in args.lengths:
            parent = corpus[:length]
            generate(str(length) + '_reset', [(parent[0] + 1) % 129280] + parent[1:17], 1, 0)
            for repetition in range(args.warmups + args.repetitions):
                for suffix in args.suffixes:
                    name = f'{length}_{suffix}_{repetition}'
                    seed = generate(name + '_seed', parent, args.generated_tokens)
                    require(seed['output_tokens'] > 1, 'Seed stopped before producing a reusable continuation')
                    if args.force_history:
                        require(seed['output_ids'] == corpus[length:length + seed['output_tokens']],
                                'Forced seed output differs from declared corpus continuation')
                    ids = parent + seed['output_ids'] + corpus[length:length + suffix]
                    cached = generate(name + '_cached', ids, args.followup_tokens,
                                      length + seed['output_tokens'] - 1, args.score)
                    if args.repeat_control:
                        repeated = generate(name + '_same_snapshot', ids, 1, len(ids) - 1, True)
                        data['repeat_controls'].append({
                            'length': length, 'suffix': suffix, 'repetition': repetition,
                            'reference': cached['name'], 'observed': repeated['name'],
                            'comparison': score_comparison(cached['logits'], repeated['logits'], targets)})
                        save()
                    generate(name + '_parent', parent, 1, length - 1)
                    replay = generate(name + '_replay', ids, args.followup_tokens, length - 1, args.score)
                    require(cached['prompt_ids_sha256'] == replay['prompt_ids_sha256'], 'Unmatched follow-up IDs')
                    row = {'length': length, 'suffix': suffix, 'repetition': repetition,
                           'warmup': repetition < args.warmups, 'generated_tokens': seed['output_tokens'],
                           'cached': cached['name'], 'replay': replay['name'],
                           'cached_tokens': cached['cached_tokens'], 'replay_cached_tokens': replay['cached_tokens']}
                    if args.score:
                        row['comparison'] = score_comparison(replay['logits'], cached['logits'], targets)
                        row['passed'] = row['comparison']['kl'] <= .002 and row['comparison']['nll_delta'] <= .01
                    else:
                        row.update(cached_ttft_s=cached['ttft_s'], replay_ttft_s=replay['ttft_s'],
                                   reduction=1 - cached['ttft_s'] / replay['ttft_s'], passed=True)
                        if args.followup_tokens > 1:
                            require(cached['output_tokens'] == replay['output_tokens'] == args.followup_tokens,
                                    'Matched decode arms must complete the same output budget')
                            row.update(cached_decode_tps=1000 * (args.followup_tokens - 1) / cached['decode_ms'],
                                       replay_decode_tps=1000 * (args.followup_tokens - 1) / replay['decode_ms'],
                                       decode_ratio=replay['decode_ms'] / cached['decode_ms'])
                    data['pairs'].append(row)
                    save()
                    print(json.dumps(row), flush=True)
            if args.retained_repetitions:
                retained_length = length + (length == 80000)
                parent = corpus[:retained_length]
                generate(f'retained_{retained_length}_base', parent, 1, length - 1)
                for repetition in range(args.retained_repetitions):
                    name = f'retained_{retained_length}_{repetition}'
                    shortened = corpus[:retained_length + 911]
                    extended = corpus[:retained_length + 952]
                    reference = generate(name + '_ordinary', shortened, 1, retained_length - 1, True)
                    for phase in ('decode', 'prefill'):
                        generate(name + '_parent_' + phase, parent, 1, retained_length - 1)
                        generate(name + '_cancel_' + phase, extended, 128, retained_length - 1, cancel=phase)
                        observed = generate(name + '_after_' + phase, shortened, 1, retained_length - 1, True)
                        comparison = score_comparison(reference['logits'], observed['logits'], targets)
                        row = {'length': retained_length, 'repetition': repetition, 'phase': phase,
                               'reference': reference['name'], 'observed': observed['name'],
                               'comparison': comparison,
                               'passed': comparison['kl'] <= .002 and comparison['nll_delta'] <= .01}
                        data['retained_comparisons'].append(row)
                        save()
                        print(json.dumps(row), flush=True)
                    generate(name + '_return', parent, 1, retained_length - 1)
        engine.quit()
        if not args.score:
            measured = [r for r in data['pairs'] if not r['warmup']]
            data['geomean_latency_reduction'] = 1 - math.exp(statistics.mean(
                math.log(r['cached_ttft_s'] / r['replay_ttft_s']) for r in measured))
        data['passed'] = all(r['passed'] for r in data['pairs'] + data['retained_comparisons'])
        require(data['passed'], 'Generated reuse numerical gate failed; all planned pairs collected')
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
