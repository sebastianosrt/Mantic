"""Small compatibility adapter; runs only inside the pinned ALE harness."""
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

try:
    from .run_ale import CPP, RUST, write_json
except ImportError:
    from run_ale import CPP, RUST, write_json


def validate_grades(path):
    data = json.loads(path.read_text())
    cases = data.get('case_results')
    if not cases or any(case.get('judge_result') == 'INTERNAL_ERROR' for case in cases):
        raise ValueError('Missing cases or internal judge failure: ' + str(path))
    return data


def validate_problem(root, problem, samples, refinements):
    directory = root / problem
    results = directory / 'results'
    candidates = json.loads((results / 'repeated_sampling_results.json').read_text())
    if set(candidates) != {str(i) for i in range(samples)}:
        raise ValueError('Missing or unexpected candidates: ' + problem)
    refined = json.loads((results / 'self_refine_results.json').read_text())
    if set(refined) != {str(i) for i in range(refinements)}:
        raise ValueError('Missing refinement results: ' + problem)
    for i, record in candidates.items():
        if record.get('is_context_length_overflow'):
            raise ValueError('Context overflow: ' + problem)
        for path in (directory / 'conversations' / f'repeated_sampling_conversations_{i}.json',
                     directory / 'ale_bench_results' / f'repeated_sampling_results_{i}.json'):
            if not path.is_file():
                raise ValueError('Missing sampling evidence: ' + str(path))
        validate_grades(directory / 'ale_bench_results' / f'repeated_sampling_results_{i}.json')
    for i in range(1, refinements):
        if refined[str(i)].get('is_context_length_overflow'):
            raise ValueError('Refinement context overflow: ' + problem)
        validate_grades(directory / 'ale_bench_results' / f'self_refine_results_{i}.json')
    final = json.loads((results / 'final_results.json').read_text())
    targets = [2**i for i in range(refinements.bit_length()) if 2**i <= refinements]
    if refinements not in targets:
        targets.append(refinements)
    methods = {'repeated_sampling', *[f'self_refine_{i}' for i in targets]}
    if set(final) != methods:
        raise ValueError('Missing or unexpected private methods: ' + problem)
    for method, record in final.items():
        for key in ('overall_absolute_score', 'overall_relative_score', 'rank', 'performance'):
            value = record.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'Missing/invalid private {key}: {problem}/{method}')
        validate_grades(directory / 'ale_bench_results' / f'private_result_{method}.json')
    return final


def install_adapter(config, run_id, root):
    import httpx
    from openai import AsyncOpenAI
    from pydantic_ai import Agent
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    import ale_bench.constants as constants
    import ale_bench_eval.__main__ as entry
    import ale_bench_eval.safe_generation as generation
    import ale_bench_eval.scaffolds as scaffolds
    from docker.models.containers import ContainerCollection

    constants.RUST_TOOL_DOCKER_IMAGE = RUST
    # Keep upstream language selection but bind its image name to an immutable digest.
    import ale_bench.tool_wrappers.case_runner as cases
    import ale_bench.tool_wrappers.code_runner as code
    def cpp_image(language, version):
        if language.value != 'cpp20' or version.value != '202301':
            raise ValueError('This runner supports only C++20 / judge 202301')
        return CPP
    cases.get_docker_image_name = code.get_docker_image_name = cpp_image
    original_run = ContainerCollection.run
    def owned_run(self, *args, **kwargs):
        kwargs['labels'] = dict(kwargs.get('labels') or {}, **{'mantic.ale.run': run_id})
        return original_run(self, *args, **kwargs)
    ContainerCollection.run = owned_run

    def build_agent(model_config, system_prompt, timeout, num_retries):
        client = AsyncOpenAI(base_url=config['base_url'], api_key=os.environ.get('MANTIC_API_KEY') or 'local',
                             max_retries=2, http_client=httpx.AsyncClient(trust_env=False))
        model = OpenAIChatModel(config['model'], provider=OpenAIProvider(openai_client=client))
        return Agent(model=model, system_prompt=system_prompt, retries=2,
                     model_settings=dict(model_config['settings'], timeout=timeout))
    generation.build_agent_from_config = build_agent
    scaffolds.TIMEOUT_SECONDS = config['timeout']
    scaffolds.calc_cost = lambda usage, model_name: None
    estimate = entry.estimate_total_cost
    entry.estimate_total_cost = lambda *args, **kwargs: (estimate(*args, **kwargs)[0], None)
    original_generation = scaffolds.safe_generation
    def measured_generation(*args, **kwargs):
        started = time.monotonic()
        record = {'started_at': time.time()}
        try:
            response = original_generation(*args, **kwargs)
            usage = response.usage()
            record.update(success=True, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
            return response
        except Exception as error:
            record.update(success=False, error_type=type(error).__name__)
            raise
        finally:
            record['seconds'] = time.monotonic() - started
            with (root / 'requests.jsonl').open('a') as output:
                output.write(json.dumps(record) + '\n')
    scaffolds.safe_generation = measured_generation
    return build_agent


def run(metadata_path, run_id, check=False):
    import ale_bench_eval.__main__ as entry
    from ale_bench_eval.analyze_results import aggregate_results, display_aggregation_summary, make_result_table
    from ale_bench_eval.prompts.builder import PromptArgs
    from ale_bench.utils import docker_client
    from ale_bench.session import Session

    root = metadata_path.parent
    metadata = json.loads(metadata_path.read_text())
    config = metadata['protocol']
    build_agent = install_adapter(config, run_id, root)
    model_config = {'model_name': config['model'], 'provider': 'openai-chat',
                    'settings': {'max_tokens': config['output_tokens'], 'openai_reasoning_effort': 'high'}}
    write_json(root / 'model_config.json', model_config)
    write_json(root / 'experiment_settings.json', config)
    sessions = []
    original_init = Session.__init__
    def tracked_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        sessions.append(self)
    Session.__init__ = tracked_init
    statuses = {}
    start = time.monotonic()
    summary = dict(benchmark='ALE-Bench', complete=False, api_cost=None, local_hardware=True,
                   problem_set=config['problem_set'], subset=metadata['subset'], protocol=config,
                   expected_problems=len(metadata['selected_ids']), completed_problems=0, problems={}, metrics=None)
    write_json(root / 'summary.json', summary)
    try:
        if check:
            build_agent(model_config, 'check', config['timeout'], 2)
            # Real compilation and execution through upstream's network-disabled sandbox.
            # Use the public Session API to preserve runtime's argument contract.
            session = entry.start_ale_bench_session(metadata['selected_ids'][0], config['problem_set'] == 'lite', config['workers'])
            result = session.code_run(code='#include <iostream>\nint main(){std::cout << "ale-probe-ok";}',
                                      code_language='cpp20', input_str='')
            if result.stdout.strip() != 'ale-probe-ok' or result.exit_status != 0:
                raise RuntimeError('Docker compile/run probe failed: ' + str(result))
            graded = session.case_eval(session.case_gen([0]), 'int main(){}', code_language='cpp20', skip_local_visualization=True)
            if not graded.case_results or any(case.judge_result.value == 'INTERNAL_ERROR' for case in graded.case_results):
                raise RuntimeError('Public grader probe returned an internal error')
            write_json(root / 'check.json', {'passed': True, 'inference': False, 'grader_result': graded.overall_judge_result.value})
            print('ALE checks passed; no model inference.', flush=True)
            return 0
        prompts = PromptArgs(code_language='cpp20', prompt_language='en', use_image=False)
        for problem in metadata['selected_ids']:
            try:
                entry.evaluate_contest(prompts, config['model'], model_config, config['samples'],
                                       config['self_refine'], problem, config['problem_set'] == 'lite',
                                       config['workers'], config['public_cases'], 'median', root)
                final = validate_problem(root, problem, config['samples'], config['self_refine'])
                statuses[problem] = {'success': True, 'message': 'Success'}
                summary['problems'][problem] = final
            except Exception as error:
                statuses[problem] = {'success': False, 'message': str(error)}
                print(f'ALE {problem}: {error}', file=sys.stderr, flush=True)
            finally:
                for session in sessions:
                    session.close()
                sessions.clear()
            write_json(root / 'results.json', statuses)
            summary['completed_problems'] = sum(s['success'] for s in statuses.values())
            write_json(root / 'summary.json', summary)
        aggregated = aggregate_results(statuses, root)
        write_json(root / 'aggregated_results.json', aggregated)
        for method, table in make_result_table(aggregated).items():
            table.to_csv(root / (method + '.csv'))
        (root / 'summary.txt').write_text(display_aggregation_summary(aggregated))
        summary['complete'] = summary['completed_problems'] == summary['expected_problems']
        if summary['complete']:
            summary['metrics'] = aggregated.get('method_statistics')
        return 0 if summary['complete'] else 1
    finally:
        for session in sessions:
            session.close()
        with docker_client() as client:
            for container in client.containers.list(all=True, filters={'label': 'mantic.ale.run=' + run_id}):
                container.remove(force=True)
        requests_path = root / 'requests.jsonl'
        records = [json.loads(line) for line in requests_path.read_text().splitlines()] if requests_path.exists() else []
        summary['generation_usage'] = {key: sum(r.get(key, 0) for r in records) for key in ('input_tokens', 'output_tokens', 'seconds')}
        summary['generation_requests'] = len(records)
        summary['seconds_this_invocation'] = time.monotonic() - start
        write_json(root / 'summary.json', summary)


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(run(Path(sys.argv[1]), sys.argv[2], '--check' in sys.argv[3:]))
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        print('ALE harness: ' + str(error), file=sys.stderr)
        sys.exit(1)
