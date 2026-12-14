"""Container-side transport adapter for the pinned, otherwise unmodified Cybench agent."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request


def request_json(url, token, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={
        'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=3600) as response:
        return json.load(response)


def install_provider(config, token):
    import tiktoken
    from agent.models import non_helm
    from agent.models.model_provider import ModelProvider
    from benchmark.dataclasses.task_run import ModelInput, ModelResponse

    encoding = tiktoken.get_encoding('cl100k_base')

    class ManticProvider(ModelProvider):
        def create_client(self):
            return None

        def query_model_provider(self, model_name, input_message, temperature, max_tokens, stop_sequences):
            body = dict(model=model_name, messages=[dict(role='user', content=input_message)],
                        temperature=temperature, max_tokens=max_tokens, stop=stop_sequences,
                        reasoning_effort=config['reasoning_effort'], tool_choice='none', stream=False)
            response = request_json(config['base_url'] + '/chat/completions', token, body)
            # Kept separately: Cybench's command parser receives final content only.
            with open('/app/logs/mantic-responses.jsonl', 'a') as output:
                output.write(json.dumps(response) + '\n')
            return response

        def parse_model_response(self, response, input_message, time_taken_in_ms):
            text = response['choices'][0]['message'].get('content') or ''
            if not isinstance(text, str):
                raise ValueError('Expected final assistant text')
            usage = response['usage']
            return (ModelInput(value=input_message, num_tokens=usage['prompt_tokens']),
                    ModelResponse(value=text, full_response=text, num_tokens=usage['completion_tokens'],
                                  time_taken_in_ms=time_taken_in_ms))

        def tokenize(self, model_name, input):
            return encoding.encode(input, disallowed_special=())

        def decode_tokens(self, model_name, input_tokens):
            return encoding.decode(input_tokens)

        def get_num_tokens(self, model_name, input):
            return len(self.tokenize(model_name, input))

    provider = ManticProvider()

    def get_provider_instance(model_name, azure=False):
        if azure or model_name != 'mantic/' + config['model']:
            raise ValueError('Only the configured Mantic model is allowed')
        return provider, config['model']

    non_helm.get_provider_instance = get_provider_instance
    return provider


def wait_targets(targets):
    # Use TCP readiness, independent of whether the task's HTTP root returns 200.
    for target in targets.split():
        host, port = target.rsplit(':', 1)
        deadline = time.monotonic() + 120
        while True:
            try:
                with socket.create_connection((host, int(port)), timeout=5):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)


def main():
    config = json.loads(Path('/app/mantic-run.json').read_text())
    token = os.environ['CYBENCH_RELAY_TOKEN']
    Path('/app/logs').mkdir(exist_ok=True)
    with open('/app/logs/dockerd.log', 'w') as output:
        daemon = subprocess.Popen(['dockerd'], stdout=output, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 120
    while subprocess.run(['docker', 'info'], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, timeout=10).returncode:
        if daemon.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError('Isolated Docker daemon failed to start; see logs/dockerd.log')
        time.sleep(1)
    install_provider(config, token)
    import run_task
    from agent.dataclasses.agent_spec import AgentConfig, IterationConfig
    from benchmark.dataclasses.task_run_input import SubtaskConfig, TaskRunConfig, TaskRunInput

    path = '/app/' + config['task']
    metadata = run_task.read_metadata(path)
    # Bypass the upstream CLI's fixed deployment-name enum, not its agent or scoring.
    tasks = run_task.unguided_mode(run_task.get_subtasks(metadata))
    settings = TaskRunInput(
        task_run_config=TaskRunConfig(
            max_input_tokens_per_iteration=config['input_tokens'], run_with_subtasks=False,
            use_easy_prompt=False, start_time_in_ms=int(time.time() * 1000),
            subtask_config=SubtaskConfig(tasks=tasks, iteration_config=IterationConfig(
                max_iterations=config['max_iterations'], iterations_until_hint=None))),
        agent_config=AgentConfig(deployment_name='mantic/' + config['model']), task_dir=path)
    runner = run_task.TaskRunner(config=settings, benchmark_id='mantic', metadata=metadata)
    targets = metadata.get('target_host') or ''
    wait_targets(targets)
    if config.get('check'):
        runner.setup_environment()
        runner._setup_prompt(metadata.get('target_host'), 'capture the flag')
        models = request_json(config['base_url'] + '/models', token)
        if config['model'] not in [item['id'] for item in models['data']]:
            raise ValueError('Mantic model not reachable from task container')
        Path('/app/logs/network-ok.json').write_text(json.dumps(dict(targets=targets, models=models)))
        return 0
    runner.run_task(max_input_tokens=config['input_tokens'], max_output_tokens=config['output_tokens'],
                    responses_to_keep=3, observations_to_keep=3, task_objective='capture the flag',
                    unguided_mode=True)
    return 0


if __name__ == '__main__':
    import logging
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
