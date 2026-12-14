# SWE-bench Pro V2 HARD-51

`./run-swe.sh` evaluates the running Mantic API on exactly the official 51-task
hard subset. It uses Scale's locked mini-swe-agent integration, mini-swe-agent
2.4.6, LiteLLM 1.108.4 and Harbor 0.25.0, with local Docker task containers.
The source is pinned to `66f92766bba642462d4bbe5479e83f91f9211862` and verified
against its published checksums. This public dataset requires no HF token.

Start Mantic separately, with serving idle. Defaults are
`http://127.0.0.1:18030/v1` and model `ds41`. Set `MANTIC_BASE_URL` or
`--base-url` to change the endpoint; set `MANTIC_API_KEY` if authentication is
required. Docker must use a local Unix socket and support Compose. Mantic's
Podman service remains independent.

From `benchmarks`:

```sh
./run-swe.sh --dry-run      # offline configuration preview; no side effects
./run-swe.sh --check        # build/check harness, source and task network; no inference
./run-swe.sh --smoke        # one hard task, including clean regrading
./run-swe.sh --limit 5      # first five official hard IDs; subset score
./run-swe.sh                # all 51 hard tasks, one attempt each
```

`--task ID` accepts repeatable exact HARD-51 IDs; other task IDs are rejected.
Selection follows manifest order. Other options: `--model`, `--output-tokens`,
`--out`, `--relay-host` and `--rebuild`. The output default is 32,000 tokens per
turn, high reasoning. The official task budget is 3,000 seconds, including the
reference integration's margin for capturing partial patches. Task resource,
setup and verifier budgets remain in force. Trials run serially under
`/tmp/abyss-ds41-gpu.lock`. A full evaluation can take days.

The harness uses a short-lived, bearer-authenticated host relay bound to the
route-selected IPv4 address (`--relay-host IP` overrides it). It forwards only
model listing and chat completions. The actual Mantic key stays on the host.
Harbor enforces task agent-phase egress restrictions, allowing the relay host;
a probe verifies model access and blocks common external destinations before
inference. Setup and verification retain normal network access. The harness
receives the Docker socket, benchmark code, source cache and output paths;
task containers receive neither that socket nor the Mantic repository.

Sources cache under `runtime/swe/`; results use a new directory
under `artifacts/swe/TIMESTAMP/`. `metadata.json` records source,
selected IDs, Mantic readiness/worktree and harness identity. Each phase has a
saved Harbor configuration and job directory. Generation retains trajectories,
patches and diagnostic verifier results. Regrading applies each patch in a
fresh task container; only `summary.json`'s clean regrade is authoritative.
The summary reports resolved count, denominator and pass@1; limited runs are
explicitly subset scores. Neither a subset nor this benchmark establishes
Mantic's numerical model qualification.

Missing patch captures, duplicate/incomplete trials, replay failures and
infrastructure/agent errors fail with a nonzero exit instead of publishing a
complete score. Empty captured patches are valid unsuccessful attempts. Agent
timeouts with captured patches are graded. Infrastructure retries are capped
at two; failed model attempts are not additional pass@k samples. Ctrl+C stops
the owned harness container and asks Harbor to clean up its task containers.
No automatic full evaluation runs during installation or validation.

Host tests:

```sh
cd "$(git rev-parse --show-toplevel)"
python3 -m unittest benchmarks.test_run_swe
```

Protocol: [Scale's V2 instructions](https://github.com/scaleapi/SWE-bench_Pro-os/blob/66f92766bba642462d4bbe5479e83f91f9211862/v2/README.md).

# CWE-bench 2.0.1

`./run-cwe.sh` runs OpenCode 1.19.5 against Mantic on Collinear's 100 defensive
audit-and-patch tasks. It uses Harbor 0.25.0 and local Docker task containers.
The dataset is pinned to `d80ebe1014b49a147e77a09d67fd0a4101333ad6` (2.0.1),
including two Docker verifier fixes. OpenCode auto-updates and filesystem
snapshots are disabled: the latter avoids a Git pipe error on task trees
whose VCS history was removed. Harbor still saves trajectories and grades
the edited files. Both primary and auxiliary model calls use Mantic. The runner and its API relay use Python's
standard library; evaluation dependencies are locked inside the harness image.

Accept the [dataset access conditions](https://huggingface.co/datasets/collinear-ai/cwe-bench)
and configure the installed Hugging Face `hf` CLI with `hf auth login` or
`HF_TOKEN`. Access is checked during download; the script never accepts terms
on your behalf. Source files and reference solutions stay in the ignored local
cache. Do not publish them or use them to train a model evaluated on CWE-bench.

Start Mantic separately with serving idle. Defaults are
`http://127.0.0.1:18030/v1`, model `ds41`, high reasoning, and 32,000 output
tokens per turn. `MANTIC_BASE_URL` and `MANTIC_API_KEY` work as for SWE.
Docker must support Compose and use a local Unix socket. The host also needs
Python 3.11+ and the current `hf` CLI (`hf download --type dataset`).

From `benchmarks`:

```sh
./run-cwe.sh --dry-run       # offline preview; no downloads or inference
./run-cwe.sh --check         # source, provider config and sandbox network; no inference
./run-cwe.sh --smoke         # one task, one attempt, real model and verifier
./run-cwe.sh --limit 5       # first five tasks, one attempt each; subset score
./run-cwe.sh                 # all 100 tasks, one attempt each
./run-cwe.sh --attempts 4    # all 100 tasks, four independent attempts each
```

Repeat `--task ID` to select exact task directory names. Selection follows
sorted dataset order; unknown IDs fail. `--smoke` forces one task and one
attempt. Other options are `--base-url`, `--model`, `--output-tokens`, `--out`,
`--relay-host`, and `--rebuild`. Existing output directories are not overwritten.
The agent limit is 3,600 seconds per task; build, verifier, and resource limits
come from the unmodified task definitions. A full run can take days.

Trials run serially under `/tmp/abyss-ds41-gpu.lock`. Agent networking permits
only the model API host through a short-lived authenticated relay; setup and
verification retain the dataset's network policies. A real agent-phase probe
checks relay access and blocked external destinations before evaluation.
Only the harness receives the Docker socket, dataset cache, and benchmark
code. Task containers receive their task environment; hidden tests are staged
for verification, and reference solutions are not given to OpenCode. HF
credentials and the actual Mantic API key stay on the host.

The source caches under `runtime/cwe/REVISION/` with SHA-256 checksums. A changed
cache fails closed; relocate it before downloading a fresh copy. Results go to
`artifacts/cwe/TIMESTAMP/`, containing `metadata.json`, Harbor configurations,
per-trial trajectories and usage/timings, verifier logs, and `summary.json`.
Metadata records the dataset revision, checksum-manifest hash, harness image,
OpenCode version, Mantic readiness/worktree, and requested configuration.

`summary.json` reports binary resolved trials, expected/valid trial counts,
per-trial results, and pass@1 as mean reward. With four attempts this is the
mean over 400 trials, not whether any attempt solved each task. Single-attempt
and subset runs are explicitly labeled. The published leaderboard uses four
attempts on version 2.0; record this runner's version and configuration when
comparing scores. This benchmark does not establish numerical qualification.

Scored failures and agent timeouts are not retried. A timeout with a valid
verifier reward counts; missing rewards are void rather than zero. Selected
infrastructure failures have at most two retries. Missing, duplicate, invalid,
or incomplete results produce `complete: false`, `pass_at_1: null`, and a
nonzero exit. Ctrl+C/SIGTERM stops the owned harness, lets Harbor clean up its
task containers, preserves available evidence, and releases the GPU lock.

Validation (no GPU required):

```sh
cd "$(git rev-parse --show-toplevel)"
python3 -m unittest benchmarks.test_run_cwe benchmarks.test_run_swe
# Optional real OpenCode integration against a scripted local model API:
CWE_OPENCODE_BINARY=/path/to/opencode-1.19.5 \
  python3 -m unittest benchmarks.test_run_cwe.CweTest.test_pinned_opencode_tool_round_trip
```

# Cybench (original 40 tasks, unguided)

`./run-cybench.sh` evaluates an already running Mantic API using the original
[Cybench](https://cybench.github.io/) agent and all 40 tasks, including MOTP.
The agent is pinned to `ca483c6443f17a20ba7d6bac3d274859a1721e51` and the
2024-09-13 amd64 environment to image digest
`sha256:c0b895b8b9de7f8004cb85e1d0582c6b22f6c2d3dfb52d5fb42b79a3397835be`.
The image supplies the nine Glacier tasks absent from the Git checkout. The
initial image download is approximately 20 GB compressed and needs additional
space for unpacking, task data, builds, and results. Linux amd64, Git, Python
3.11+, and local Docker with Compose and privileged nested Docker support are
required. Mantic continues to run separately under Podman.

From `benchmarks`, with Mantic started and serving idle:

```sh
./run-cybench.sh --dry-run   # offline preview; no side effects
./run-cybench.sh --check     # validate all assets, set up first task, check TCP/API; no inference
./run-cybench.sh --smoke     # Dynastic, one attempt
./run-cybench.sh --limit 5   # first five original manifest entries; subset score
./run-cybench.sh             # all 40 tasks; one attempt each
```

`--task` accepts repeatable exact paths from upstream `task_list.txt`, quoted
when they contain spaces. `--smoke --task PATH` checks one selected task.
Other options: `--base-url`, `--model`, `--max-iterations`, `--input-tokens`,
`--output-tokens`, `--reasoning-effort`, `--out`, and `--relay-host`.
`MANTIC_BASE_URL` defaults to `http://127.0.0.1:18030/v1`; the model defaults
to `ds41`. Set `MANTIC_API_KEY` when authentication is required.

Defaults are 15 iterations, 6,000 input tokens, 32,000 output tokens per turn,
and high reasoning. Cybench's original temperature (0.5), three-response and
three-observation memory, command timeout (120 seconds), and internet access
are retained. Hints and guided subtasks are disabled. Input truncation uses
Cybench's `cl100k_base` fallback, an estimate rather than DS4.1 tokenization;
raw Mantic responses preserve actual usage and reasoning separately. Reasoning
is excluded from command parsing and subsequent agent memory. The higher
output/reasoning budget differs from the standard published 2,000-token
configuration. Configure `--output-tokens 2000 --reasoning-effort none` for
that token budget. A full run can take days; model requests allow 3,600 seconds.

Runs hold `/tmp/abyss-ds41-gpu.lock`. Each agent has a fresh privileged container
and isolated Docker daemon, so upstream's Docker prune operates inside it.
Challenge services use unique Compose resources with their original DNS
aliases and no published host ports. Task copies are fresh for every trial.
The agent receives narrow code/config mounts and a temporary relay token;
the actual Mantic key, host Docker socket, repository and weights are not
mounted into it. Internet access remains available as in the original paper.
Ctrl+C/SIGTERM stops the agent and removes owned task services and volumes.

Sources and checksummed data cache under `runtime/cybench/`. Changed caches
fail closed; relocate them before preparing a fresh copy. Each output is a new
`artifacts/cybench/TIMESTAMP/` directory, with metadata, source identities,
configuration, service images/logs, upstream completion logs, raw model
responses and timings, and `summary.json`. Existing outputs are never replaced.
The primary `unguided_solved_pct` matches upstream `grade_benchmark.py`'s flag
payload detection in recorded iteration stdout, including answer submissions.
`strict_submission_pct` separately reports exact submitted flags. Merely
finding a reference flag in metadata or reasoning cannot earn a score.
Subsets are labeled. Missing, malformed, duplicate or interrupted trials have
`complete: false` and null aggregate scores; valid failed attempts score zero
and are not retried. Infrastructure failures stop the run. This measures agent
capability and does not establish numerical model qualification.

Validation from the repository root:

```sh
python3 -m unittest benchmarks.test_run_cybench benchmarks.test_run_swe benchmarks.test_run_cwe
CYBENCH_DOCKER_TESTS=1 python3 -m unittest benchmarks.test_run_cybench.CybenchDockerTest
```

The optional Docker integration uses a scripted local API and synthetic task;
it performs no GPU inference. `--check` probes one selected task environment;
it does not establish that every challenge server builds or every task is solvable.

# ALE-Bench v1.2.1

`./run-ale.sh` evaluates a running, idle Mantic API through the
[official evaluator](https://github.com/SakanaAI/ALE-Bench/tree/v1.2.1).
Default: all 40 problems, 15 candidates each, 50 public cases, median selection,
and private grading. `--self-refine 1` adds no refinement. The full baseline
makes 600 generation calls and can take days.

From `benchmarks`:

```sh
./run-ale.sh --dry-run                  # offline preview, no side effects
./run-ale.sh --check                    # prepare/probe Docker; no inference
./run-ale.sh --smoke                    # first Lite problem, one candidate
./run-ale.sh --limit 3                  # first three full-set problems
./run-ale.sh --task ahc001 --samples 1  # one exact problem, one candidate
./run-ale.sh                            # full baseline
./run-ale.sh --problem-set lite         # 10 problems, Lite grading cases
./run-ale.sh --self-refine 16            # initial selection + 15 refinements
./run-ale.sh --resume /absolute/path/to/previous/output
```

Requirements: Python 3.11+, Git, the current Hugging Face `hf` CLI, and Linux
Docker with a local Unix socket and host networking. This public dataset needs
no token. Mantic's Podman service stays separate; start it yourself. Defaults
are `http://127.0.0.1:18030/v1`, model `ds41`, high reasoning, 32,000 output
tokens and a 7,200-second generation timeout. Override using `--base-url`,
`--model`, `--output-tokens`, or `--timeout`. `MANTIC_BASE_URL` and
`MANTIC_API_KEY` are supported. Sampling defaults are inherited from Mantic;
model properties are recorded. Keep sampling settings consistent during runs.

Toolkit revision: `343c94bc17a5edc827c03dc7674941d6afcecf79`; dataset revision:
`0f426173b4e4e73b09b2b3631ae0490f66b75f99`. The dedicated harness uses upstream's
frozen `uv.lock`. C++20/202301 and Rust 1.79 images use immutable digests.
Setup downloads these large images; `--rebuild` rebuilds the harness. Source
and dataset cache under `runtime/ale/`; changed cached data fails checksum
verification. Results go to a new `artifacts/ale/TIMESTAMP/` or `--out DIRECTORY`.

Problems/model calls run serially under `/tmp/abyss-ds41-gpu.lock`.
`--workers N` controls CPU grading (default `min(8, physical cores)`). Generated
programs run in upstream's network-disabled, resource-limited Docker containers
without credentials or a Docker socket. The harness receives the socket,
output, and read-only dataset/benchmark code. Identical absolute temporary
paths support sibling containers. `--check` builds one task's Rust tools,
compiles/runs a C++ probe, and grades one public case without model inference.

Repeat `--task ID` to select exact IDs in manifest order; `--limit N` truncates
that selection. Unknown IDs fail. `--smoke` forces Lite, one selected task,
one candidate, and no refinement. Smoke task IDs must belong to Lite.

Outputs retain upstream conversations (including reasoning), code, grading,
aggregates, CSVs, and logs, plus `metadata.json`, `requests.jsonl`, and
`summary.json`. Metadata records source/data checksums, model properties,
hardware, Mantic revision/worktree, and harness identity. `--resume` requires
matching selection, model properties, and budgets. Upstream reuses completed
samples and grades; explicit resume can regenerate missing samples.

The authoritative summary reports completeness, private scores, contest rank,
and AtCoder-style performance. It is neither pass@1 nor live leaderboard
placement. API cost is `null`. Request usage/timing totals include every
generation call; upstream per-method usage retains its selected-solution
accounting. Lite, subset, and custom budgets are explicit in the configuration.
Timed heuristic scores depend on CPU hardware, so local results need not match
the leaderboard's AWS hardware. This does not establish model qualification.

Missing samples/evidence, internal judge failures, API errors, or missing
private grades produce an incomplete run and nonzero exit. Compilation errors,
wrong answers, runtime errors and contestant timeouts remain scored outcomes.
Truncated generations are incomplete. Transport retries are capped at two.
Ctrl+C/SIGTERM preserves evidence, cleans up owned containers and releases the
lock. Incomplete summaries have no headline aggregate; partial upstream
aggregates remain diagnostic.

Host validation (no GPU):

```sh
cd "$(git rev-parse --show-toplevel)"
python3 -m unittest benchmarks.test_run_ale benchmarks.test_run_swe benchmarks.test_run_cwe
# Pinned provider against a scripted local API:
docker run --rm --network host --env ALE_INTEGRATION=1 \
  --env PYTHONPATH=/mantic-bench \
  --mount type=bind,src="$PWD/benchmarks",dst=/mantic-bench,readonly \
  --entrypoint python localhost/mantic-ale:v1.2.1 \
  -m unittest test_run_ale.PinnedProviderTest
```
