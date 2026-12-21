# Mantic

Mantic runs **NemoChonk Nano 95B A7B** and **DeepSeek V4.1 Flash** on Linux.
Up to four conversations share an RTX 3090, a Radeon 8060S and host memory.
Both engines support streaming, tool calls, OpenAI chat completions and
Anthropic messages.

| Model | Draft model | Inputs | Session benchmarks |
| --- | --- | --- | --- |
| [NemoChonk Nano Preview and Derisked](#nemochonk-nano) | DMTP-5 | Text | [Preview GGUF](#nemochonk-nano-preview-session-throughput) |
| [DeepSeek Flash 1214](#flash-1214-iq2_xxs) and [1017](#flash-1017) | DSpark | Text and optional images | [Flash 1214](#flash-1214-iq2_xxs-session-throughput) · [Flash 1017](#flash-1017-single-request-baseline) |

[Setup](#setup) · [Download a model](#download-a-model) ·
[Memory allocation](#dynamic-kv-and-pool-allocation) · [Validation limits](docs/IMPLEMENTATION.md)

**DeepSeek numerical qualification failed on the dual-GPU configuration.**
See the [measured drift](docs/IMPLEMENTATION.md#numerical-checks) before using this build.

## Quick start

Install Git and Python 3.12 with `venv` and `pip`.
For a Git checkout, run
`git submodule update --init` from the repository root. The source archive
for v0.3.0 includes both pinned llama.cpp trees. To use it, run

```bash
sha256sum -c mantic-0.3.0.tar.gz.sha256
tar -xzf mantic-0.3.0.tar.gz
cd mantic-0.3.0
```

From the repository root, install the Python packages and create your local
configuration. This includes the Hugging Face downloader. For an existing
installation, rerun the pip command to add it.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
test -e mantic.yaml || cp mantic.example.yaml mantic.yaml
```

To try the API without GPUs or weights, run `./mantic serve --mock --port 18031`.
In another terminal, run `./mantic chat --port 18031 -p 'Hello'` for a scripted reply.
Press Ctrl+C in the server terminal to stop it.

## Setup

**Tested hardware** — Ryzen AI Max+ 395, Radeon 8060S, RTX 3090 (24 GB),
128 GB RAM and local NVMe. Allow space for the model, draft weights,
build, container images and caches. DeepSeek also needs a model pack.

On Linux x86_64, install rootless Podman with `keep-groups` support, NVIDIA
Container Toolkit and drivers for both GPUs. Check that `nvidia-smi` sees the RTX 3090 and your user
has access to `/dev/kfd` and `/dev/dri`. The container supplies CUDA and ROCm.

With Mantic stopped, build, test and install the engine, then open the model picker.

```bash
./tools/build.sh
./tools/test.sh
.venv/bin/python -m tools.install_build
./mantic.sh
```

### NemoChonk Nano

Press **`d`** in `./mantic.sh` and choose **NemoChonk Nano Derisked + DMTP-5**
to download, verify and start the model. The four Blackfrost shards load
directly. The download includes Strata’s shared DMTP-5 drafter. Your
configured `default_model` stays unchanged.

For headless setup, run the following from the repository root.

```bash
.venv/bin/python -m tools.restore_assets --model nemochonk-derisked
./mantic check --model nemochonk-derisked
./mantic serve --model nemochonk-derisked --detach
./mantic chat --model nemochonk-derisked -p 'Explain how a prefix cache works.'
```

Already have [Derisked](docs/NEMOCHONK.md#derisked-safetensors) or a
[Preview GGUF](docs/NEMOCHONK.md#start)? Choose **NemoChonk DMTP-5 companion only**
in the picker or run this command once for both models.

```bash
.venv/bin/python -m tools.restore_assets --model nemochonk-dmtp5
```

Derisked requires DMTP-5. Preview (`--model nemochonk`) uses DMTP-5 when
present and supports existing DFlash2 installations when it is absent.
Startup skips the drafter benchmark. See [drafter selection](docs/NEMOCHONK.md#automatic-drafter-selection)
for locations and verification. Stop a detached server with
`podman stop mantic` before switching models.

Both variants accept [`--quantize`](docs/NEMOCHONK.md#optional-s8_k-weights).
This converts selected BF16 target weights to Strata S8_K in memory at
startup, keeping the MXFP4 experts. It changes scores
and can change answers. The original weights remain the default on
every launch.

```bash
./mantic check --model nemochonk --quantize
./mantic serve --model nemochonk --quantize
```

The engine supports **four active sessions by default**, each with up to
262,144 tokens including the reply. Set `nemochonk_sessions` to 1–4 to
limit concurrency. Send the full history on each turn for prefix reuse.
While a new prompt is being read, the scheduler interleaves prompt work
with ongoing generation. It verifies candidates for active sessions
together on the target model. See [cache reuse and scheduling](docs/NEMOCHONK.md#concurrent-conversations).

### Download a model

1. Press **`d`** in `./mantic.sh` and choose a model.
2. Check the destination folders, remaining download and free space. Press
   **`y`** to download and verify each file. The companion-only download returns
   to the picker. For a model, Mantic prepares any required DeepSeek pack and
   calibration, starts the service and opens its dashboard.
3. When the dashboard says **Ready**, run `./mantic chat -p 'Hello'` in another
   terminal. Press `q` to leave the service running or `s` to stop it.

| Model | Quantization | Full text download | Headless restore flag |
| --- | --- | ---: | --- |
| NemoChonk Nano Derisked + DMTP-5 | MXFP4 | 64.4 GB | `--model nemochonk-derisked` |
| NemoChonk DMTP-5 companion only | Draft | 1.08 GB | `--model nemochonk-dmtp5` |
| Flash 1214 Uncensored | IQ2_XXS | 257.5 GB | `--1214` |
| Flash 1214 Standard | IQ2_XXS | 257.5 GB | `--1214-standard` |
| Flash 1214 Unsloth | UD-IQ1_M | 258.9 GB | `--1214-unsloth-iq1-m` |
| Flash 1214 Unsloth | UD-IQ2_XXS | 309.0 GB | `--1214-unsloth-iq2-xxs` |
| Flash 1214 Maya-S | IQ2_XXS | 314.9 GB | `--1214-maya-s` |
| Flash 1214 Maya-XS | IQ1_S | 282.4 GB | `--1214-maya-xs` |
| Flash 1017 Base | IQ2_XXS | 253.8 GB | none |
| Flash 1017 Small | IQ1_M | 236.2 GB | `--small` |
| Flash 1017 Coder | IQ2_XXS | 187.6 GB | `--coder` |

DeepSeek sizes include DSpark and the Engram table. The three 1017 builds can share
both. Mantic detects installed [vision files](docs/REFERENCE.md#images)
automatically. Set `mmproj_file` before downloading to fetch a missing
projector (about 1 GB extra).

To [add a compatible download](docs/REFERENCE.md#adding-a-download), edit
[`config/downloads.yaml`](config/downloads.yaml). Run
`.venv/bin/python -m tools.restore_assets --list` to check the catalog.
Reopen the download menu or use `.venv/bin/python -m tools.restore_assets --model NAME`.

To resume after an interruption, press `d` and choose the same model again.
Keep the hidden `.part` files in place. Mantic checks existing files and stops
on a mismatch. Move the file named in the error aside before retrying.
See `logs/setup.log` for details.

### Flash 1214 Unsloth and Maya

Choose a quantization with `d`, or press `a` to register a complete local
shard folder. Keep the [publisher's companion files](docs/REFERENCE.md#flash-1214)
in their original locations relative to that folder. Each quantization uses
its own Engram shards. The two quants from each publisher can share one drafter
and optional vision encoder.

Allow 600 MB per pack. Maya preparation also caches its native binary companions
as GGUFs, using up to 4.3 GB for text or 5.3 GB with images. Rebuild and install
the engine before using these models on an older checkout. See the
[validation limits](docs/IMPLEMENTATION.md#unsloth-and-maya-flash-1214).

For headless setup, use the same name throughout. The supported names are
`1214-unsloth-iq1_m`, `1214-unsloth-iq2_xxs`, `1214-maya-s` and `1214-maya-xs`.

```bash
model=1214-maya-xs
.venv/bin/python -m tools.restore_assets --model "$model"
.venv/bin/python -m tools.prepare_assets --model "$model"
./mantic check --model "$model"
./mantic serve --model "$model" --detach
```

### Flash 1214 IQ2_XXS

Choose one [AtomicChat source](docs/REFERENCE.md#flash-1214). At the pinned
revisions, Standard and Uncensored have identical SHA-256 hashes for the seven
IQ2_XXS shards, DSpark and the projector. Their `SHA256SUMS` files differ.
Downloading both uses two separate folders beside `model_dir`.

Mantic registers Standard as `1214-standard-iq2_xxs` and Uncensored as
`1214-iq2_xxs`. To choose another drive, set the corresponding entry under
`models:` in `mantic.yaml` to a dedicated `IQ2_XXS/` path before opening the
picker. Mantic leaves `default_model` unchanged.

Already have the bundle? Press `a` to register the folder with all seven
shards, including its own Engram. Its parent must contain `SHA256SUMS`
and `DeepSeek-V4.1-Flash-1214-DSpark.gguf`. For images, keep
`mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` alongside the drafter.
Flash 1214 runs independently of 1017.

### Flash 1017

Set `model_dir`, `small_dir`, `coder_dir` and `draft_dir` as needed in
[`mantic.yaml`](mantic.example.yaml) before downloading, or point them at
existing files. Press Enter on a local model to prepare and start it.

### Start the service

For headless setup, this example downloads and registers Flash 1214 Uncensored, then
starts it. Add `--verify-only` to the restore command to check existing
files without downloading or changing registrations.

```bash
.venv/bin/python -m tools.restore_assets --1214
.venv/bin/python -m tools.prepare_assets --model 1214-iq2_xxs
./mantic check --model 1214-iq2_xxs
./mantic serve --model 1214-iq2_xxs --detach
curl -fsS http://127.0.0.1:18030/health
./mantic chat -p 'Hello'
```

If the restore command reports an existing name, use that name with
`--model`. For 1017, use the restore flag in the table and pass
`--model base`, `--model small` or `--model coder` to the remaining model
commands. Stop the detached server with `podman stop mantic`.

[Model options](docs/REFERENCE.md#model-files) ·
[Technical reference](docs/REFERENCE.md) · [Release notes](RELEASE_NOTES.md) ·
[Validation](docs/IMPLEMENTATION.md) · [Task benchmarks](benchmarks/README.md)

## Dynamic KV and pool allocation

The following DeepSeek settings are enabled by default in `mantic.yaml`.
NemoChonk uses `max_context` up to its per-session limit and manages
cache growth automatically.

```yaml
max_context: 262144
dynamic_kv: true
dynamic_pool: true
```

- **Dynamic KV** maps attention cache space for the current prompt, including
  its cached prefix and guard positions, rounded up to 1,024 positions.
  Decode grows the mapping by up to 4,096 positions at a time. After a
  request, the engine releases excess blocks and retains reusable state.
- **Dynamic pool** lets the KV cache borrow GPU memory from the expert cache.
  Experts can use the space again when conversations shrink or leave.
  The startup log reports how many positions the GPU can back across all
  sessions. Longer conversations leave less room for experts and prefill.

`max_context` limits each conversation. For the [measurements below](#benchmarks)
we set it to `1048576`. The test machine could back **1,654,784 positions
combined**. Leave room for generated tokens, tool results and eight reserved
positions. To reserve a fixed shared capacity, set `dynamic_pool: false`
and specify `context_pool`. It defaults to `max_context` in that mode.
See [concurrent sessions](docs/REFERENCE.md#concurrent-sessions) for details.

## Benchmarks

### NemoChonk Nano Preview session throughput

#### Expert scheduling and MXFP4 after v0.3.0

[The Preview comparison against v0.3.0](docs/NEMOCHONK.md#preview-expert-scheduling-and-mxfp4-measurements)
used DMTP-5 on the RTX 3090 at 250 W and Radeon 8060S. Across 4K, 16K
and 32K prompts with one to four sessions, median prompt throughput
improved **22.7% in BF16** and **21.6% with `--quantize`**. Median
cached decode rose 3.6% and 3.9%, respectively. Rendered follow-ups
completed 3.2% and 5.7% more turns per minute.

In [two sampled coding replays](docs/NEMOCHONK.md#sampled-coding-turns-after-v030),
completed turns per minute rose **9.3–12.5% in BF16** and **10.1–13.7%
in S8_K**. Four S8_K sessions went from 32.92 to 37.43 turns/min and
from 248.5 to 258.8 aggregate decode tok/s. All exported target scores
matched v0.3.0 within each precision. The detailed results cover mixed
traffic and a small drop in median BF16 solo decode at 4K.

#### Prompt and decode improvements in v0.3.0

[The Preview optimization benchmark](docs/NEMOCHONK.md#preview-prompt-and-decode-measurements)
improved median fresh prompt throughput by **24.5% in BF16** and
**27.0% with `--quantize`** over the DMTP-5 build below. The 4K–32K
sweep covered one to four active sessions. Median cached decode rose
1.7% in both modes. Rendered follow-up turns per minute rose 2.6%
in BF16 and 3.1% with S8_K. On the separate sampled coding replay,
four S8_K sessions completed 33.03 turns/min, up from 30.84.

#### Earlier DMTP-5 comparison

On the RTX 3090 at 250 W and Radeon 8060S, DMTP-5 won calibration
with both target precisions. Single-session greedy decode on eight
prompts rose from **92.52 to 127.08 tokens/s** with `--quantize`. The
default BF16 target reached **108.43 tokens/s**. These are medians
of three passes with 128K configured. The four coding prompts were
about 4K each. The other four prompts were short. On the same inputs,
the fastest local Strata Ultra setting tested reached 98.92 tokens/s.
The targets use different weights and generated different answers.

The table uses a separate sampled agent benchmark with four configured
slots, one 4K prompt per active session, ten cached follow-ups with tool
results and three synchronized decode rounds. Rates are aggregate.
Each cell shows the previous DFlash2 build followed by the new DMTP-5
build using the same target precision.

| Active sessions | BF16 turns/min | S8_K turns/min | BF16 decode tok/s | S8_K decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.01 → 23.37 | 17.16 → 22.56 | 75.77 → 105.31 | 85.56 → 123.85 |
| 2 | 21.16 → 28.88 | 21.25 → 28.19 | 113.44 → 164.71 | 123.58 → 178.20 |
| 3 | 21.97 → 29.33 | 22.05 → 29.14 | 135.66 → 197.53 | 144.70 → 222.09 |
| 4 | 23.17 → 29.62 | 23.99 → 30.84 | 135.42 → unavailable | 146.51 → 250.63 |

In both four-session BF16 attempts, a short answer finished before the
last session began decoding in one round. The turns/min measurement
completed, but the three-round aggregate decode rate is unavailable.
In the separate 4K–32K traffic sweep, median cached decode improved
43% with BF16 and 48% with S8_K. Median fresh prefill was within 1% of
the previous rates. Some first-token times increased. For example, all
four S8_K agents received their first tokens in 14.63 seconds, up from
14.12. All 880 target score vectors per precision matched the previous
build exactly, including cache-boundary replay. See the [measurements,
Strata comparison and reproduction steps](docs/NEMOCHONK.md#preview-drafter-and-expert-transfer-measurements).

#### Earlier DFlash2 build and opt-in S8_K

The Preview GGUF with DFlash2 ran on the RTX 3090 at 250 W and the
Radeon 8060S. That build used engine `4024d355b9a0` and helper
`073573f43670`. Both modes used the same four coding prompts (4,083–4,147
tokens), ten cached follow-ups with tool results and three synchronized
decode rounds. Neither mode recorded a follow-up cache miss or a wait
for a session.

| Active sessions | Original turns/min | Default turns/min | S8_K turns/min | Original decode tok/s | Default decode tok/s | S8_K decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16.00 | 17.01 | 17.16 | 56.01 | 75.77 | 85.56 |
| 2 | 20.29 | 21.16 | 21.25 | 96.33 | 113.44 | 123.58 |
| 3 | 21.06 | 21.97 | 22.05 | 115.08 | 135.66 | 144.70 |
| 4 | 22.22 | 23.17 | 23.99 | 119.23 | 135.42 | 146.51 |

| Active sessions | Default first token, all sessions | S8_K first token, all sessions | Default prefill tok/s | S8_K prefill tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.47 s | 3.52 s | 1177.1 | 1160.7 |
| 2 | 7.18 s | 6.86 s | 1139.5 | 1192.8 |
| 3 | 10.83 s | 10.62 s | 1132.7 | 1154.9 |
| 4 | 14.41 s | 14.12 s | 1138.8 | 1162.5 |

The original column uses the three-run median below. Each new column
is one run, so small differences can reflect run-to-run variation.
Decode rates count tokens while every session is generating. Turns/min
includes prompt processing and the actual answers. For example, the
solo agent generated 1,751 tokens with the default weights and 2,102
with S8_K. Generation length affects the number of turns completed.

On 7,396 [teacher-forced positions](docs/NEMOCHONK.md#compare-original-and-quantized-scores),
S8_K matched the original top token 98.84% of the time. Mean KL was
0.00159 nats. The new default matched all 880 saved full-vocabulary
score vectors exactly. These results cover Preview only.

For solo greedy generation, the median across three passes over the
four cached prompts was **76.46 tok/s by default** and **87.90 tok/s
with S8_K**, up from 70.53 tok/s. This test configured a 128K window
and one active session.

On a separate repeated-text workload, S8_K improved cached decode
by 2.9–24.6% over the previous build across 1–4 sessions. Fresh
16K–32K prefill slowed by 5.7–6.3%. The default stayed within 0.5%
of the previous prefill rates at those lengths. See the [mixed and
long-context tests](docs/NEMOCHONK.md#mixed-and-long-context-tests)
for timings and limits.

#### Previous build across prompt lengths

Measured on 21 December 2026 with the previous Preview MXFP4_MOE GGUF build,
DFlash2 in automatic mode, engine `116db8608d60` and HIP library
`e98b95e5b718`. The RTX 3090 ran with a **250 W power limit** alongside
the Radeon 8060S.
The [Flash 1214 measurements](#flash-1214-iq2_xxs-session-throughput)
used 350 W. The models also use different tokenizers and can produce
different answer lengths. These figures cover the original Preview GGUF.

Each cell is the median of three independent engine runs. The
[benchmark](docs/NEMOCHONK.md#reproduce-the-preview-session-benchmarks)
replays the Flash 1214 coding tasks with the Tekken tokenizer. Each
session starts with a fresh prompt and makes ten cached follow-ups with
tool results. Sampling uses temperature 1, top-k 64, top-p 0.95, min-p 0,
seed 1017 and up to 192 generated tokens per turn.

- **Time to first token** runs from the first submission until every
  session receives a token. It excludes model load and HTTP overhead.
- **Prefill tok/s** divides the total fresh prompt tokens by that interval.
- **Decode tok/s** counts tokens only while all sessions are generating.
  It combines the overlapping intervals of three additional synchronized
  cached rounds, weighted by duration.

**4K** (4,083–4,147 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 4.20 s | 972.4 | 56.01 |
| 2 | 7.35 s | 1112.5 | 96.33 |
| 3 | 11.08 s | 1106.9 | 115.08 |
| 4 | 14.81 s | 1108.4 | 119.23 |

**60K** (59,924–60,053 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 51.77 s | 1159.3 | 68.27 |
| 2 | 106.83 s | 1123.9 | 88.27 |
| 3 | 160.32 s | 1122.7 | 109.99 |
| 4 | 213.48 s | 1124.0 | 117.41 |

**128K** (130,896–131,164 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 119.21 s | 1098.1 | 53.59 |
| 2 | 240.91 s | 1087.2 | 89.93 |
| 3 | 367.69 s | 1068.3 | 89.64 |
| 4 | 490.42 s | 1068.4 | 101.42 |

**240K** (245,372–245,851 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 240.56 s | 1022.0 | 56.45 |
| 2 | 486.90 s | 1009.8 | 68.17 |
| 3 | 741.28 s | 994.7 | 78.19 |
| 4 | 1028.40 s | 955.6 | 83.39 |

**Completed turns per minute** include prompt reads, queueing, cache
reuse and generation from the first submission to the last completion.
The extra synchronized rounds are excluded. Of 1,320 timed turns,
1,068 reached the 192-token limit and counted as completed generations.
The test replays tool results without running commands or grading answers.

| Fresh prompt | 1 session | 2 sessions | 3 sessions | 4 sessions |
| --- | ---: | ---: | ---: | ---: |
| 4K | 16.00 | 20.29 | 21.06 | 22.22 |
| 60K | 6.87 | 7.51 | 7.81 | 8.02 |
| 128K | 4.01 | 4.43 | 4.36 | 4.36 |
| 240K | 2.26 | 2.32 | 2.31 | 2.24 |

At 4K, four sessions completed **39% more turns per minute** than one.
At 128K and 240K, two sessions completed the most turns. Answer length
also varied by task. At 128K the first two tasks generated 2,112 and
618 tokens respectively over their eleven timed turns.

At 240K with four sessions, 87% of the timed interval elapsed before
every session had a first token. The longest gap between consecutive
output tokens during timed turns was 110 ms at 4K, 116 ms at 60K,
136 ms at 128K and 147 ms at 240K. All 1,200 timed follow-ups and
360 synchronized requests reused cache.

The 240K starting length leaves room for follow-ups in the 262,144-token
window. The longest prompt reached 256,314 tokens. The 512K and 1M
DeepSeek workloads exceed this engine's context limit.
See the [score checks and limits](docs/NEMOCHONK.md#installed-build-checks-on-21-december-2026).

### Flash 1214 IQ2_XXS session throughput

Measured on 15 December 2026 with the local v0.1.0 source build
(engine `843b3b6fd53d`, HIP `e77fd464fe9f`), the 1214 GSQ-RCO IQ2_XXS
bundle and its DSpark drafter. The RTX 3090 ran at a 350 W power limit
alongside the Radeon 8060S with 100 GiB for host experts. Both dynamic
allocation settings were enabled with `max_context: 1048576`. The build
excludes the throughput experiments.

Each cell is the median of three independent runs. Each session starts with
a fresh coding prompt and makes ten cached follow-ups with tool results.
Sampling uses temperature 1, top-k 64, top-p 0.95, seed 1017 and up to
192 generated tokens per turn.

- **Time to first token** runs from the first submission until **every fresh
  session** receives a token. It excludes model load and HTTP overhead.
- **Prefill tok/s** divides the total fresh prompt tokens by that interval,
  including queueing and any concurrent decode work.
- **Decode tok/s** is the aggregate rate while all sessions are generating.
  It combines the overlapping intervals of three additional synchronized
  cached rounds, weighted by duration.

**4K** (4,026–4,082 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 6.38 s | 639.8 | 57.71 |
| 2 | 9.67 s | 843.5 | 64.62 |
| 3 | 14.07 s | 865.8 | 66.69 |
| 4 | 18.82 s | 862.3 | 66.81 |

**60K** (59,199–59,954 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 32.50 s | 1838.1 | 50.65 |
| 2 | 57.01 s | 2094.9 | 56.74 |
| 3 | 79.97 s | 2243.1 | 61.35 |
| 4 | 110.13 s | 2166.3 | 62.89 |

**128K** (130,433–130,772 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 69.25 s | 1883.4 | 51.66 |
| 2 | 124.51 s | 2097.7 | 59.07 |
| 3 | 181.20 s | 2162.1 | 61.81 |
| 4 | 238.61 s | 2190.0 | 62.09 |

**256K** (261,056–261,335 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 139.74 s | 1870.0 | 50.12 |
| 2 | 265.89 s | 1964.6 | 53.19 |
| 3 | 394.82 s | 1984.7 | 58.43 |
| 4 | 539.02 s | 1938.6 | 58.67 |

**512K** (522,565 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 303.96 s | 1719.2 | 47.22 |

**1M** (1,039,727 fresh tokens per session)

| Sessions | Time to first token | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 768.18 s | 1353.5 | 43.96 |

**Completed turns per minute** include prompt reads, queueing, cache reuse
and generation from the first submission through the last completion.
All 1,260 timed follow-ups reused cache. The three synchronized rounds are
excluded from this metric.

| Fresh prompt | 1 session | 2 sessions | 3 sessions | 4 sessions |
| --- | ---: | ---: | ---: | ---: |
| 4K | 9.10 | 12.33 | 12.40 | 12.54 |
| 60K | 6.68 | 8.07 | 8.47 | 8.45 |
| 128K | 4.80 | 5.57 | 5.97 | 5.98 |
| 256K | 3.20 | 3.49 | 3.55 | 3.51 |
| 512K | 1.75 | — | — | — |
| 1M | 0.78 | — | — | — |

At 256K, three and four sessions completed about 3.5 turns/min. The DeepSeek engine
reads fresh prompts one at a time, pausing active decoders during each
read. The longest observed gaps between output tokens were 81.5 s at 60K,
178.6 s at 128K and 411.3 s at 256K. These measurements cover throughput.
See the [numerical checks](docs/IMPLEMENTATION.md#numerical-checks) for the limits on output fidelity.

### Flash 1017 single-request baseline

Each result is one uncached request after warm-up, with 256 output tokens, reasoning
off and temperature 0. First text measures time to visible output, excluding model
loading. Tok/s measures decoding speed.

| Prompt tokens | DS4.1 first text | DS4.1 tok/s |
| ---: | ---: | ---: |
| 1,024 | 2.85 s | 55.0 |
| 4,096 | 5.45 s | 53.9 |
| 8,192 | 7.37 s | 54.3 |
| 16,384 | 10.91 s | 51.7 |
| 32,768 | 17.51 s | 46.1 |
| 65,536 | 32.22 s | 45.4 |
| 131,072 | 61.61 s | 47.2 |
| 245,760 | 120.43 s | 50.9 |
| 262,144 | 147.15 s | 41.4 |
| 524,288 | 297.79 s | 41.0 |
| 786,432 | 484.72 s | 40.9 |
| 1,048,312 | 698.42 s | 41.3 |

We tested `GSQ-RCO IQ2_XXS` with DSpark drafting.
The last four rows use DeepSeek’s 1,048,576-token window. The longest prompt
leaves 256 tokens for output and eight reserved tokens.
[Benchmark instructions](docs/IMPLEMENTATION.md#context-benchmarks).

## Credits

Thanks to the maintainers of [Abyss](https://github.com/zephel01/Abyss),
[Project Maya](https://github.com/mw00/project-maya), Strata, ds4, llama.cpp/GGML
and ExLlama, and to ISTA-DASLab, Lucebox and Huihui for the models and optional overlay.

[Source revisions](sources.lock.yaml) · [Third-party notices](THIRD_PARTY_NOTICES.md)
