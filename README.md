# Mantic

Mantic's DeepSeek engine runs **DeepSeek V4.1 Flash 1214** and **Flash 1017** on Linux.
Up to four conversations share an RTX 3090, a Radeon 8060S, host RAM and NVMe. The API supports OpenAI chat completions and Anthropic
messages, including streaming and optional image inputs.

The second engine serves [NemoChonk Nano with DFlash2](docs/NEMOCHONK.md)
for up to four concurrent text conversations. Select `nemochonk` for the
Preview GGUF or [`nemochonk-derisked`](docs/NEMOCHONK.md#derisked-safetensors)
for the four Derisked safetensors shards. Both appear in `./mantic.sh`
and work with `./mantic serve --model NAME` and the same DFlash2 companion.

[Download a model](#download-a-model) · [Memory allocation](#dynamic-kv-and-pool-allocation) ·
[Session benchmarks](#benchmarks) · [Validation limits](docs/IMPLEMENTATION.md)

**DeepSeek numerical qualification failed on the dual-GPU configuration.**
See the [measured drift](docs/IMPLEMENTATION.md#numerical-checks) before using this build.

## Quick start

Install Git and Python 3.12 with `venv` and `pip`. For a Git checkout, run
`git submodule update --init` from the repository root. The source archive
attached to the release includes both pinned llama.cpp trees. To use it, run

```bash
sha256sum -c mantic-0.2.0.tar.gz.sha256
tar -xzf mantic-0.2.0.tar.gz
cd mantic-0.2.0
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
128 GB RAM and local NVMe. Allow space for the [model](#download-a-model),
its pack, the build, container images and caches.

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

### Download a model

1. Press **`d`** in `./mantic.sh` and choose a model.
2. Check the destination folders, remaining download and free space. Press
   **`y`** to download and start. Mantic verifies each file, builds the pack,
   calibrates prefill if needed, starts the service and opens its dashboard.
3. When the dashboard says **Ready**, run `./mantic chat -p 'Hello'` in another
   terminal. Press `q` to leave the service running or `s` to stop it.

| Model | Quantization | Full text download | Headless restore flag |
| --- | --- | ---: | --- |
| Flash 1214 Uncensored | IQ2_XXS | 257.5 GB | `--1214` |
| Flash 1214 Standard | IQ2_XXS | 257.5 GB | `--1214-standard` |
| Flash 1214 Unsloth | UD-IQ1_M | 258.9 GB | `--1214-unsloth-iq1-m` |
| Flash 1214 Unsloth | UD-IQ2_XXS | 309.0 GB | `--1214-unsloth-iq2-xxs` |
| Flash 1214 Maya-S | IQ2_XXS | 314.9 GB | `--1214-maya-s` |
| Flash 1214 Maya-XS | IQ1_S | 282.4 GB | `--1214-maya-xs` |
| Flash 1017 Base | IQ2_XXS | 253.8 GB | none |
| Flash 1017 Small | IQ1_M | 236.2 GB | `--small` |
| Flash 1017 Coder | IQ2_XXS | 187.6 GB | `--coder` |

Sizes include DSpark and the Engram table. The three 1017 builds can share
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

The following settings are enabled by default in `mantic.yaml`.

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
