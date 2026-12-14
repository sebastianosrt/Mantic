# Mantic

Mantic serves **DeepSeek V4.1 Flash 1017** locally on Linux, tuned for AMD Strix Halo
and an NVIDIA RTX 3090. It supports OpenAI-compatible chat completions and
Anthropic messages.

DeepSeek splits inference across both GPUs, RAM and NVMe. Up to four conversations
share a 262,144-token pool by default.

## Quick start

Use Git to include both submodules. Install Python 3.12 with `venv` and `pip`.

```bash
git clone --depth 1 --branch v0.1.0 --recurse-submodules --shallow-submodules https://github.com/sebastianosrt/Mantic.git
cd Mantic
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
test -e mantic.yaml || cp mantic.example.yaml mantic.yaml
```

To try the API without GPUs or weights, run `./mantic serve --mock --port 18031`.
In another terminal, run `./mantic chat --port 18031 -p 'Hello'` for a scripted reply.
Press Ctrl+C in the server terminal to stop it.

## Setup

**Tested hardware** — Ryzen AI Max+ 395, Radeon 8060S, RTX 3090 (24 GB),
128 GB RAM and local NVMe. Allow **254 GB for the DeepSeek base weights**,
plus space for the build, container images and caches.

On Linux x86_64, install rootless Podman with `keep-groups` support, NVIDIA
Container Toolkit and drivers for both GPUs. Check that `nvidia-smi` sees the RTX 3090 and your user
has access to `/dev/kfd` and `/dev/dri`. The container supplies CUDA and ROCm.

Build, test and install from the repository root with Mantic stopped.

```bash
./tools/build.sh
./tools/test.sh
.venv/bin/python -m tools.install_build
```

Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
and download the base model and drafter.

```bash
.venv/bin/python -m tools.restore_assets
```

If you already have the weights, set `model_dir` and `draft_dir` in `mantic.yaml`
(see the [example](mantic.example.yaml)) and add `--verify-only` to the command above.

Run **`./mantic.sh`** to select, prepare and monitor a model. For headless setup, use the commands below.

```bash
.venv/bin/python -m tools.prepare_assets
./mantic check
./mantic serve --detach
curl -fsS http://127.0.0.1:18030/health
./mantic chat -p 'Hello'
```

Stop the detached server with `podman stop mantic`.

[Model options](docs/REFERENCE.md#model-files) ·
[Technical reference](docs/REFERENCE.md) · [Release notes](RELEASE_NOTES.md) ·
[Validation](docs/IMPLEMENTATION.md) · [Task benchmarks](benchmarks/README.md)

## Benchmarks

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
