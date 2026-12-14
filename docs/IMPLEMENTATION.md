# Implementation status

Mantic v0.1.0 targets Linux x86_64, CUDA `sm_86` and HIP `gfx1151`.
The [quick start](../README.md#quick-start) describes the supported installation.
The release builds the DeepSeek engine, the HIP expert library and the CPU
image encoder. Hardware testing covered the documented GPU pair.

## Release verification on 14 December 2026

| Check | Result |
| --- | --- |
| Clean Git checkout | Both pinned submodules fetched, Python 3.12 environment installed and dependency check passed |
| Native build and install | DeepSeek engine, CPU image encoder and HIP library built and installed |
| Host validation | HIP compatibility, 632 Python tests with the DeepSeek tokenizer, and 35 native host tests passed |
| Mock API | Health, non-streaming completion and streaming CLI chat passed |
| Assets | Download selections tested with Hugging Face dry runs. Seven existing base assets verified using their local SHA-256 records |
| Real DeepSeek request | The base IQ2_XXS model started at 262,144 tokens with CUDA and the Radeon expert lane active. Health reported version 0.1.0. The model returned 42 for 19 + 23. The server stopped and released the GPU |
| Portability | The test clone stayed clean after setup and shutdown |

The build used the pinned Podman image. The container recipe also built
with cached layers. Compiler warnings remain, including unchecked HIP
return values and possible diagnostic string truncation. No fresh download
of all weights was performed. The test reused an existing pack.

## Context benchmarks

The [README results](../README.md#benchmarks) were measured on DeepSeek V4.1 Flash
1017 (GSQ-RCO IQ2_XXS) with DSpark drafting before the source cleanup. To run
the same workload on the current checkout, start `./mantic serve` with the default
262,144-token setting. Run `.venv/bin/python -m tools.bench_context` in another
terminal, then stop the service.

For the longer DeepSeek prompts, set `max_context: 1048576` in `mantic.yaml`,
leave `context_pool` and `dynamic_pool` at their defaults, and restart `./mantic serve`.
Run this command in the second terminal.

```bash
.venv/bin/python -m tools.bench_context --lengths 262144 524288 786432 1048312
```

The larger window reserves more GPU memory at startup, which can affect decode
speed. The final prompt plus 256 output tokens and eight reserved tokens fills
the entire 1,048,576-token window.

The [benchmark](../tools/bench_context.py) warms the model with 512 prompt tokens,
then sends one request at a time in order of increasing length. Each prompt contains
Python excerpts from this repository and asks for a guide to testing a streaming API.
The excerpts depend on the checkout. The client repeats them as needed to reach
the requested token count including the chat template.
The client times the request until the first non-whitespace answer text. The engine
reports the decode rate in `timings.predicted_per_second`. The client checks the
prompt length and rejects cached prompts.

These single runs measure latency and throughput. They do not establish answer
quality, numerical fidelity or sustained performance under concurrent load.
Small, Coder, the overlay and image inputs were outside the benchmark.

See the [qualification procedure](QUALIFICATION.md) for the checks and their limits.
Historical results in the [technical reference](REFERENCE.md) describe specific development builds.
They do not certify every model, context length or inference mode in this release.
