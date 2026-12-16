# Mantic v0.1.0

This local source release adds **DeepSeek V4.1 Flash 1214 GSQ-RCO IQ2_XXS**
alongside Flash 1017. It targets a Linux workstation with an RTX 3090,
Radeon 8060S, 128 GB RAM and local NVMe.

- Load the seven 1214 shards, including the Engram in shard three, with the
  matching DSpark drafter. The optional BF16 projector enables image inputs.
- Register a bundle in the terminal picker. It removes deleted model
  folders from the list while preserving incomplete downloads and
  inaccessible directories.
- Share GPU memory between KV and experts as up to four sessions grow.
  Both `dynamic_kv` and `dynamic_pool` are enabled by default.
- Serve OpenAI-compatible chat completions and Anthropic messages with
  streaming. The throughput experiments are excluded from this build.

## Installation

The local archive includes both pinned llama.cpp dependency trees.
Verify the accompanying SHA-256 checksum and follow the [quick start](README.md#quick-start).
The archive contains source only. In this checkout, [download a model](README.md#download-a-model)
with `d` in `./mantic.sh` or add an existing model folder with `a`.
The mock API runs without weights or GPUs.

## Validation and limits

The release build passed 660 Python tests, 36 host tests and 39 GPU tests.
The live 1214 API handled a fresh request, a cached follow-up and an image.
The [session tables](README.md#benchmarks) cover one session through 1M
and two to four sessions through 256K per session, with three runs per
configuration.

**Numerical qualification failed.** The two CUDA-only controls matched
byte for byte. All three dual-GPU runs exceeded the mean KL limit against
the control. One also exceeded the NLL increase limit. The source archive
is for local evaluation. See the [numerical results](docs/IMPLEMENTATION.md#numerical-checks).

See the [verification record](docs/IMPLEMENTATION.md) and
[upstream notices](THIRD_PARTY_NOTICES.md).
