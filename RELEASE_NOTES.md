# Mantic v0.2.0

Mantic v0.2.0 expands DeepSeek V4.1 Flash 1214 support on Linux workstations
with an RTX 3090 and Radeon 8060S.

- Download AtomicChat Standard IQ2_XXS, Unsloth UD-IQ1_M and UD-IQ2_XXS, and
  Maya-S IQ2_XXS and Maya-XS IQ1_S through the terminal picker or headless
  restore. The pinned catalog also includes AtomicChat Uncensored and the three
  Flash 1017 builds.
- Prepare packs using each layout's own Engram shards. The engine can read
  Q5_K Engram rows and Q8_0 DSpark feature projections.
- Convert Maya's drafter and optional vision companions to GGUF during
  preparation. Mantic detects installed vision files automatically.

## Installation

Download `mantic-0.2.0.tar.gz` and `mantic-0.2.0.tar.gz.sha256` from the
release assets. This source archive includes both pinned llama.cpp trees.
Verify the checksum and follow the [quick start](README.md#quick-start).
For Git checkouts, initialize both submodules before building.

Press `d` in `./mantic.sh` to download a model or `a` to register a complete
local shard folder. See the [Flash 1214 setup](docs/REFERENCE.md#flash-1214)
for companion file locations and headless commands.

## Validation and limits

Host validation passed 686 Python tests, 37 native tests, and the HIP
compatibility check. Earlier hardware checks exercised all four Unsloth and
Maya layouts using partial model data. The full Unsloth UD-IQ2_XXS model
also passed source verification, packing, and prefill calibration with DSpark.

The new Unsloth and Maya layouts remain unqualified. The previously measured
dual-GPU numerical qualification failure still applies to the AtomicChat
configuration tested. See the [implementation status](docs/IMPLEMENTATION.md)
for the tested builds and limits.
