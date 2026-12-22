# Implementation status

The source release targets Linux x86_64, CUDA `sm_86` and HIP
`gfx1151`. See the [quick start](../README.md#quick-start) for installation.
Both dynamic allocation settings are enabled. The DeepSeek engine uses the
scheduler from before the throughput experiments and the 1214 drafter
changes. There is no throughput preset.

## NemoChonk Nano

The [NemoChonk engine](NEMOCHONK.md) loads the Preview GGUF or the four
Derisked safetensors shards. Both run with the shared
[DMTP-5 drafter](NEMOCHONK.md#automatic-drafter-selection).
Preview also supports DFlash2 when DMTP-5 is absent. The native engine
uses separate target kernels, draft weights, a Tekken tokenizer and a
scheduler for up to four sessions.

The [release checks](NEMOCHONK.md#v030-validation) cover both models
with DMTP-5. The [session benchmarks](../README.md#nemochonk-nano-preview-session-throughput)
use the original Preview GGUF. The [post-release expert scheduling and
MXFP4 checks](NEMOCHONK.md#preview-expert-scheduling-and-mxfp4-measurements)
cover Preview with DMTP-5, including cache resizing and full score
comparisons against v0.3.0 in both precisions.
The [22 December correctness checks](NEMOCHONK.md#preview-correctness-checks-on-22-december-2026)
cover cancelled extensions, concurrent score comparisons, nonstandard
chunk sizes and CUDA and HIP agreement on mixed expert groups.
The [prompt and decode measurements](NEMOCHONK.md#preview-prompt-and-decode-measurements)
cover 4K–32K traffic with DMTP-5, the DFlash2 comparison at 4K and
default sampling during sustained arrivals.
[Earlier drafter and transfer measurements](NEMOCHONK.md#preview-drafter-and-expert-transfer-measurements)
cover exact scores, sampled turns and prompt arrivals. The four-session
BF16 sampled test lacked simultaneous decode in one of its three rounds.
See [the earlier installed build checks](NEMOCHONK.md#installed-build-checks-on-21-december-2026)
and [Preview S8_K validation](NEMOCHONK.md#optimized-preview-build).
Four simultaneous full 262,144-token windows remain unqualified.

## Unsloth and Maya Flash 1214

On 18 December 2026 the full Unsloth UD-IQ2_XXS model passed source
verification and packing with the pinned BF16 DSpark file. Engine
`ad915d5feaba` completed two calibration runs each at 4,114 and 32,536
prompt tokens, generating 64 tokens per run with DSpark active. Calibration
recorded three expert type pairs. The CPU vision loader reached
`READY 5120 deepseek41v` with the full projector.

The following checks on [all four layouts](REFERENCE.md#flash-1214) used
partial model data on 17 December 2026. **None is fully qualified.**
The throughput and numerical results in later sections apply only to
the builds and weights named there.

* The build with engine SHA-256 prefix `ad915d5feaba` passed the HIP mapping
  check, 684 Python tests with the Unsloth tokenizer, 37 native host tests
  and two focused CUDA tests. The mock API passed health and streaming checks.
* Compared the 28 distinct file pins with the two repository revisions.
  Verified all 22 shard headers, tensor ranges against published sizes,
  split order, and Engram coverage. The downloader verified the full
  Unsloth metadata-only shards and both Maya JSON manifests by SHA-256.
* Ran pack preparation and native loader checks with real headers and sparse
  placeholders for unavailable tensor data. All four layouts loaded DSpark
  and reached `READY` at 4,096 context on the RTX 3090 with reduced memory
  budgets. Both CPU vision loaders reported `READY 5120 deepseek41v`.
  The Maya vocabulary triggered three mtmd warnings about FIM token types.
* Checked both Maya tensor directories. The converted drafter's 78 tensors
  and projector's 298 tensors matched the names and shapes in the Unsloth
  GGUF headers. Samples of Q8_0 and IQ2_XXS blocks, BF16 weights and widened
  F32 values matched the Maya inputs exactly. Six sampled vision tensors
  also matched the corresponding Unsloth data, including both halves of
  the fused gate and up projection.
* The CUDA Q5_K Engram test matched ggml's FP16 results exactly at six row
  counts from 1 through 6,144. The Q8_0 feature projection passed a synthetic
  five-column check across the three captured layers. Both publishers'
  tokenizers passed the server tests and produced calibration prompts.

Sparse checks do not verify full model payloads, generation, image
understanding, draft acceptance, performance or numerical fidelity. Run the
[hardware checks](QUALIFICATION.md#hardware-checks) with each complete model
before drawing conclusions about those properties.

## Release verification on 15 December 2026

| Check | Result |
| --- | --- |
| Source build | Python 3.12 and the pinned Podman image. Both dependency trees verified without Git metadata. Engine, HIP library and CPU image encoder built and installed |
| Host validation | HIP compatibility, 660 Python tests with the 1214 tokenizer and 36 native host tests passed |
| GPU validation | All 39 native GPU tests passed, including F16 and BF16 drafter tests |
| Model files | Reused an existing 1214 IQ2_XXS pack with verified source records, including the dedicated Engram, DSpark and BF16 projector |
| Calibration | Eight expert type pairs measured and accepted by the engine |
| Live API | Health passed. Two lookups returned 74 and 148. The second reused 1,311 of 1,325 prompt tokens. The model identified a black test image and the server shut down cleanly |
| Session throughput | All 18 combinations of prompt length and concurrency completed three times, with 1,764 measured generations and no follow-up cache misses |

The tests used the RTX 3090 and Radeon 8060S. The measured SHA-256
prefixes are `843b3b6fd53d` for the engine, `e77fd464fe9f` for the HIP
library and `2935102e06c4` for the image encoder. The build still emits
warnings including unchecked HIP return values. This run used the local
weights and existing pack. Fresh downloads and other checkpoints were
outside the test.

## Numerical checks

We scored the last 32 tokens of four fixed 4K coding prompts with
tool results, giving 128 full-vocabulary positions in one length slice.
Each run used a fresh process. Prefix reuse and speculation were disabled
for scoring. Two CUDA-only controls with reproducible prefill produced
byte-identical logits. Three runs used the default dual-GPU scheduling
and accepted eight-pair calibration.

Both overall and per-slice limits are mean KL at most 0.001 and mean
NLL increase at most 0.01. Positive NLL changes indicate higher loss.

| Comparison | Mean KL | Mean NLL change | Pass |
| --- | ---: | ---: | :---: |
| CUDA control vs repeat | 0 | 0 | Yes |
| CUDA control vs dual-GPU run 1 | 0.017828 | +0.033941 | No |
| CUDA control vs dual-GPU run 2 | 0.018067 | +0.002516 | No |
| CUDA control vs dual-GPU run 3 | 0.020387 | +0.001551 | No |
| Dual-GPU run 1 vs 2 | 0.011752 | −0.031425 | No |
| Dual-GPU run 1 vs 3 | 0.013542 | −0.032390 | No |
| Dual-GPU run 2 vs 3 | 0.014151 | −0.000965 | No |

**Numerical qualification failed.** The observed drift persists with
the throughput experiments excluded. These comparisons do not isolate
its cause. No long-context numerical qualification is claimed. The
archive is intended for local evaluation.

## Session benchmarks

The [1214 tables](../README.md#benchmarks) measure the native engine
after loading, on a Ryzen AI Max+ 395 with 128 GB RAM, local NVMe, a
350 W RTX 3090 and the Radeon 8060S. Set `max_context: 1048576`,
`dynamic_kv: true` and `dynamic_pool: true`, with a 100 GiB host
expert tier. Start with the service stopped and an accepted calibration.
Follow the [hardware checks](QUALIFICATION.md#hardware-checks).

Generate one file per length and reuse it across processes. From the
repository root, use the prepared 1214 model as the configured default.

```bash
tokenizer="$(.venv/bin/python -c 'import mantic_config as m; print(m.load()["tokenizer"])')"
mkdir -p artifacts/sessions
for n in 4096 60000 131072 262144 524288 1043000; do
    tasks=(write edit heredoc recall)
    if (( n > 262144 )); then tasks=(write); fi
    .venv/bin/python -m tools.make_ds41_long_fixtures prompts \
        --tokenizer "$tokenizer" --lengths "$n" --tasks "${tasks[@]}" \
        --tool-results --out "artifacts/sessions/$n.json"
done
```

The first N tasks supply the N concurrent prompts. The generator reads
repository sources, so changes to the checkout can change prompt lengths
and token IDs. The longest frozen prompt used 1,039,727 tokens to leave
room for replies, tool results and reserved positions. Its KV mapping
reached the full 1,048,576 positions during follow-ups.

Inside the pinned GPU container, with the shared lock held on the host,
use the resolved configuration JSON for the installed build, a fresh
output directory for every process, and `levels=1,2,3,4` through 256K
or `levels=1` above it. Keep the resolved configuration private.

```bash
python -m tools.bench_ds41_sessions --config "$config" --prompts "$manifest" \
    --out "$run" --sessions "$levels" --max-new 192 --closed-loop \
    --decode-rounds 3 --record-power-limit
```

Launch three independent processes per context length. For each length,
pass all three `sessions.json` files to
`.venv/bin/python -m tools.assess_ds41_sessions --table`. Check that the
calibration is accepted, the build and fixtures match, and each
synchronized round has a common interval. We also sampled the NVIDIA
power limit every eight seconds. It remained at 350 W.

The fresh requests start together. Subsequent requests begin as soon as
their own previous reply ends. A stop token or reaching the output limit
counts as a completion. Tool results are fixed text. No generated code is
executed. In the three extra rounds, each client starts together and only
tokens between the latest first token and earliest last token count
toward aggregate decode speed. The single-session case uses the same
interval rule.

## Context benchmarks

These earlier single-request measurements used the 1017 model.

The [README results](../README.md#benchmarks) were measured on DeepSeek V4.1 Flash
1017 (GSQ-RCO IQ2_XXS) with DSpark drafting before the source cleanup. To run
the same workload, select 1017 with `./mantic serve --model base` and the default
262,144-token setting. Run `.venv/bin/python -m tools.bench_context` in another
terminal, then stop the service.

For the longer prompts, set `max_context: 1048576` in `mantic.yaml` and restart
the 1017 service. Run this command in the second terminal.

```bash
.venv/bin/python -m tools.bench_context --lengths 262144 524288 786432 1048312
```

The allocation policy has changed since those measurements. The final prompt plus 256 output tokens and eight reserved tokens fills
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
