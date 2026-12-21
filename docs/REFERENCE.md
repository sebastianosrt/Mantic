# Mantic technical reference

See the [quick start](../README.md#quick-start) for installation. Historical measurements
below describe individual development builds. See [release validation](IMPLEMENTATION.md)
for tested configurations. For NemoChonk see [setup and downloads](NEMOCHONK.md#start),
[DMTP-5 selection](NEMOCHONK.md#automatic-drafter-selection) and
[optional quantization](NEMOCHONK.md#optional-s8_k-weights).

[Engine profile](#engine-profile) · [Model files](#model-files) ·
[Configuration](#configuration-and-operation) ·
[Images](#images) · [Concurrent sessions](#concurrent-sessions)

## Optional host tuning

Linux memory compaction can cause stalls when the GPU shares large regions of
host RAM. Start with the system defaults. To inspect the current settings,
run `python3 tools/ds41_host.py status`. The optional `apply` and `protect` actions
change system-wide settings persistently and require root. Use `restore` to
reverse those changes. Keep serving idle during changes.

## Engine profile

The DeepSeek engine profile controls GPU selection, memory allocation, expert execution,
prompt processing, speculative decoding and caching. The loader applies `ENGINE_ENV`
from [mantic_config.py](../mantic_config.py) and rejects overrides of these switches.
The `env` section supports [optional execution packs](EXECUTION_PACK.md),
[usage recording](#the-tiers-routing-profile) and the following sizing controls with their defaults.

`MANTIC_RAM_GB` (100), `MANTIC_RESERVE_MB` (2048), `MANTIC_CPU_LANE` (12), `MANTIC_DISK_READERS` (8),
`MANTIC_DS41_ENGRAM_CACHE_MB` (2048), `MANTIC_DS41_ENGRAM_GPU_MB` (320) and `MANTIC_DS41_PARK_MB` (2048, the host
memory of parked conversations: "Concurrent sessions" below). The loader itself adds the device
selection, the drafter's path, the prefill calibration (`runtime/calibration/<variant>.json`) and the tiers' warm-up
profile (`runtime/usage/prior.txt`) when those files exist.

The tables below say what each profile value does. The development tools run the engine on a resolved configuration
of their own, which is how one value is compared with another before the profile changes.

Two useful terms:

- **Prefill:** processing your input prompt before generating the answer.
- **Expert:** one of the model’s specialized neural networks. Mantic can hold expert weights in NVIDIA VRAM, system RAM, or on disk, and compute them on different processors.

For boolean switches, `"1"` generally enables and `"0"` disables. Some values are sizes, thresholds, or modes instead.

**Devices, memory, and expert execution**

| Variable and your value | What it does |
|---|---|
| `CUDA_VISIBLE_DEVICES: "0"` | Exposes CUDA device 0 to the process—your RTX 3090 in the intended setup. CUDA and HIP have separate device numbering. |
| `HIP_VISIBLE_DEVICES: "0"` | Exposes HIP device 0 to the process—your Radeon iGPU in the intended setup. This allows the HIP helper library to use it alongside CUDA. |
| `MANTIC_RAM_GB: "100"` | Sets the system RAM budget for the **expert weight tier** to **100 GiB**. This is not a limit on total process RAM; other buffers and caches consume additional memory. |
| `MANTIC_RESERVE_MB: "2048"` | Leaves **2 GiB of NVIDIA VRAM outside the expert pool** for runtime needs and headroom. It is a VRAM reservation, not system RAM. |
| `MANTIC_DISK_READERS: "8"` | Uses eight parallel expert reader threads during prefill. Each reads an expert’s weight components, allowing disk reads to overlap computation. |
| `MANTIC_IGPU: "1"` | Explicitly enables the iGPU expert lane, which reads weights directly from registered system RAM. Keeps it enabled even if calibration finds it slower than the CPU; initialization failure still falls back. |
| `MANTIC_CPU_LANE: "12"` | Configures 12 CPU worker threads for host expert computation and fallback. It does not mean 12 experts or 12 concurrent conversations. |
| `MANTIC_USAGE: "0"` | Disables loading and saving the persistent expert usage profile between engine sessions. In-process usage tracking still exists. |
| `MANTIC_DEFER: "0"` | Disables adding the host lane’s expert contribution one layer late. Contributions join at their normal layer. Deferral changes execution semantics. |
| `MANTIC_RAM_THP: "1"` | Requests transparent huge pages for eligible expert RAM allocations. Larger pages can reduce address-translation overhead; actual allocation depends on available huge pages and kernel behavior. |

Sources: [memory and lane implementation](../src/core/decode.cu).

**Prefill and iGPU kernels**

| Variable and your value | What it does |
|---|---|
| `MANTIC_IGPU_FUSED: "1"` | Allows supported iGPU expert batches to use fused WMMA kernels: gate/up projection and activation, followed by down projection. Unsupported cases use another path. |
| `MANTIC_NATIVE_F16_ROWS: "0"` | Disables the specialized native FP16 expert kernel for small prefill batches. A positive value specifies its maximum token rows per expert, capped at 32. |
| `MANTIC_PROMPT_SKIP_MIN: "0"` | Sets no additional minimum prompt length for the prompt-skip optimization. **It does not disable prompt skipping.** The optimization still requires enough old rows to be safely omitted from later layers. |
| `MANTIC_V41_MASK_PACKED: "1"` | Packs DS4.1's attention candidate masks as bits. The source notes that packing once failed a full-model quality gate, and the profile turned it on in November 2026 on the strength of short prompts only; it was then scored where the masks are in use (below, "Fidelity at agent lengths") and stays on with that evidence. |
| `MANTIC_PREFILL_UNIQUE_X: "1"` | Transfers each needed token activation once to the host/iGPU and maps expert rows back to it, avoiding duplicate activation transfers when several experts use the same token. |
| `MANTIC_PREFILL_IGPU_ASYNC: "1"` | Enables asynchronous iGPU prefill submission and completion, allowing its expert work to overlap NVIDIA computation and transfers. Requires supporting helper-library entry points. |
| `MANTIC_PREFILL_IGPU_IQ1M: "1"` | Allows IQ1_M-quantized experts to use the iGPU prefill lane. This matters because the model pack contains multiple expert formats. |
| `MANTIC_SPLIT_PROJECTION: "0"` | Disables the optional path that chooses different implementations for individual expert projections, including quantized matrix multiplication. Only has an effect in builds with projection-split support. |
| `MANTIC_PREFILL_HOST_COST: "1"` | Enables measured host completion costs to constrain how much prefill work is assigned to the CPU/iGPU side, reducing assignments that would make the NVIDIA side wait. |
| `MANTIC_PREFILL_EXECUTOR: balanced-v2` | Selects the adaptive prefill scheduler. It predicts transfer and compute costs, chooses which experts to send to the iGPU, adjusts batch sizes from observations, and backs off after stalls. |
| `MANTIC_PREFILL_EXECUTOR_MAX_TOKENS: "32768"` | Marks prefill requests above 32,768 input tokens as long requests. **With `balanced-v2`, it does not disable the executor:** it tightens the predicted per-job completion budget from 500 ms to 250 ms. Older executor modes use it as an eligibility cutoff. |
| `MANTIC_PREFILL_EXECUTOR_COOLDOWN_MAX_MS: "20000"` | After a severe iGPU stall, allows a bounded recovery probe at a subsequent request boundary once 20 seconds have elapsed. This does not interrupt a running stalled job or impose a request timeout. |
| `MANTIC_PREFILL_IGPU_WAIT_US: "2000"` | Allows up to **2 ms to acquire the host-side iGPU submission mutex** before refusing the submission. Applies to `balanced-v2` with supporting library code. It is not a GPU execution timeout. |
| `MANTIC_DS41_PREFILL_JOIN_CUT: "1"` | Where eligible, merges adjacent prefill chunks across the prompt-skip boundary, reducing repeated expert staging while preserving the required processing boundaries. |
| `MANTIC_DS41_PREFILL_TRIM_TAIL: "1"` | Avoids computing token rows that later layers no longer need, retaining the suffix necessary for attention and subsequent generation. Applies only when the checked DS4.1 geometry and execution conditions permit it. |

Sources: [prefill implementation](../src/core/prefill.cu), [adaptive scheduler](../src/prefill/executor_policy.hpp), [bounded mutex wait](../src/igpu/bounded_wait.hpp).

**Attention indexing**

The indexer selects which historical positions sparse attention should examine.

| Variable and your value | What it does |
|---|---|
| `MANTIC_DS4_IDX32_MMA: "0"` | Disables the older standalone opt-in for 32-head tensor-core index scoring. **It does not prevent tensor-core indexing when `INDEX_MODE=mma-refine` selects that path.** |
| `MANTIC_DS41_INDEX_MODE: mma-refine` | Uses tensor-core scoring for eligible ratio-2 batches, then FP32 refinement of potentially selection-sensitive scores. In prompts the ratio-1 layers (20, and the compact 24 to 36) are scored the same way, with selections identical to the exact kernels' (below). Batches of any other ratio use FP32 scoring. The source still labels the refinement approach experimental pending qualification. |
| `MANTIC_DS41_PREFILL_COMPACT: "1"` | For eligible later layers, scores only the retained attention candidate blocks instead of scoring every visible position and masking afterward. |

Sources: [index modes and eligibility](../src/kernels/cuda/attention_common.cu), [compact prefill scoring](../src/core/prefill.cu).

**Engram memory and I/O**

Engram is DS4.1’s token-history lookup component. Its caches are separate from the expert weight tier and conversation cache.

| Variable and your value | What it does |
|---|---|
| `MANTIC_DS41_ENGRAM_CACHE_MB: "2048"` | Budgets **2 GiB of system RAM** for cached raw Engram table rows, reducing repeated reads. Actual row capacity is rounded to a power of two; bookkeeping adds overhead. |
| `MANTIC_DS41_ENGRAM_GPU_MB: "320"` | Caps the Engram GPU projection cache and pipeline allowance at **320 MiB**: designed around a 300 MiB decoded projection plus a 20 MiB pipeline reserve. It does not move the complete Engram tables into VRAM. At least 20: a prompt's rows are always staged on the GPU. |

Mantic reads the Engram rows for a prompt in bounded windows that overlap GPU work.
It uploads each distinct row once per chunk and expands it to FP16 on the GPU.
`tests/cuda/engram_rows_test.cu` checks the IQ4_NL, Q5_K and Q6_K decoders
in `src/core/engram_rows.cuh` against ggml. Mantic allocates the two staging slots
on the first prompt and keeps them for later prompts.

Sources: [Engram implementation](../src/core/engram.cu), [GPU budget](../src/core/engram_pipeline.hpp).

**Speculative decoding, conversation caching, and diagnostics**

| Variable and your value | What it does |
|---|---|
| `MANTIC_DS4_DSPARK_CHAIN: "0.6"` | Keeps a proposed draft sequence while the **product of its token confidences** remains at least 0.6. For example, `0.9 × 0.9 × 0.9 = 0.729` passes, but adding `0.8` gives `0.5832`, below the threshold. The enabled cost policy can subsequently adjust the width. |
| `MANTIC_DS41_SAMPLE_BATCH: "1"` | Samples the target model’s speculative verification rows together, reducing repeated sampling launches and synchronization. It does not enable batching of separate user requests. |
| `MANTIC_DS41_VERIFY_BATCH: "1"` | Enables DS4.1’s batched speculative verification window path, processing proposed token positions together where supported. |
| `MANTIC_DS41_SPEC_COST: "2"` | Estimates the cost per accepted token by dividing total drafting and verification time by total tokens kept. It adjusts draft width and can bypass neural drafting when ordinary generation is faster. |
| `MANTIC_DS41_PREFIX_CACHE: "1"` | Enables additional in-memory prompt-prefix checkpoints so later requests sharing a compatible prefix can resume without processing that prefix again. Requires a supported model layout and available snapshot storage. |
| `MANTIC_DS41_CACHE_GENERATED: "1"` | Extends reusable conversation state to include generated tokens already consumed by the model. This helps follow-up turns reuse the previous answer. Requires prefix caching; rejected drafts and emitted-but-unconsumed tokens are excluded. |
| `MANTIC_TIMING: "1"` | Enables timing instrumentation and diagnostic reports for model phases and memory allocation. Some checks depend on the presence of the variable, even when its value is `"0"`. |

Sources: [drafting and sampling](../src/program/main.cpp), [verification](../src/core/verify.cu), [prefix checkpoints](../src/core/cache.cu), [generated-token caching](../src/program/main.cpp).

These describe the configured behavior and its eligibility checks; an enabled optimization may still fall back depending on the loaded model, build, library, or allocation success.

**The mHC kernel and the tiers' profile**

| Variable | What it does |
|---|---|
| `MANTIC_HC3_V41: "1"` | In the profile. Uses the faster mHC read kernel on the RTX 3090 for single tokens and verification windows. Same arithmetic with sums taken in another order, so results differ only by rounding. |
| `MANTIC_PRIOR: <file>` | Set by the loader to `runtime/usage/prior.txt` when that file exists. A routing profile (written by `tools/record_ds41_usage.py profile`) that orders the VRAM and RAM tiers at startup by how often experts are used, instead of by expert number. It changes no route and does not change the pack. |
| `MANTIC_USAGE_SEED: "0"` | The one pair besides sizing that `env` accepts: with `MANTIC_USAGE` set to a file, records this machine's expert usage across restarts without letting the file change tier order or eviction counts. |


**When the drafter is called.** Under the measured draft policy (`MANTIC_DS41_SPEC_COST`, in the profile) a request
that samples decides position by position whether the drafter runs: by the probability the model gave the token it
just sampled and by whether the last step kept drafts, instead of one decision for a whole context range. There is
no switch for it. Measured at temperature 1.0 / top_k 64 on code at 131K context: 55.0 to 56.3 tok/s (three control
runs, two with the gate, four seeds of 1,024 tokens each). Greedy requests have no such probability and keep the
per-range decision.

**What the policy's measurements are worth after a prefill.** The policy prices a verify window by what windows of
that width have cost in this request. Right after a prompt the expert tiers are still settling - a window's columns
each bring their own misses - so the first windows are slow (three columns 198 ms beside a 60 ms token after a 131K
prompt). Priced like that a width was never opened again, and the first answer after a fresh prefill ran one token
a step to its end (906 of 1,021 steps bypassed the drafter). Two rules now keep the prices current, with no switch:
when the single-token control has become a fifth faster than it was beside the windows' measurements, those are
forgotten and taken again; and a width nothing has measured for 128 steps is priced like an unmeasured one, so the
next confident draft measures it. Measured with this change alone: the first 1,024-token answer after a 131K prefill
45.2 to 50.0 tok/s (drafts kept 2 to 498); answers on a warm cache are unchanged.

**The drafter's own experts.** The drafter keeps 112 of its 384 experts in VRAM and copies in the ones a draft
missed. Those copies start under the verify window that follows the draft (the host only waits there) instead of
after it: a window's step is ~0.75 ms shorter, and the next draft no longer waits for the copies to land (5.3 to
4.1 ms a draft call). Measured on warm 131K answers: 57.5 to 59.8 tok/s for both changes together (six answers),
and 45.2 to 50.4 on the first answer after the prefill; neither changes what the engine computes.

**What a prompt layer copies ahead.** While a prompt layer's attention runs, the copy stream brings the experts the
layer is expected to route from system RAM into VRAM. How many was bounded by the chunk's buffer, not by the layer -
and the last layers of a long chunk compute only its trailing rows (128 to 2,668 of them) yet queued 51 to 84
copies. The host lane's input then waited behind them, 33 to 79 ms a layer, and the planner - which remembers the
latest delays by layer size - cut the iGPU's share on the turns that followed: a turn of 1,100 new tokens cost
3.6 s where one of 1,000 cost 2.4 s. A layer now copies ahead at most one expert per 128 of its rows (at least 8),
which is what its attention has time for. There is no switch for it, and it applies to both modes. Which experts
are copied ahead decides only the order in which a token's expert outputs are added up, so results move by
rounding, as they do with any change of placement: with the copy-ahead off (`MANTIC_PRESTAGE=0`, RTX 3090
alone, `MANTIC_DS41_PREFILL_REPRO=1`) the engine's greedy output is the previous engine's token for token.

**The index of the full-resolution layers in a prompt.** Layer 20 and the compact layers 24 to 36 keep one index key
a position, and the prompt path still scored them with the exact FP32 kernels: 0.29 ms a row for layer 20 at 131K
context, growing with the conversation. They now take what the ratio-2 layers and the token path already use
(`MANTIC_DS41_INDEX_MODE: mma-refine`): tensor-core scores, a bound on their error, and the exact arithmetic for
every row the bound cannot settle. `ds41_indexer_test --ratio1-refine` holds the result against the exact kernels -
random keys, runs of equal keys, rows whose scores all tie - and requires the same selected positions and the same
candidate-block masks bit for bit; a row whose shortlist overflows is scored in full. `--ratio1-captures` does the
same on the model's own index inputs (`MANTIC_DS41_INDEX_CAPTURE`): identical for the five layers at positions
30,099 and 130,203 to 130,466 of real prompts. Measured: layer 20 0.289 to 0.045 ms a row at 131K (0.075 to 0.018
at 33K), a compact layer 0.053 to 0.015 (0.047 to 0.008).

**A conversation survives a side request.** A prompt that does not extend a saved conversation used to start the
model at position 0: an agent's side request - a title, a summary, a sub-agent's call - cost the main conversation
all of its state, and its next turn read every token again. In this machine's traffic about half of the cold
prefills over 26K tokens were such re-reads, 40 to 117 s each. The engine now keeps four conversations as resident
sequences, each with its own state, so the side request takes another sequence and the conversation's next turn is
a cache hit (`tools/check_ds41_lifecycle.py --side-requests` compares the outputs with and without the side
requests; [Concurrent sessions](#concurrent-sessions) has the rest). The table below was measured on the earlier
form of this - one live conversation, others set aside in host memory - whose prompt path is the same. The
engine's `GEN` line takes `fresh=1` for a cold start that reuses and keeps nothing; the benchmarks and checks send
it, the HTTP API does not.

Measured with the three together, seconds of prompt processing before and after (mean of two):

| New tokens | After a 33K conversation | After 131K | After 262K |
|---|---|---|---|
| 256 | 1.39 → 1.31 | 1.52 → 1.39 | |
| 512 | 1.87 → 1.79 | 1.97 → 1.76 | 2.61 → 2.39 |
| 1,000 | 2.41 → 2.21 | 2.93 → 2.51 | |
| 1,100 | 3.56 → 2.54 | 4.40 → 2.74 | |
| 1,536 | 3.37 → 2.85 | 4.14 → 3.09 | 4.93 → 3.77 |
| 2,048 | 3.58 → 3.12 | 4.42 → 3.39 | |
| 4,096 | 5.20 → 4.49 | 6.06 → 4.74 | 7.09 → 5.38 |
| 8,192 | 7.69 → 6.54 | 8.90 → 7.07 | |

A fresh prompt gains less, being bound by the RTX 3090's arithmetic: 16K 9.9 → 9.3 s, 32K 15.8 → 14.9 s, 131K
57.1 → 54.9 s, 262K 118.8 → 116.9 s. Decode speed is unchanged (131K answers 60.9 and 60.5 tok/s, +0.1%
on a fixed mix of steps). Against the scoring reference the engine stays at its noise floor (KL 0.0016).

Sources: [route kernel](../src/kernels/cuda/fast.cu), [prompt path](../src/core/prefill.cu), [prompt index](../src/kernels/cuda/attention_common.cu), [resident sequences](../src/core/cache.cu), [their cache arena](../src/core/seq_arena.hpp), [warm-up order](../src/core/decode.cu), [drafts and the decode loop](../src/program/main.cpp), [draft policy](../src/spec/ds41_policy.hpp).

**Sampled requests and the seed.** With a temperature above 0, two runs of one prompt with one seed agree only for a
few dozen tokens whenever they take different paths: a verify window's logits differ from the token path's at the
engine's numerical noise floor, and the same draw then picks another token about 3-4% of the time (measured with the
iGPU lane off, speculation on against off: 24 tokens in common, then different text - the engine as it was before
the position gate did the same). Each text is a sample of the same model; only identical paths reproduce a text
token for token.

## Model files

Press **`d`** in `./mantic.sh` to [download a model](../README.md#download-a-model).
The [download catalog](../config/downloads.yaml) sets the menu order and labels
and records repositories, revisions, filenames, sizes and SHA-256 digests.
The Python environment includes the Hub client.
The picker shows the full size of each build, then the bytes left to download and
free space on each destination filesystem. Allow extra space for the pack and caches.
Confirm with `y` to download, verify and start with the checkpoint's own Engram.
For other Engram tables, select an installed 1017 model from the main picker.

The headless downloader reads the same configuration. Run one of these commands
from the repository root.

```bash
.venv/bin/python -m tools.restore_assets --1214           # Flash 1214 Uncensored IQ2_XXS
.venv/bin/python -m tools.restore_assets --1214-standard  # Flash 1214 Standard IQ2_XXS
.venv/bin/python -m tools.restore_assets --1214-unsloth-iq1-m
.venv/bin/python -m tools.restore_assets --1214-unsloth-iq2-xxs
.venv/bin/python -m tools.restore_assets --1214-maya-s
.venv/bin/python -m tools.restore_assets --1214-maya-xs
.venv/bin/python -m tools.restore_assets                  # Flash 1017 Base
.venv/bin/python -m tools.restore_assets --small          # Flash 1017 Small
.venv/bin/python -m tools.restore_assets --coder          # Flash 1017 Coder
```

Use `--config PATH` for another configuration, `--report PATH` for a JSON record,
or `--verify-only` to check files offline without registering a model. Headless
restore stops after verification and registration. See the [startup commands](../README.md#start-the-service).

Press Ctrl+C and confirm to interrupt the picker. Repeat the same download to
resume from hidden `.part` files beside the targets. Only complete files that pass
SHA-256 verification appear at their final paths. A size or digest mismatch stops
the operation. Check the named file and move it aside before retrying.

### Adding a download

Edit [`config/downloads.yaml`](../config/downloads.yaml). For a new 384-expert
Flash 1017 quant, copy the `small` entry under `models:` and make these changes.

1. Give it a unique lowercase key such as `ud-iq1_m` and a descriptive
   `label`. Remove the copied `alias`. Every key works with `--model`.
2. Keep `checkpoint: 1017`. Set `repo` to the Hugging Face owner and repository
   name and `revision` to the full 40-character commit hash.
3. Replace `files` with that revision's repository-relative GGUF shard paths.
   Each path needs its exact `bytes` and lowercase `sha256`. Include all shards
   or omit just the last one if it contains only the Engram table. Mantic
   uses the pinned `shared_1017` table in that case. The drafter and optional
   projector also come from `shared_1017`.
4. Optionally set `folder` to a separate directory relative to the parent of
   `model_dir`. It defaults to the new key. The downloader places the shards
   together there, even when the repository paths include a subdirectory.
   An existing `models:` path in `mantic.yaml` takes precedence.

Run `.venv/bin/python -m tools.restore_assets --list` to validate the catalog
offline. Reopen the `d` menu or run `.venv/bin/python -m tools.restore_assets --model ud-iq1_m`
with your key. After verifying the files and inspecting the GGUF layout,
Mantic registers the model in `mantic.yaml` and keeps your default selection.

The built-in `base`, `small` and `coder` entries use their existing configured
folders and shard layouts. Flash 1214 entries must match one of the layouts
in `tools/flash1214.py`. A catalog entry cannot add engine support for a
different architecture or quantization.

### Flash 1214

| Publisher and quant | Registered name | Shards | Engram |
| --- | --- | ---: | --- |
| [Unsloth UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-IQ1_M) | `1214-unsloth-iq1_m` | 5 | IQ4_NL |
| [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/d84dcdef7b153330554f89c54070152486b12b8f/UD-IQ2_XXS) | `1214-unsloth-iq2_xxs` | 6 | Q5_K |
| [Maya-S IQ2_XXS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/dbc9acd11c063ec008fc2bd95294ab9a55b50bc8/Maya-S) | `1214-maya-s` | 6 | Q6_K |
| [Maya-XS IQ1_S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/tree/dbc9acd11c063ec008fc2bd95294ab9a55b50bc8/Maya-XS) | `1214-maya-xs` | 5 | Q6_K |

Set the corresponding path in `models:` before downloading to change drives.
See [mantic.example.yaml](../mantic.example.yaml) for the default paths.
Keep all numbered shards in the quantization folder. Press `a` to register
an existing folder. Preparation checks each selected file against the catalog
even for a manual registration. Startup checks the hash stamps and pack record.

* **Unsloth** uses `UD-IQ1_M/` or `UD-IQ2_XXS/` under
  `DeepSeek-V4.1-Flash-1214-Unsloth-GGUF/`. The last shard holds both
  Engram tables. The parent contains `dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf`
  and, for images, `mmproj-BF16.gguf`. Use the BF16 drafter from the
  publisher's `dspark/` directory. The Q8_0 file at the repository root
  fails the BF16 size and SHA-256 checks even if renamed.
* **Maya** uses `Maya-S/` or `Maya-XS/` under
  `DeepSeek-V4.1-Flash-1214-Maya-GGUF/`. The final two shards hold the tables
  for layers 1 and 14 in that order. Keep `dspark/dspark-xs2.bin` and
  `dspark/dspark-xs2.json` in the parent directory's `dspark/` subdirectory.
  For images, include `vision/vision.bin` and `vision/vision.json`.

Maya preparation validates tensor types, shapes and byte ranges, then writes
the drafter to `.mantic-1214/dspark.gguf` in the shared parent directory.
The loader preserves the packed Q8_0 and IQ2_XXS blocks and widens BF16 to
F32 where required. Image support adds `mmproj.gguf` and a vocabulary-only
`vocab.gguf` in the cache. Both Maya variants share these files. Keep the
originals for verification. Allow 4.3 GB of cache space for text or 5.3 GB
with images, plus 600 MB per pack. The picker includes missing Maya cache
files in the free-space check. Headless users should rerun
`tools.prepare_assets --model NAME` after enabling images or replacing files.

#### AtomicChat

| AtomicChat source | Registered name | Default folder beside `model_dir` |
| --- | --- | --- |
| [Uncensored](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/tree/8ebd5685c00539a003fbb429018072a561609d60) | `1214-iq2_xxs` | `DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/IQ2_XXS/` |
| [Standard](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/b2a70d8f89091a067b597504f0c937904c83813a) | `1214-standard-iq2_xxs` | `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/IQ2_XXS/` |

Both sources include seven IQ2_XXS shards, one containing the Engram, plus
DSpark and an optional projector. These files have identical hashes at the
pinned revisions. Each source has its own `SHA256SUMS`. When a local folder
has a custom name and location, Mantic uses this manifest to identify the source.

To download elsewhere, set the registered name under `models:` in `mantic.yaml`
to a dedicated `IQ2_XXS/` directory before opening the picker. The downloader
preserves `default_model`. For an existing local copy, see
[Flash 1214 IQ2_XXS](../README.md#flash-1214-iq2_xxs).

### Flash 1017 Base

The base setup uses

- `models/ds41/` for the five [ISTA-DASLab IQ2_XXS shards](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF)
  numbered 00001 through 00005 of 00006 and `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`.
- `models/dspark/` for the single [Lucebox DSpark drafter](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1017-ROCMFP-GGUF)
  named `DeepSeek-V4.1-Flash-1017-DSpark-draft-Q2K-Q4K.gguf`.

Use independent regular files. The standalone Engram supplies the sixth
shard's tensors. The packer records its path directly in the manifest.
Preparation needs write access to create the pack and hash stamps. If you
move a model, set its new path and rebuild the pack in a fresh directory
after setting the old pack aside. The local manifest contains resolved paths.

### Other checkpoints (`--small`, `--coder`)

Two more GSQ-RCO builds of the same 1017 checkpoint, pinned beside it, are served instead of the IQ2_XXS one by a flag
(`./mantic serve --small`, `./mantic serve --coder`; `check` takes the same flags):

| Flag | Build | Experts a layer | Weights | Folder (mantic.yaml key, default) |
|---|---|---|---|---|
| (none) | IQ2_XXS | 384 | 138 GB | `model_dir` |
| `--small` | IQ1_M, 1.75 bits a weight | 384 | 121 GB | `small_dir`, `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M` beside `model_dir` |
| `--coder` | [Coder](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF): IQ2_XXS, 192 of 384 experts kept for code and agentic use | 192 | 72 GB | `coder_dir`, `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder` beside `model_dir` (shards in its `IQ2_XXS/`) |

ISTA-DASLab reports the IQ1_M build at 98.7% of the original's average over AIME25, GPQA-Diamond and LiveCodeBench
v6, and the Coder at 98.7% of LiveCodeBench v6 and 94.8% of SWE-bench Verified, weaker outside code by design. Neither
has been qualified here. Both share the drafter, and the Engram file is the same in every build: a folder without
its own copy uses `model_dir`'s. Each serves its own base pack (`.venv/bin/python -m tools.prepare_assets --small` or
`--coder`). A prefill calibration is per checkpoint (`runtime/calibration/small.json`, `coder.json`). The Coder's 66 GB of experts fit VRAM and the RAM tier,
so nothing is read from the disk or promoted and the warm-up order alone decides what the 3090 holds: it gets the
routing prior (`runtime/usage/prior.txt`) in its own numbering (`prior-coder.txt`, derived through the release's
`expert-selection/*.kept-experts.json`). First smoke runs (4K code prompt, 256 tokens, one cold run each, greedy):
IQ2_XXS 42.7 tok/s (disk reads after the prefill), IQ1_M 55.4, Coder 57.2; prefill 562 / 628 / 862 tokens/s.

```bash
.venv/bin/python -m tools.restore_assets --small
.venv/bin/python -m tools.prepare_assets --small
./mantic check --small
```

For Coder, substitute `--coder` for `--small` in all three commands. The
downloader preserves the Coder repository's `IQ2_XXS/` directory. The optional
expert-selection JSON is only needed for a custom routing prior.

### Other quants (`models:`) and the model picker (`./mantic.sh`)

The `default_model` setting applies to setup, the picker, `check` and `serve`. An explicit
`--model` takes precedence. The picker drops deleted local directories and resets
a deleted default to `base`. It keeps configured catalog destinations,
inaccessible folders and incomplete downloads.

**Flash 1017 variants.** Any other GGUF quant of the same 1017 checkpoint that keeps all 384 experts a layer is served from a folder of its
own: the shard set as its release ships it, `<name>-00001-of-0000N.gguf` and so on. `mantic.yaml` names it:

```yaml
models:
  ud-iq1_m: models/DeepSeek-V4.1-Flash-1017-UD/UD-IQ1_M
```

and `./mantic serve --model ud-iq1_m` serves it (`check` and `tools.prepare_assets` take `--model` too; `--small` and
`--coder` are `--model small` and `--model coder`). The set's last shard holds only the Engram table and need not be
downloaded: a folder without it, and without an Engram file of its own, uses `model_dir`'s - the table is the same in
every build. The drafter is shared as well. The folder must hold one shard set, of regular files (a Hugging Face
cache folder holds links: download with `--local-dir`).

The downloader verifies catalog entries against their pinned hashes. Once registered, a model uses its
pack's record of the files it was built from (`<folder>/pack/sources.sha256` holds each source's SHA-256,
size and name). A start holds each file to its
size and to the hash stamp beside it (`<file>.sha256-verified.json`, bound to the file's inode, size and times) - a
start never rereads the weights, for the pinned builds either. A file that is no longer the one that was hashed
means building the pack again. Its calibration is `runtime/calibration/<name>.json`.

`./mantic.sh` does all of this on one screen (`./mantic.sh --port 18031` on another port than the file's):

1. **Pick.** Press `d` to download a supported build or Enter to start a local model. Each local row shows
   `ready`, `first run: pack and calibration`, or why it cannot start. Press `a` to add a folder. The picker asks for the
   path (Tab completes it), checks the shard set, its geometry and where its Engram table comes from, proposes a
   name and writes it into `mantic.yaml` - only the `models:` block; every other line of the file stays as it is.
2. **Set up, what is missing.** The pack (`tools/prepare_assets.py`: every shard is read once to hash it - minutes
   for 140 GB - and about 350 MB are written into `<folder>/pack`; no GPU), then the prefill calibration
   (`tools/setup_model.py`): the engine, in the service's own container and configuration, loads the model, reads a
   4,096-token and a 32,768-token agent prompt twice with its prefill statistics on, and
   `tools/calibrate_ds41_prefill.py` makes the file. Ninety seconds pass before the service loads the model again:
   back-to-back loads had systemd-oomd end the second one. A calibration made for another engine build, another
   Radeon library or other model files is one the service does not use, so it is measured again (the old file goes
   to `runtime/calibration/old/`). A measurement that yields no usable figures, or does not finish, never keeps a
   model from starting: it is recorded with its reason (`runtime/calibration/none/<name>.json`) and not repeated
   until the build or the files change - deleting that record asks for another try - and the service plans its
   prompts from what it measures as it runs. Only a GPU that is in use stops the step: a start would be refused too.
3. **Start and watch.** Mantic starts detached (`./mantic serve --model <name> --detach --no-wait`), and the screen
   becomes its dashboard: a loading box while the model loads, then the numbers of `GET /metrics` once a second - the
   throughput, where the experts live, the GPU, the hardware, the recent requests - and behind Tab the server's
   output. `q` leaves the screen with Mantic running; `s` or Ctrl+C stops Mantic after a question and shows the
   picker again. With a Mantic running already, `./mantic.sh` opens its dashboard.

The whole output of the steps is kept in `logs/setup.log`. `./mantic serve` itself stays strict: it starts what is
ready and names what is missing; it builds no pack and measures nothing. The screen is drawn by Textual, pinned in
`requirements.lock` with what it needs; only the host uses it, the engine's container does not. The calibration's
expert type pairs are the ones the Radeon lane computes (`src/core/prefill.cu`: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S and
IQ1_M on either side); a quant's layers of another type (IQ2_S, Q2_K) run on the CPU lane and have no row.

First runs of two of unsloth's quants here (27 Nov 2026, one each through `./mantic.sh`, `max_context` 524,288 with
a 2,097,152-token pool; until then the engine had only loaded the GSQ-RCO builds). Neither is qualified: these are
the setup's own figures and one short answer each, not a speed or quality measurement.

| | UD-IQ1_M (140 GB, 4 shards) | UD-IQ2_XXS (165 GB, 5 shards) |
|---|---|---|
| Pack | 115 s (140 GB hashed) | 252 s (276 GB hashed: the Engram file too, its stamp was old) |
| Expert slots, VRAM / RAM tier | 773 / 12,470 | 569 / 10,507 |
| Calibration: 4,096-token prompt, two reads | 223 and 274 tokens/s | 68 and 69 |
| Calibration: 32,768-token prompt, two reads | 555 and 687 tokens/s | 131 and 131 |
| Calibration: its 64-token answers | 30 to 55 tokens/s | 20 to 48 |
| Type pairs measured (gate/up, down) | IQ2_XXS/IQ2_XS, IQ2_XS/IQ2_XS, IQ1_S/IQ2_XXS, IQ1_S/IQ1_S, at 4,096 rows | IQ2_XXS/IQ3_XXS, IQ1_S/IQ2_XXS, IQ1_S/IQ2_XS, at 2,048 rows |
| The measurement, with its model load | 188 s | 667 s |
| The service's load after it | 41 s | 40 s |
| From Enter to the dashboard ready | 7 min 16 s (with the pack) | 13 min 20 s (pack built before) |

Both services accepted their calibration (`identity matched`) and answered a short code question correctly, at 38
and 22 tokens/s on a cold cache; the base build on the same configuration loads in 41 s with its eight pairs.
UD-IQ2_XXS reads a prompt about five times slower than UD-IQ1_M here: more of it is read from the SSD (8.4 reads a
token against 2.4) and its IQ2_S and Q2_K layers do not run on the Radeon lane.

### Other Engram tables (`engrams:`, `engram:`)

Only Flash 1017 accepts alternative Engram tables. For Flash 1214, the legacy
`iq4_nl` selector means the model's own tables, including Q5_K and Q6_K.
The picker reads the actual format from the GGUF. Flash 1214 ignores the
configured 1017 default and rejects an explicit alternative.

For Flash 1017, add table locations and set the default in `mantic.yaml`.

```yaml
engrams:
  q6_k: models/DeepSeek-V4.1-Flash-1017-GGUF/Engram-Q6_K
engram: q6_k
```

An entry is a folder that holds the tables as GGUF and nothing else, or the one file: one tensor with both tables
(`per_layer_token_embd`, as the pinned file and unsloth's last shards have them) or a file a table
(`blk.1.engram_embd`, `blk.14.engram_embd`: Project Maya's Q6_K tables, 161 GB). Without `engram:` a start reads
`iq4_nl`; `--engram <name>` on `serve`, `check` and `tools.prepare_assets` names another for that run. In
`./mantic.sh` the model's row tells of the default Engram, and when there is more than one the screen asks which
tables after the model, the default under the cursor; `e` adds a folder of tables as it adds a model's, and asks
whether to read it by default.

A model has a pack for each Engram - `<folder>/pack` with its own table, as before, `<folder>/pack-engram-<name>`
with another (`ablate-engram-<name>/pack` for `--ablate`) - and a calibration for each
(`runtime/calibration/<model>+<name>.json`): the first start of a model with an Engram sets both up. The packs
differ in `engram.txt` and their source record only; nothing is copied or converted, the tables are read in place,
so the folder they are in has to stay. A pack with an added Engram is held to its own record like an added model's
(the built-in models' shards in it stay held to the release's hashes as well).

Each row contains 256 values. Mantic reads and uploads 144 bytes for IQ4_NL,
176 for Q5_K or 210 for Q6_K. It rejects other formats during registration,
pack preparation and engine startup.

What the choice gives, measured on 20 Nov 2026 (engine `fe268dfa`, the IQ2_XXS checkpoint, 14 cold prompts of 8K to
95K tokens, 256 scored tokens each, one run a case): with the Q6_K tables the mean NLL was 1.0379 against 1.0411
with the IQ4_NL file - a difference of -0.003 with a 95% interval of -0.016 to +0.008, none that the test could
tell. (That engine still decoded Q6_K rows on the CPU, and read prompts of 64K tokens and more slowly for it: 80K
in 74 s against 55 s.)

What it costs, measured on 27 Nov 2026 (the IQ2_XXS checkpoint, one conversation of 524K, cold prompts of code, one
run a case; seconds to read the prompt):

| Prompt | IQ4_NL | Q6_K | Q6_K, the engine before (`30d34d5d`: rows decoded on the CPU) |
|---|---|---|---|
| 8,192 | 15.9 | 16.3 | 17.4 |
| 32,768 | 25.3 | 25.3 | 27.9 |
| 65,536 | 37.8 | 38.0 | 39.7 |
| 98,048 | 52.1 | 51.9 | 54.4 |

So the Q6_K tables read a prompt as fast as the IQ4_NL file, within half a second. Moving the rows' expansion to the
GPU changed no answer: with the RTX 3090 alone and reproducible sums, the logits of 256 scored tokens after each of
those prompts are the same bytes as the engine before wrote, with the Q6_K tables (its CPU path against this GPU
path) and with the IQ4_NL file.

## Configuration and operation

`mantic.yaml` is local and ignored by Git. Start from `mantic.example.yaml`. It
holds paths, the port, the context size, the container's memory limit and the
sampling defaults - no engine switches: those are the engine profile above, in
code. Sizing values in `env` must be positive whole numbers. The default 100 GiB
expert tier fits inside the 119 GiB container with 19 GiB to spare. Leave at
least 18 GiB between the tier and the container limit.

Set `model_dir` to the directory containing the five IQ2_XXS shards and Engram,
and `draft_dir` to the directory containing only the pinned draft GGUF. Relative
paths resolve beside the configuration file. Custom directories are mounted
read-only into the runtime. `overlay_file` selects the optional patch.
The public name is `ds41`; the default bind address is `127.0.0.1:18030`.
`api_key` or `MANTIC_API_KEY` enables API authentication.

For optional 1M context, set `max_context: 1048576` in `mantic.yaml` before
starting the service. The default remains 262,144. Context includes the rendered
prompt, generated tokens, and eight reserved tokens. A prompt is never truncated: one
that leaves no room to answer is rejected. A `max_tokens` larger than the room a
prompt leaves is served as that room (with the 262,144-token default and
`max_context` 524,288, a 300,000-token prompt may answer in up to 224,280 tokens).
Both base and overlay variants accept the setting.

**Sampling.** The defaults are DeepSeek's recommended sampling for V4.1-Flash-1017 (its model card): temperature
1.0, `top_p` 1.0 - no nucleus -, no top-k (`top_k: 0`) and an output budget of at least 256K tokens
(`max_tokens: 262144`). A request's own values are served as given. With `top_k` 0, `top_p` 1 and no `min_p` the
engine draws over the whole vocabulary: its 64-token shortlist first, then every other token in id order, so a
token outside the 64 is drawn as often as the model gives it (`src/kernels/cuda/sampler.cu`,
`tests/ds41_sampler_whole_test.cu`); any other setting draws from the shortlist, 64 tokens at the widest. Reasoning
has no fixed budget unless `thinking_budget: <tokens>` is configured: it is closed only where the last quarter of
`max_tokens`, kept for the answer, begins (`thinking_budget: 0` never closes it). A close the engine asks for (the
budget, the loop guard) is asked for again at every token until `</think>` is emitted: on 18
Nov 2026 a dropped one let the reasoning run to the request's 32,768 tokens with no answer. A close that comes late
is a line in the engine log and in the server's (`tools/check_ds41_lifecycle.py --think-budget` checks that it
never does). A request's `reasoning_effort`
`low`, `high` and `max` are V4.1's efforts 50, 75 and 100 (`medium` is `high`, `xhigh` is `max`, `none` turns
thinking off; none given is 75, DeepSeek's default). A request reserves its prompt and
the first 32,768 tokens of its answer in the context pool before it starts ("Concurrent sessions"), not its
`max_tokens`: a 256K budget does not keep other conversations waiting for an answer of a few hundred tokens.

**The seed.** A sampled request that names no seed gets one of its own from the server; the request record in
`/metrics` says which, and its `from_request` lists `seed` only when the client sent it. A request's own seed is
kept, 0 included. Until 16 Nov 2026 a request without one ran with seed 0 from the first draw: every answer drew
the same random numbers - the first token always at 0.958 of its distribution, a tail pick - and a retry of a
prompt repeated its answer. Repetition, frequency and presence penalties are accepted and not applied; the server
says so once.

**The nucleus.** From 14 to 18 Nov 2026 a request or a configuration that asked for no nucleus (`top_p: 1.0`) was
served with 0.95; since then `top_p` is served as given and the default is DeepSeek's 1.0. What
was measured with and without it: replaying 35,603 served tokens through the token path found 221 that the model
itself gave under 1% at `top_p` 1.0 (215.7 expected from its own distributions - the sampler is honest), about six
a thousand tokens, where a 0.95 nucleus makes 73% of reasoning positions and 97% of tool-call positions
deterministic; agent sessions without a nucleus gave every call usable ("Fidelity at agent lengths"); and sampled
answers are a little faster under a nucleus, because more drafts are the token that is drawn: 57.5 tok/s against
55.5 on a 131K context (79% of drafts kept against 71%).

**A message is text.** Text in a message or a tool definition that spells one of the model's control tokens - a
role marker, the end of a turn, `<think>`, the tool-call marker, the image marker - reaches the model as the
characters it is, not as the token (`serve/frontend.py`, `ShieldedPrompt`). Before, a tool result that quoted such
a spelling put the token itself into the prompt, and one that quoted the image marker failed the request and every
later turn of its conversation - what an agent working on this repository's own sources runs into. A prompt whose
messages spell none has the ids it had, so cached conversations are not affected.

**A follow-up turn is encoded from where the conversation was.** Every request carries its whole conversation, and
the server used to find the control tokens in all of it and encode every message under 2,048 characters again: 45
to 170 ms of a turn at 200,000 tokens, before the engine had seen the request. The tokenizer now keeps the ids of
every message of 256 characters or more, and of the last sixteen long prompts with the places of their control
tokens; a prompt that goes on from one of them takes the shared part's ids from it and reads only what is new
(`tools/mantic_tokenizer.py`, `_encode_segment` and `_encode_onward`). Measured on a synthetic agent conversation
of about 205,000 tokens, the server's share of a turn - parsing, the template, encoding, the id text - went from 78
to 41 ms with long tool results and from 230 to 70 ms with many short messages; what is left is the template
(15-41 ms) and the id text (12 ms). The ids are the ones a whole encoding gives: `serve/test_server.py`
(`SegmentCache`, `PromptPrefix`) compares the two on the real vocabulary, with control tokens at the end of the
shared part and conversations that branch.

**A turn's read uses both GPUs from the first turn on.** While the 3090 receives the weights of a layer's experts over
PCIe (1.2 ms each), the Radeon computes other experts from RAM, and the planner gives it as many as take the same time
(`src/prefill/executor_policy.hpp`). It prices a Radeon job by a fit to that format's recent jobs of the same size;
until it has four of them it prices by the calibration's seeds - and it used to judge such a job against the copies
alone, although its own plan ends an upload of the Radeon's rows later. A job exactly on its plan then counted as
late, and a late job halves the Radeon's share of that format for the rest of the turn and leaves it low for the next:
in the turns where a job size was new - the first ones after a start, and each first turn of another size - the Radeon
sat idle in up to half the layers while the PCIe link was full. A job is now judged against the finish of its own plan
(one that runs 1.2 times past it is still late). On a recorded agent session of 34 requests at 111,000 to 140,000
tokens, replayed token for token with the planner seeded from the service's calibration, 78 of the 600 layer reads of
its fifteen turns were starved like that before and none after; the turns took 43.5 s before and 41.2 s after - 2,378
new tokens 5.4 to 4.3 s, 842 tokens 2.9 to 2.5 s, 247 tokens 1.33 to 1.13 s, the turns whose sizes the planner already
knew unchanged - and decode speed did not change. Fidelity is where it was: on the 23 agent cases of "Fidelity at
agent lengths" the build before and this one are at mean KL 0.0005 from the exact control (0.00048 and 0.00047, top-1
0.997 both, worst case 0.0021 and 0.0019), and after six follow-up turns of a 131,000-token conversation - scored on
the tool results that follow, text the model reads and does not write - two runs of this build are at mean KL 0.012
and 0.014 from the exact engine's logits, two of the build before at 0.014 and 0.020. On the RTX 3090 alone the tokens are the previous build's.

### Images

Setup detects installed vision files when `mmproj_file` is absent.
For 1017 it looks for `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` in the
selected folder and then the base model folder. For [1214](#flash-1214)
it checks the publisher's shared directory first, then the shard folder
for the matching GGUF. Maya needs both vision source files in the shared
directory. Set `mmproj_file: null` for text only.

To fetch a missing projector, uncomment the following setting in
`mantic.yaml`, then use `d` in the picker or rerun the
[headless restore command](#model-files) for your model. The downloader
verifies existing weights and fetches the matching projector (about 972 MB).

```yaml
mmproj_file: models/ds41/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf
```

The three 1017 builds share the configured path. For [Flash 1214](#flash-1214)
the setting enables the selected publisher's vision files. Run preparation
after restoring the Maya vision files so the CPU encoder can use them.

After adding vision files, restart through the picker to verify them.
Check that `/health` reports `"images": true` once the model is ready.
The file is checked when the service starts; deleted or moved while it runs, a
request with a picture is answered 503 naming the missing file, until it is back
or the key points at another copy and the service is restarted.

**What a request may carry.** JPEG and PNG pictures as base64 `data:` URLs:
OpenAI `image_url` parts in user (and tool) messages, Anthropic base64 `image`
blocks in user messages and inside `tool_result` blocks. A request may carry as
many pictures as the context holds - an agent's conversation sends every earlier
screenshot again with each turn - each at most 16 MiB and 64 megapixels. A remote
URL or a file path is refused (400): the server fetches and opens nothing a
client names.

**How it is read.** `build/mantic-vision` (`src/vision/`, built from its own
pinned llama.cpp checkout, `third_party/llama.cpp-mtmd` at b11890, whose mtmd
library has the V4.1 encoder; the engine's GGML pin is unchanged) encodes a
picture on the CPU into its block: `[start] ([cell] x columns [newline]) x rows
[end]`, 184 to 1,024 prompt positions - a picture under 544 x 544 pixels is
scaled up, a larger one down to fit 1,024. Measured on the Ryzen AI Max+ 395
(16 threads): 640 x 488 -> 206 positions in 1.0 s, 1920 x 1080 -> 968 positions in
12 s, about 1.5 GB at the peak; the rows are the same bytes on every run. The
server keeps the 256 most recent pictures' rows (`runtime/vision/`, up to 20 MB
each, emptied at start; one used in the last hour is never given up), so a
picture sent again - every later turn of a chat sends it again - is not encoded
again. The engine maps the rows files it reads rather than loading them: page
cache, not engine memory.

Each position of a block gets a negative id made from the picture's SHA-256 and
the row's index (`serve/vision.py`). The engine matches prompts by their ids
when it reuses a kept conversation, so the same picture reuses the state read
with it, and another picture of the same size reuses nothing past its first row.
In the engine an image position takes its row from the request's rows files (GEN
key `img=`, `src/program/image_rows.hpp`) instead of an embedding, selects its
experts with the layer's image router bias (`exp_probs_b_vl.f32`, which
`tools/iq_pack.py` writes beside every pack), and gets nothing from Engram - as
DeepSeek's reference and llama.cpp do. Only the batched prompt path reads image
rows; the token path and verify windows refuse them, and a prompt cannot end
inside a picture. Text-only requests are computed as before.

`/props`, `/v1/status`, `/v1/models` and `/health` say whether the service reads pictures.

### Concurrent sessions

The engine keeps up to four conversations at once and runs up to four requests side by side. Nothing changes for a
client: a request belongs to the conversation its prompt continues. Going on with a kept conversation overwrites
what it holds past the point the prompt continues from, so a session is taken for that only when it spares the
prompt at least as much as it loses - a next turn loses nothing, an edited last turn little, while a prompt that
shares only the start of a long conversation (another client with the same system prompt, an agent's side request)
gets a session of its own and reads that start again. With no such session the request takes one that holds
nothing, else it replaces an idle one: an older state of the same conversation first, then a conversation that
another idle session holds too, then the one that holds the least (the least recently used of equals). A fifth
request waits in line.

Only an idle session can be gone on with. Two requests that continue one conversation at the same moment do not
share its state: the second takes another session and reads the whole prompt, and the others pause for that read.

**What the sessions share.** Each conversation is a resident sequence with its own state: position, window rings,
snapshot and checkpoints, Engram history, the drafter's context. Its attention-cache rows have addresses for
`max_context` tokens and take memory as the conversation grows, 3,200 bytes a token in blocks of 2 MB. [Dynamic KV and pool allocation](../README.md#dynamic-kv-and-pool-allocation)
are enabled independently by default.

```yaml
max_context: 262144
dynamic_kv: true
dynamic_pool: true
```

`dynamic_kv` rounds each request's prompt and guard positions to 1,024,
sizes prefill masks for that prompt and adds up to 4,096 positions per
decode extension. Turning it off restores the 16,384-position lookahead
and maximum-size masks.

`dynamic_pool` shares GPU memory with the expert cache. The GPU can back
up to four times `max_context` across all sessions, subject to the capacity
reported at startup. The engine returns blocks when a session shrinks,
is parked or leaves. As sessions grow, the prefill chunk size can fall.
With `dynamic_pool: false`, the engine reserves a fixed `context_pool` at
load time. This defaults to `max_context`. A larger fixed pool reduces
the space left for experts even when conversations are short.

A request reserves its prompt and the first 32,768 tokens of its answer before it starts - not its token limit:
clients ask for 256,000 tokens and write a few hundred, and with the whole limit reserved two requests in flight
held a 1,048,576-token pool between them while a third waited for an answer to end (134 such waits in twelve
hours of three agent sessions on 24 Nov 2026). While the requests in flight leave no room for that in the pool it
waits, and the requests behind it wait with it, in the order they arrived (the server's log says so once a
request): with the shared 524,288, two requests on conversations of 270K run one after the other, three at 140K
run together, and so do three at 42K, 143K and 207K. With `dynamic_pool: true` there is room for every session's
request at once. An answer that goes on past what it reserved asks for 8,192 positions more before the step that
needs them and gets them whenever the pool has them; a request in flight is served before one that has not
started. When the other requests in flight hold everything it waits at that step
until one of them ends (a line in the server's log). When every request in flight waits like that, none will
make room: the one that started last ends there with finish `length`, as an answer does at the last positions of
its context, and the others go on.

**Parked conversations.** When idle conversations fill the pool, or every session holds one and another
conversation needs a session, one leaves: the least recently used of those whose going frees enough by itself, so
that one goes and not several. It is not forgotten: its state - the cache rows, about 3 KB a token, with its
window rings, snapshot and checkpoints - is copied to host memory, and copied back when a prompt goes on with it,
instead of being read again for a minute or three. So there can be more kept conversations than the four that sit
on the GPU. Parked conversations take at most `MANTIC_DS41_PARK_MB` of host memory together (2,048: some 600,000
tokens); beyond that the least recently used are given up, and one too large for the budget is given up at once.

Measured on 2026-11-17 (RTX 3090 with the Radeon 8060S, the 100 GiB expert tier): a conversation of
130,000 tokens is 430 MB, leaves in 0.14 s and is back in 0.09 to 0.23 s; one of 261,000 tokens is 852 MB, leaves
in 0.28 to 0.30 s and is back in 0.16 to 0.46 s. The turn that brings it back has its first token after 0.9 to
1.5 s - reading it again took 64 s and 135 s. With two conversations of 261,000 tokens parked the host's available
memory stayed where it is without them (9.2 GiB at the lowest, 10.7 at the median) and nothing was swapped. A
conversation of a few tokens still takes 16 to 18 MB: the window rings, the snapshot and a checkpoint do not
shrink with it. The round trip changes nothing: on the 3090 alone, two engines given the same two requests, one of
them with the conversation sent out and back before its turn, answered with the same tokens and, along 48 tokens,
the same logits byte for byte.

**Why a prompt was read again.** A prompt continues a kept conversation only while it starts with it. For a prompt
that reads 8,192 tokens or more, the engine's log and the server's "prefill complete" line say how far it goes
along with the closest kept conversation (`shared` in the request's `prompt_cache` record). A few thousand shared
tokens of a long conversation mean its head changed - the system prompt, or the tool list, which DeepSeek's
template writes at the top: one tool added to a 27,000-token conversation leaves 2,370 tokens in common, and
everything after them is read again. Most of the conversation shared means a turn was rewritten.

**What runs together, and what does not.**

- A prompt is read alone. Reading borrows most of the GPU's expert pool, so nothing can generate beside it: the
  other requests pause for the length of the read - a follow-up turn's second or two, up to a minute for a fresh
  prompt of 131K tokens.
- Requests that generate share the GPU step. With two or more decoding, each one's next token is a column of one
  verify window: the dense weights are read once for all of them and their experts are routed together, as for a
  draft window's columns. The drafter is not called while a request has company - a column that carries another
  request's token is certain, a draft is not - but a repeat's drafts, which cost no call, ride in the request's
  share of the columns that are left (eight in all).
- A request alone runs exactly as before - its drafts, its windows, its speed.

**What a client can see.** `GET /slots` lists a slot a session, `/v1/status` reports `concurrency.serving`, and
`/metrics` has `live.in_flight`, `live.capacity` and `live.sessions` (a record a request in flight); the single
`/status` record describes the request that has been running longest. The engine's tier counters and a request's
expert hit rate describe the whole engine while several requests run.

**Checks.** `tools/check_ds41_lifecycle.py --sessions` runs four different conversations alone and then together
and requires every turn to reuse its own cache and one stopped request to end alone. With
`--require-identical-output` on a deterministic placement it requires a conversation's answer beside one other
request to be, token for token, its answer beside three: both are windows of several columns, and a column's sums
do not depend on the window's other columns. (Alone against together is recorded, not required: a single column
takes the one-column kernels, which sum in another order.) `tools/bench_ds41_sessions.py` measures what several
conversations get together and what each gets; `tools/check_ds41_http.py --server-timings --expect-concurrent 4`
requires the service to admit four requests on arrival. `--elastic`, for an engine with `dynamic_pool: true`,
reads its own lines about the conversations' memory: four conversations grow one after another and the mapped
memory must follow what they hold (3,200 bytes a token and a block's rounding), stay there through a turn, and be
back where it was once they are replaced. The sequences' extents, the blocks they need, the requests' scheduling, the reservations and the choice
of a session or of the conversation that leaves are host tests (`seq_arena_test`, `elastic_test`,
`scheduler_test`, `pool_admission_test`, `session_choice_test`); `device_map_test` checks the mapping calls on the
GPU and, with `--bench`, that mapped memory is as fast as allocated memory.

On a configuration with a small `--max-context`, `--pool-wait` sends four requests that each reserve half the
pool and requires two to run, two to wait and all four to answer. It then requires four requests that ask for the
whole context and write a few tokens to run together, an answer that outgrows its reservation beside a pool that
is held to wait and then reach its limit, and - of two such answers with the pool to themselves - the one that
started last to end for room while the first completes (the request key `room=<n>` makes the reserved part of an
answer n tokens there instead of 32,768; the check's key: the server never sends it). `--parking` fills the pool and the sessions with
more conversations than they hold and requires each one's next turn to find all of it cached. That a round trip
through host memory changes nothing is checked on two more engines that get the same two requests - a
conversation, then its next turn - the second with the request key `park=1`, which sends every idle conversation
out before the request takes a session (the check's key: the server never sends it). On the RTX 3090 alone with
`--require-identical-output` the two turns must be the same tokens and, with `--parking-logits`, the same logits
byte for byte along 48 tokens. (Two engines and not two turns of one: on the 3090 alone an engine repeats itself
for the same requests, but the same turn after a different history can take the other side of a near tie - the
logits of two turns of conversations that never left were a mean KL of 2e-4 to 6e-4 apart.)

**Measured** on 2026-11-16, RTX 3090 with the Radeon 8060S, `context_pool: 1048576` reserved at the load: agent
conversations that each continue from their own cache, answers of 384 tokens at
temperature 1.0 / top-k 64 / top-p 0.95 (`tools/bench_ds41_sessions.py`). Tokens a second while every
conversation generates - the mean of the follow-up rounds, and in brackets the rounds after the first, which is
slower at every level (the expert tiers are still settling after the fresh prompt reads):

| Conversations at once | 60K each: all together | each | 131K each: all together | each |
|---|---|---|---|---|
| 1 | 66 (72-78) | 66 | 57 (69) | 57 |
| 2 | 74 (81-85) | 37 | 66 (77) | 33 |
| 3 | 81 (86-87) | 27 | | |
| 4 | 83 (87) | 21 | 76 (84) | 19 |

Sharing the step adds 11 to 16% to the total with two conversations and 17 to 34% with four, the smaller figures
in the settled rounds: a window column costs about 9 ms whoever's token it carries, and a conversation alone
already fills columns with its own drafts. What the sessions give is every client's progress at once and a kept
conversation each, not a multiple of the throughput. The follow-up prompts are read one after another, 0.4 s each
here: with four requests at once the last one's first token comes after 1.7 s and an answer already under way
pauses for 1.2 s (2.6 s and 1.8 s in the round after the fresh reads). Without `context_pool` the same 60K run
gives 69 / 75 / 83 tokens a second for one / two / four conversations.

What the larger reserved pool costs a conversation that is alone (the build before sessions against the build of
that day with the 1M pool): decode at 131K on a fixed step mix 60.6 tokens a second against 59.4, and 60.4 without
`context_pool` (the expert pool holds 1,324 slots with the 1M pool instead of 1,546); a fresh prompt of 32K
tokens 14.8 s against 16.8 s and one of 131K 54.6 s against 59.1 s (the prompt chunk is 26,112 tokens instead of
32,768); follow-up turns after a 33K conversation 2 to 3% slower. (Since 2026-11-26 the reserved pool is made of
the same 2 MB blocks as the dynamic one, set aside at the load; these figures are that earlier build's, and the
reserve is about 0.2 GB larger than it was.)

**Memory on demand, measured** on 2026-11-26 (the same machine, the base pack, `max_context: 524288`,
`dynamic_pool: true`), against the build before, which reserved the pool it needed for the same conversations.
The engine loads with 43 expert slots a layer and 32,768-token prompt chunks - a reserved pool gave 38 slots
without `context_pool`, 33 with 1,048,576 and 23 with 2,097,152 - and gives the pool up as the conversations fill:

| The conversations hold | Expert slots a layer | Prompt chunk | A 512K prompt read at that point |
|---|---|---|---|
| nothing | 43 | 32,768 | |
| 524,288 tokens (one conversation of 512K) | 38 | 32,768 | 279 to 282 s |
| 590,848 (four of 131K, each with room to grow) | 37 | 32,512 | |
| 1,048,576 | 33 | 26,112 | 270 s |
| 1,572,864 | 28 | 17,152 | 307 s |
| 2,097,152 (four of 512K) | 23 | 6,656 | 443 s |

The build before with `context_pool: 2097152` has the last line's pool and chunk from its load: it read one 512K
prompt in 427 s, and four in 467 to 575 s each - 35 minutes in all, against 22. Four conversations of 512K then
generate together at 71 to 72 tokens a second on either build (57 to 59 in the round after the reads), and none of
their requests waits for room.

Mapping a 512K prompt's 1.6 GB takes 0.06 to 0.16 s and a conversation's next 16,384 tokens of room 0.03 s at
the median (0.1 s at most) - nearly all of it moving experts out of the slots that go, the mapping itself is 19
microseconds a block; giving memory back takes 2 ms. Kernels, cuBLAS and copies run on mapped memory as on
allocated memory (within 2%, `device_map_test --bench`). Agent conversations of 131K against the build before with
`context_pool: 1048576`: a fresh read takes 58 to 69 s against 62 to 75 s. A recorded agent session of 34 turns at
111K to 131K, replayed token for token twice on each build: the turn reads take 5% less (102 s against 107 s in
all), decode runs at 58.0 tokens a second against 55.6, and 56% of the routed experts are found in the GPU pool
against 50%. Four conversations of 131K generating together: 82 tokens a second against 81 (62 against 63 in the
round after the reads) - with four of them the pool is nearly what it was.

Fidelity is what it was: the 23 agent cases at 20K, 60K and 131K are a mean KL of 0.00056 from the exact control
(0.00057 the build before). The tokens are not the build before's, and cannot be: on the 3090 alone, 384 greedy
tokens after a 4K prompt leave it after 112 - where the build before leaves its own tokens when its pool is capped
at 33 slots a layer instead of 38 (`MANTIC_POOL_GB`). An engine's sums depend on which experts its pool holds, and
the dynamic pool is another one. Along 398 teacher-forced tokens of two 20K cases its logits are a mean KL of
1.1e-4 from the build before's, which are 2.0e-4 from their own with the smaller pool.

Answers, with the 3090 alone on a deterministic placement: one conversation gives the tokens of the build before
sessions (768 greedy tokens). A conversation's answer beside one other request is, token for token, its answer
beside three - four different conversations, first answers and follow-up turns, with and without the repeat's
drafts - and on the token path (`spec=0`) its answer alone is its answer together. Through a shared window an
answer alone differed from the answer together in 7 of 33 comparisons of 64 tokens: a single column takes the
one-column kernels, whose sums run in another order, as a conversation's own one-token steps and draft windows
already do. Not measured: `--small` and `--coder` with several conversations.

The engine-side protocol: a `GEN` line may carry `rid=<id>`, that request's lines come back prefixed `@<id> `,
`STOP <id>` stops it alone, and the `READY` line says `mux=<n>`.

Larger contexts use more memory and can reduce expert residency and throughput.
Source-derived attention-cache sizes are approximately 0.79 GiB at 256K,
1.58 GiB at 512K, and 3.14 GiB at 1M. Selection masks alone require about
4.06 GiB for a 32K prefill chunk at 1M; automatic chunk sizing retains the
existing memory budget. These estimates do not establish hardware qualification.

Local functional checks on 2026-11-10 passed at 512K and 1M on both base and
overlay, using the RTX 3090 and Radeon 8060S together. Each run recovered keys
from the beginning, middle and end of a near-full prompt, completed 512 output
tokens at the exact capacity boundary, and passed prefix reuse, cancellation,
restart and HTTP checks. No process swap was observed. Automatic prefill chunks
were 26,880 tokens at 512K and 15,872 at 1M; cold-sequence prefill took about
249 seconds and 640 seconds respectively with weights already loaded.
These checks do not establish full numerical or coding qualification.
These historical results apply to the build tested on that date.

```sh
./mantic check
./mantic serve --port 18031 --detach
./mantic chat --port 18031
./mantic chat --port 18031 -p 'Explain this project in one sentence.'
```

The CLI supports `/help`, `/clear`, `/read FILE`, `/think`, `/nothink`, `/quit`,
multiline input ending in `\`, and Ctrl+C cancellation. It uses the existing
API process; it does not start another model or execute tool calls.

Stopping is immediate: `podman stop mantic`, Ctrl+C on a foreground `./mantic serve` and the screen's Stop end the
requests in flight at their next step - a prompt being read, reasoning or an answer alike; the client's stream ends
there with `finish_reason: length` (`max_tokens` on the Anthropic API) - refuse the ones still queued, and then end
the engine. Nothing is waited for: a stop does not let the model close its thinking and answer first (until 27 Nov
2026 it did, for up to 40 s). An engine that does not end its requests within 15 s is killed.

The original weights are the default. Prepare the optional overlay after
downloading its pinned patch to `overlay_file`, then select it at startup:

```sh
.venv/bin/python -m tools.restore_assets --ablate
.venv/bin/python -m tools.prepare_assets --ablate
./mantic check --ablate
./mantic serve --ablate --port 18031 --detach
```

### The tiers' routing profile

An optional `runtime/usage/prior.txt` orders experts by recorded frequency
when warming VRAM and RAM. It leaves routing decisions unchanged. Without
a profile the engine warms in expert number order.

For offline measurements use [the usage recorder](../tools/record_ds41_usage.py).
Its `corpus` command prepares prompts, `run` collects usage with a resolved
engine configuration and `profile` combines the measurements. Run the GPU
step inside the engine environment with serving stopped and the
[shared lock held](QUALIFICATION.md#hardware-checks). For the options, run
`.venv/bin/python -m tools.record_ds41_usage --help`.

A prefill calibration is bound to the pack's files - for a pack built over a patch (`--ablate`) the ones its shard
manifest names, the patch among them - and to the GGUF files beside the shards, except the vision projector
(`mmproj-*.gguf`), which only the image encoder reads (until 18 Nov 2026 putting it in the model folder made every
start after it run uncalibrated).

Changing the pack requires an idle restart. The launcher refuses to take a GPU
already owned by a compute process. It never automatically stops another
service. Base and overlay calibration use separate files in
`runtime/calibration/`; old calibration identities are never relabelled.

Endpoints: `/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/models`,
`/health`, `/status`, `/v1/status`, `/props`, `/slots`, and `/metrics`.
Streaming, reasoning, tool-call generation, prefix reuse and cancellation are
retained. Prompt overflow is rejected without truncation. Pictures are read
when a projector is detected or configured ("Images" above). Browser UI, MCP tool execution,
updating, remote experts and NPU execution are outside scope.

## Validation and provenance

```sh
./tools/test.sh
./mantic serve --mock --port 18031
```

The test script runs Python and native host checks without giving the container
GPU devices. Native GPU checks and model qualification must run serially with
the reference under `/tmp/abyss-ds41-gpu.lock` while the deployment is idle.
See the [qualification procedure](QUALIFICATION.md) and [current status](IMPLEMENTATION.md).

### Fidelity at agent lengths

DeepSeek V4.1's candidate-block attention begins past 16,384 positions, and much of what the profile switches on -
packed candidate masks, compact scoring, the decode index, column-wise windows, prompt windows - acts only there.
Until 13 Nov 2026 every quality case scored in this repository was at most 1,152 tokens long, so "lossless" rested
on kernel tests and short prompts, while an agent session runs at 20K to 270K tokens for dozens of turns. These
are the checks for that range; a change to the profile, the kernels or the sampler passes them before it is kept.

| | |
|---|---|
| Fixtures | `tools/make_ds41_long_fixtures.py prompts` renders agent transcripts through the chat template: a system prompt, four tools (read, bash, edit, write), tool calls whose results are this repository's files, then a request that needs the early context (an exact edit of the first file read, a heredoc with its numbers, a long write, a recall). `cases` joins them with a control run's own continuations into a manifest for `tools/assess_ds41_prepared.py score`: per prompt the start of the reasoning and the tool call after it. Token ids only. |
| Exact control | The same binary with every optional path off: the RTX 3090 alone, `MANTIC_DS41_PREFILL_REPRO=1`, byte masks, no compact scoring, index mode `legacy`, no prompt windows, no speculation. Deterministic, so a distance to it is the profile's and not the lanes' noise. |
| Score | Full-vocabulary teacher forcing of the control's continuations, 256 tokens a case: mean KL, NLL difference and top-1 agreement against the control. |
| Sessions | `tools/bench_ds41_agent.py`: one conversation of 48 to 60 turns (each turn continues from the state the last answer left, as the service does) over a scripted, read-only copy of this repository, sampled the way the service samples. Every turn is judged as a client sees it - a usable call, a call the tool rejects, a broken call block, no call, cut - and the engine's repetition-guard notices are kept with it. Nothing the model writes is executed. |

Measured on 13 Nov 2026, 23 cases at 20K, 60K and 131K tokens:

| Against the exact control | mean KL | top-1 | 20K reasoning / call | 60K reasoning / call | 131K reasoning / call | worst case |
|---|---|---|---|---|---|---|
| The engine and configuration of 10 Nov 2026 (`48d59e2`, before the profile's additions) | 0.0006 | 0.996 | 0.0009 / 0.0002 | 0.0008 / 0.0001 | 0.0007 / 0.0001 | 0.0015 |
| The profile, `89dc51f` | 0.0006 | 0.996 | 0.0008 / 0.0003 | 0.0009 / 0.0000 | 0.0008 / 0.0001 | 0.0016 |
| The profile, this engine | 0.0006 | 0.997 | 0.0008 / 0.0002 | 0.0009 / 0.0000 | 0.0007 / 0.0000 | 0.0016 |
| The control with the profile's switches on (RTX 3090 alone) | 0.0001 | 0.997 | 0.0001 / 0.0000 | 0.0002 / 0.0000 | 0.0002 / 0.0000 | 0.0004 |

That is inside the inherited gate (mean KL 0.001) at every length, with the packed masks, the decode index and the
windows all in use, and it is the distance the engine had before any of them. Most of it is the arithmetic of the
iGPU and CPU lanes, which the profile did not add: the control with the profile's switches on, still on the RTX 3090
alone, is at mean KL 0.0001 from the control without them (worst case 0.0004, top-1 0.997). The switches are not
bit-exact - a greedy answer parts from the control's at the first near-tie - but they move the model a sixth as far
as the lanes always have. The engine's own self-checks on the served configuration agree: 23,858 window columns and
8,632 index selections recomputed the exact way, none different. On the RTX 3090 alone this engine and `89dc51f`
give the same tokens run by run. At 262K tokens (one transcript, 426 scored tokens) this engine is at mean KL 0.0007
from the control - 0.0010 on the reasoning, 0.0001 on the call, top-1 0.965 and 0.994.

| Agent sessions | context | turns | usable calls | broken or rejected calls | guard notices | exact edits |
|---|---|---|---|---|---|---|
| The engine and configuration of 10 Nov 2026, nucleus 0.95 | 54K to 87K | 96 | 96 | 0 | 0 | 23 of 23 |
| No nucleus (`top_p` 1.0), `89dc51f` | 1K to 40K, 88K to 145K | 192 | 192 | 0 | 0 | 32 of 32 |
| Nucleus 0.95, this engine | 54K to 146K | 96 | 96 | 0 | 0 | 17 of 17 |

(The tool keeps token counts, not their text.)

Served answers were also replayed through the token path (35,603 tokens of 80 sampled answers at `top_p` 1.0): the
number of tokens the model itself rated below 1%, 0.1% and 0.01% was 221, 41 and 4 against 215.7, 39.3 and 6.6
expected from its own distributions - the speculative path and the lanes draw what the model says.
