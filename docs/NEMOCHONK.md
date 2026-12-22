# NemoChonk Nano with DMTP-5

Mantic serves up to four active text generations on the RTX 3090 and Radeon
8060S. Additional requests wait in the API's FIFO queue. The picker still starts DeepSeek
by default unless you change `default_model`.

## Start

Follow the [build instructions](../README.md#setup) to install the
engine and HIP library. To start from scratch, press `d` in `./mantic.sh`
and select **NemoChonk Nano Derisked + DMTP-5**. See [Derisked safetensors](#derisked-safetensors)
for the headless commands.

For an existing Preview GGUF, keep these directories beside your configured
`model_dir`, or specify the target under `models` and set
`nemochonk_dmtp_dir` as shown in [mantic.example.yaml](../mantic.example.yaml).

```text
NemoChonk-Nano-95B-A7B-Preview-GGUF/
    NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf
    tekken.json
    chat_template.jinja
NemoChonk-Nano-95B-A7B-Preview-Strata/
    NemoChonk-Nano-95B-A7B-DMTP5.strata
```

The [asset pins](../tools/nemochonk.py) identify these files. The first
check reads each file and writes a verification stamp beside it.
The picker offers the companion separately for an existing Preview target.

Select **nemochonk** in `./mantic.sh`, or run the following commands.

```bash
./mantic check --model nemochonk
./mantic serve --model nemochonk
```

From another terminal, try `./mantic chat --model nemochonk` or send a request.

```bash
curl -N http://127.0.0.1:18030/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk","messages":[{"role":"user","content":"Write a haiku about Rome."}],"reasoning_effort":"none","stream":true,"max_tokens":128,"temperature":0}'
```

The API accepts reasoning levels `none`, `low`, `high` and `max`. The default
is high. It streams reasoning, text and structured tool calls. The client
executes tools and sends results back. Image inputs are unsupported.

Give each parallel tool call a distinct nonempty string ID and include
that ID on its result. A single call and result may both omit the ID.
Tool names must be distinct and have no surrounding whitespace.
The API puts results in call order before rendering the positional Tekken
format. It rejects missing, duplicate or unmatched associations. Control
spellings in tool names, schema keys and argument keys remain text. A named tool
choice restricts the response to that tool. Disabling tools suppresses calls.
The collected response includes only complete JSON objects. Streaming clients
should wait for a successful tool finish before acting on argument deltas.
A token limit can cut off a streamed argument. A malformed call, including
a nested nonfinite number, prevents a successful tool finish for the batch.
Collected replies retain earlier complete objects. Stop strings match visible
answer text. A control token starts its own channel after any unmatched stop
prefix has been delivered.

NemoChonk accepts `top_k` from 0 through 262,144 and unsigned 64-bit seeds,
including 0, in configuration, shared settings and requests. Zero top-k
keeps the whole vocabulary eligible. With the default reasoning budget,
limits of five tokens or fewer suppress optional thinking to leave room for
an answer. The API keeps the reasoning header stable and appends an empty
thinking pair, falling back to the compact prompt when space is tight.
This changes the input IDs for some short replies. Temperature must be
nonnegative, top-p in (0, 1] and min-p in [0, 1]. Explicit nonnumeric,
nonfinite and out-of-range values are rejected before streaming.
Use integers for `max_tokens` and `max_completion_tokens`. A request
can use `0` or `-1` for the remaining context. Saved limits must be positive.

## Automatic drafter selection

Both models share [Strata’s DMTP-5 companion](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/tree/d0bfcb0caf0f74feb6537c84bc82a1efff98fb36).
To add just this 1.00 GiB file, select **NemoChonk DMTP-5 companion only**
or run the command below. It leaves registrations and `default_model`
unchanged. You can then select either installed target.

```bash
.venv/bin/python -m tools.restore_assets --model nemochonk-dmtp5
```

Set `nemochonk_dmtp_dir` to override the shared folder for both downloads
and serving. Otherwise Mantic looks beside `model_dir` and can reuse a
companion beside an externally registered target. The launcher checks
the file’s SHA-256 and stops on a mismatch. Only the DMTP-5 file is
downloaded from Strata. Ultra and Compact target packs are unsupported.

Derisked requires this file, including for upgrades from DFlash2. Preview
falls back to the existing `NemoChonk-Nano-95B-A7B-DFlash2/` directory
(`config.json` and `model.safetensors`) when DMTP-5 is absent.
`nemochonk_draft_dir` overrides that legacy location. No first-launch
benchmark runs, and earlier calibration results are ignored.
`./mantic check --model nemochonk` reports `drafter` and `calibration`.
Check `drafter` and `precision` at `/health` after launch. Drafter selection
is independent of the target’s precision.

The DMTP-5 implementation uses the one-layer recurrent proposal path from
the pack. It pairs the next input embedding with the preceding normalized
target readout, uses all 512 draft experts as routing candidates, and
scores a 65,536-token shortlist with a two-bit proxy and rescoring.
The shortlist and the 8,192-entry INT8 attention ring are draft-only.
The target retains its full vocabulary and original KV formats. A CUDA
graph proposes up to six tokens in sequence, stopping on low confidence.
The target verifies candidates across all active sessions. Each slot
checkpoints its own previous readout and ring. After rejection the next
step sees only committed cells. Accepted descendants are refreshed from
verified states. This implementation uses neither the auxiliary slot LoRA
tensors nor the Ultra pack's token-frequency table.

Native benchmarks use the same selection as serving. They accept `--dmtp` to require DMTP-5 or `--dflash2`
to reproduce historical Preview comparisons.

## Derisked safetensors

Select `nemochonk-derisked` in the picker or use the commands below.
The downloader takes seven files from [Blackfrost Research](https://huggingface.co/Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked/tree/1871c11f1f0132a62c12be506f7b08cff56868df)
and adds the shared DMTP-5 file. It verifies all eight files before registering
the model. Allow 64.4 GB for a fresh download. The two Preview variants can
coexist. For a different location, add a `models:` entry as shown in
[mantic.example.yaml](../mantic.example.yaml). The API model ID is
`nemochonk-derisked` even when you use a custom picker name.

```text
NemoChonk-Nano-95B-A7B-Preview-Derisked/
    consolidated-00001-of-00004.safetensors
    consolidated-00002-of-00004.safetensors
    consolidated-00003-of-00004.safetensors
    consolidated-00004-of-00004.safetensors
    consolidated.safetensors.index.json
    params.json
    tekken.json
NemoChonk-Nano-95B-A7B-Preview-Strata/
    NemoChonk-Nano-95B-A7B-DMTP5.strata
```

```bash
.venv/bin/python -m tools.restore_assets --model nemochonk-derisked
./mantic check --model nemochonk-derisked
./mantic serve --model nemochonk-derisked
```

The [reader](../src/nemochonk/shards.cpp) loads the four original shards
directly. It needs no Preview GGUF, extra model copy, pack or calibration.
It checks each tensor against the shard index, folds the 72 sublayers into
40 text blocks, applies the block FP8 scales, and rearranges the recurrent
weights and MXFP4 experts in memory. The API uses the shard tokenizer and
the bundled [Tekken template](../serve/nemochonk-chat_template.jinja).
This path uses DMTP-5 for speculation and supports text only.

To use the staged build without an installation, build the
`mantic-nemochonk` target and set `nemochonk_staged: true` in the local
`mantic.yaml`. The picker and CLI then check both file hashes against
`build-dev/src/nemochonk/BUILD.json`. This setting applies to both
NemoChonk models. DeepSeek and vision keep their installed paths.

## v0.3.0 validation

The release candidate `1e85e5c1102d` with HIP helper `17d59888a183`
ran on the RTX 3090 and Radeon 8060S with DMTP-5. The Derisked checks
used both BF16 and `--quantize`. For each precision, four simultaneous
requests mixed greedy and seeded sampling at 96 and 2,052 prompt tokens.
The engine verified speculative target rows against 384 plain reference
rows, each with 262,144 FP32 scores. The controls placed all routed experts
on the Radeon. The cache boundary test used another 304 plain rows per
precision. Cancellation of a fourth request, retry, forced host spill,
4,140-token replay and replacement passed.

Preview controls at 96, 2,044 and 4,092 tokens also matched the saved
[optimized build](#preview-prompt-and-decode-measurements) byte for byte
on 576 BF16 rows and 541 S8_K rows. One sampled S8_K sequence reached
the stop token early. These tests compare each precision against its own
controls. They cover short Derisked workloads. The long-context and
throughput tables below use Preview.

### Earlier Derisked checks with DFlash2 on 21 December 2026

All four published shard digests, the index, params, tokenizer, template
and DFlash2 files passed their pinned checks. A host comparison linked
the staged reader and used the saved CUDA table from the Preview GGUF
conversion for residual and decay factors. Across 1,048 text tensors
(57,917,205,052 bytes), all 28,672 routed expert matrices matched the
original GGUF. The 68 changed matrices comprised 26 attention outputs,
21 routed latent up projections and 21 shared expert down projections.
All 68 matched a separate conversion from the Derisked shards byte for
byte, including all 27 scaled matrices.

The real tokenizer and template passed OpenAI and Anthropic requests
with a mock engine. The installed GPU engine loaded the shard directory
and completed 54 short checks with a 56-token limit and `--check-rows`.
The generated tokens, prompt logits and target rows matched plain decoding
within this model. This checks speculation against the same implementation.
An independent GPU reference comparison and the session throughput results
below cover only the original Preview model.

## Optional S8_K weights

Use `./mantic.sh --quantize` and select either NemoChonk model, or pass
the flag directly when starting the service.

```bash
./mantic serve --model nemochonk --quantize
./mantic serve --model nemochonk-derisked --quantize
```

Choose one command. The flag applies to the whole process. Check
`precision` in `/health` for `bf16` or `s8_k`. To switch back, restart
without the flag. The API model identifier and request parameters are
unchanged. No converted pack is written. Each startup repeats the
conversion from the pinned local files.

After reconstruction of the target weights, the loader applies a
normalized 128-point Walsh–Hadamard transform along input columns.
Strata S8_K represents 256 weights with an FP16 scale, four unsigned
subscales and 256 signed bytes. Mantic expands each subscale to FP32
for the inner loop, using 1.0625 bytes per weight on the RTX. Prompt
GEMMs use Ampere INT8 tensor cores. Verification uses DP4A with two
signed activation planes and a fixed reduction order. Unused VRAM
goes to the existing expert cache, which can still shrink as KV grows.

The embedding lookup, router, latent projections, recurrent state,
normalizations, MXFP4 experts, BF16 KV and DFlash2 retain their existing
formats. DFlash2 retains its BF16 output shortlist when the target
head uses S8_K. DMTP-5 builds its proxy from the selected output head.
Both drafters work with either target precision.

## Concurrent conversations

The picker and API use four sessions by default. Set `nemochonk_sessions` in
`mantic.yaml` to an integer from 1 to 4 to lower the limit. The setting is
specific to this engine. Each session has the full configured context, up to
262,144 tokens including the reply. A single client can use the engine on
its own without waiting for a batch to fill.

Send the full message history on each turn. The engine finds a matching idle
session by token prefix. Each holds its own recurrent state, attention keys
and values, draft history and last prompt snapshot. Simultaneous branches
require separate histories. A fifth unrelated conversation can replace an idle one.
The worker considers the cache hits of all commands admitted together
before assigning slots in FIFO order. It prefers to evict a duplicate
checkpoint over the last copy of another conversation. It never waits
for more commands to form a batch.

Tekken reuses exact plain spans between template controls. A process
retains at most 64 such spans and 32 MiB of text and token tuples per
tokenizer. The cache is in memory and shared across sessions. Changing
one span recomputes that entire span to preserve boundary merges.

An exact repeat restores the full prompt and logits. For an extension, the
engine restores the last complete prefill block and processes the remainder
again. Blocks end at 512 tokens or at a user or tool-result boundary after
at least 32 tokens. This keeps short prompts together and makes the prefill
shapes reproducible after eviction. A follow-up processes the preceding
assistant answer as part of the new prompt. This costs more prompt work
than retaining speculative verification state. The API reports only the
tokens actually reused. A forced call suppresses thinking for that answer
while keeping the history's reasoning setting stable.

The native scheduler interleaves prompt work at transformer block boundaries.
It rotates through prompts, with a separate residual and saved readouts for
each unfinished chunk. A standalone prompt can seed layer timing estimates
for later arrivals in the same row range. A cached extension can go first
when its last block fits the estimated time left before decode and
the competing prompt has at least 256 tokens left to process. Short
follow-ups keep their relative order. The next dispatch resumes round-robin scheduling at the displaced prompt.
During decode, DFlash2 batches its projections across sessions. DMTP-5
queues one proposal step for every active chain before waiting for the
results once per depth. Each chain keeps its own recurrent readout.
The target verifies
candidates together in either case. Attention, convolution,
recurrence, branch rollback, sampling and cancellation are isolated by request.
The verifier reserves a root and at least one proposal per concurrent decoder, then
allocates spare rows by observed acceptance. Its starting order rotates.
Pairs normally share eight target rows. They can use twelve at a mean
context of 196,608 tokens or more. Three or four decoders can use twelve
from 98,304 tokens. Slow rounds reduce that budget. While another prompt
is being read, the budget stays at eight rows or drops to six for a slow
pair or trio. The scheduler estimates layer times separately for different
chunk sizes. During decoding it budgets up to 45 ms between rounds for
chunks of at least 256 tokens and up to 65 ms for smaller ones. It records
CUDA events across a slice and waits once at its end. These budgets guide
when to yield. An individual layer can run longer.

`/metrics` reports capacity and current clients under `live.sessions` and
`live.capacity`. The dashboard shows the peak verification batch on the last
request. Completed requests report `joint_rounds`, `peak_batch`, total mapped
GPU attention bytes (`kv_bytes`), additional host spill (`host_bytes`) and
the average number of allocated expert slots per routed layer
(`hot_ranks`). After a cache resize, individual layers can still be
filling those slots. A joint round counts one target verification
shared with at least one other decoder.

## Execution

* By default the CUDA coordinator keeps the BF16 dense weights, FP32 wide residuals and
  recurrent state and the selected drafter on the RTX 3090.
  Ordered execution maps the embedding table from host memory to free
  1.5 GiB for inference. The target uses all 262,144 vocabulary entries.
  The pinned GGUF stores target normalization and convolution coefficients
  in FP32. All 2,620,416 of those entries were checked to have zero low
  16 bits, so loading them in BF16 preserves their values exactly.
* Routed experts stay in MXFP4. The loader separates each block's exponent
  and packed nibbles. It groups up to eight routes for each expert. The
  Radeon reads host-resident experts directly. The RTX processes its own
  resident subset. The native benchmark also exposes CPU and mixed paths.
  At startup the CPU computes BF16 rounding thresholds for the clamped
  activation using the same FP32 hyperbolic tangent as the shard control.
  This keeps expert results consistent when a cache resize moves work
  between CUDA and HIP. The host test checks the exponent and all 32
  nibbles of every block after repacking a synthetic 768 × 4,096 expert
  matrix.
* The ordered expert kernels group jobs by their actual width from one
  through eight. They transpose each latent block once, preserving the
  original FP32 operations, including the separate arithmetic for isolated
  routes and verification. The RTX also groups verification routes.
  On the Radeon, a byte permutation unpacks four signed MXFP4 values
  during both prefill and verification. CUDA uses an equivalent lookup
  and converts two pairs of half values to FP32. Ordered execution transfers the original
  BF16 latent rows to the Radeon. Both devices store the transposed
  latents and already rounded expert activations as 16-bit words. They
  expand them to FP32 in registers. During prefill the RTX reuses those
  activations across two output rows for groups of two and four output
  rows for larger groups. The Radeon uses four rows on the up projection
  for groups of at least three. On the down projection it pairs rows
  only for full groups of eight. Each row keeps its own eight partial
  sums. Verification and single routes still use one row at a time.
  Only the computed FP32 routes come back. The final merge uses the
  original weight indices and reduction order. Keep the matching
  engine and Radeon helper together. The interface is `nemo_helper_v5`.
  During verification the Radeon reads small dispatches directly from
  mapped host buffers. It can write ordered routes into CUDA-pinned memory
  when HIP accepts the registration. Otherwise it copies through its own
  staging buffer. Sorting the merge mask overlaps expert execution.
  For prompt blocks of at least 128 rows, each layer estimates its work
  from route and group counts. When the RTX has more than three times
  the estimated work of the Radeon, it can send whole eight-route groups
  to the Radeon. This ratio was tuned on the 3090 and 8060S. The group
  membership and the order of the final sum stay fixed.
  During ordered DMTP-5 verification of two or more rows, the scheduler
  counts groups that already need the Radeon. If they account for less
  than 30% of all groups, it can send additional single-route groups
  up to that share. A resident weight still counts as a cache hit when
  the Radeon computes its output.
* The initial expert order uses fixed per-layer counts from a separate
  source-code calibration. It contains no client history. The host still
  groups resident verification routes before dispatch. Ordered DMTP-5
  keeps the same total cache budget, in allocations of 28 experts.
  The first six routed layers spent the most time waiting for the Radeon
  in Preview traces. In every fourth allocation among the first 256,
  each of these layers receives two extra slots from twelve later layers.
  For example, 176 allocations give the first six layers 264 slots each,
  twelve layers 132 each and the other ten 176 each. Above 256 allocations
  that difference decreases until every layer holds all 512 experts.
  Cache shrink removes the most recent allocations first.
* Each routed layer can replace up to five RTX experts per prompt chunk
  of at least 256 rows. A candidate's lower route count over two such
  chunks must reach twice the resident's higher count, with a minimum
  of two. The transfer budget rises with the number of remote routes.
  The copy stream waits for local readers of any occupied victim slot.
  Two staging buffers allow the next layer to proceed while the copy
  completes. Each layer waits for its own uploads before reading those
  weights. Ordered prompts of at least 64 rows return expert results on
  a separate stream. Cache resize waits for pending copies before freeing
  any rank. The same upload budget applies during concurrent decoding.
  At startup the engine loads all allocated ranks. When shorter histories
  free space later, layers fill new slots from demand within their normal
  transfer budgets. Vacant slots need no eviction.
* Verification tracks recent demand separately by layer, discounting
  older observations by 1/32 per round. Each expert earns at most two
  votes per round. A layer with at least eight slots can stage one
  replacement when its turn comes. One DMTP-5 decoder rotates through
  ten sets of layers, allowing two or three uploads per round. Multiple
  decoders rotate separately through four sets of seven. The longer
  solo rotation reduces PCIe contention during short drafts. DFlash2
  retains the four-set rotation.
  A candidate needs at least two votes and twice the resident score.
  Uploads overlap the next draft. The engine rechecks both experts'
  locations after intervening prompt work or cache resizing. CUDA waits
  on a separate event for each affected layer. Two staging buffers keep
  the CPU from overwriting an upload in progress.
* The configured context defaults to 262,144 and is capped there for this
  engine. CUDA virtual memory grows in 4,096-position increments and
  releases expert slots as needed. The service reserves eight positions
  when fitting replies. Four full BF16 attention caches take 10 GiB.
  Under pressure the engine moves prompt snapshots, then individual key
  and value arrays, to mapped host memory. Attention index keys stay on
  the RTX. Spill buffers grow with the mapped extent. When shorter histories
  free enough space, the engine brings arrays and snapshots back to the RTX,
  releases their pinned buffers and refills the expert cache. Idle sessions
  release cancelled reads with no checkpoint and discard long decode tails.
  A single extra page may stay mapped for a repeated answer until spill.
* The target supplies the first token. DFlash2 consumes readouts from
  blocks 0, 10, 19, 29 and 39. Intermediate chunks skip the vocabulary
  projection. Each draft layer skips a chunk when the remaining prompt
  will overwrite its entire padded ring. If all layers skip it, the target
  omits the draft readouts too. Its four sliding layers keep 4,096 positions
  each. The global draft layer keeps a bounded 16,384-position history.
  DFlash2 refreshes its history by projecting up to eight accepted rows
  together, then writing each session's keys and values to its own ring.
  Wider spans keep their original matrix shapes. Draft attention computes
  the ring offset once for each contiguous 128-key partition.
  Draft prediction uses the first 65,536 head rows and a trained top-32
  pair selector. These bounds apply only to proposals.
* Automatic decoding can copy a continuation of an exact four-token
  suffix of the current request, or briefly probe target-only decoding
  after costly misses. Eight consecutive solo draft rounds that commit
  only the root can trigger four target-only rounds if the measured cost
  per token exceeds the target-only estimate. A declined proposal counts
  toward this streak without adding a fictitious offer to acceptance stats.
  Copied candidates go through normal verification.
  Only committed tokens enter the suffix index. A new job resets it.
* The target checks a linear path or a best-first tree. Each row sees
  only its ancestors. After rejection, the engine restores recurrence and
  convolution state, compacts accepted KV rows and absorbs only committed
  features. The controller estimates milliseconds per committed token
  from observed acceptance and round times. An invalid draft row disables
  speculation for just that session and step. Verification uses its pending
  target token. A failed cuBLAS operation ends the worker with its status
  and matrix dimensions before the affected scores can be used.
  For prompts of at least 32 rows, the recurrent convolution reads
  directly from the projection. Each tile reads its three preceding rows
  and only the first tile reads and updates saved state. Full DMTP-5
  prompt blocks reuse CUDA graphs for the recurrent layers. Verification
  also reuses captured graphs for the routed merge.
  Prompt attention uses three radix passes to select 2,048 positions,
  taking the earliest positions at a tied cutoff and preserving key order.
  Long-context verification computes the sparse attention cutoff using
  parallel radix histograms and retains key order across partitions,
  even at tied scores.
* Greedy verification reduces all rows with two CUDA launches. For top-k
  from 1 through 64, CUDA returns the best 64 scores in stable token
  order. The CPU applies the original filters, probability sums and
  random draws. For a larger or disabled top-k, the engine can also
  use these 64 scores if the last score falls strictly below the inclusive
  min-p threshold. A tie at that boundary, disabled min-p or an incomplete
  list sends the full row to CPU selection. It uses AVX2 when available,
  a partial sort for small top-k lists and a stable radix sort for large sets.
  Ties follow token ID order. For sampling
  the target draws once from its full filtered distribution, then follows
  a matching child if present. An unmatched draw starts the next round.
  No random draws are spent on unvisited rows. Plain decoding is a benchmark
  control. The default sampler uses temperature 1, top-p 1 and min-p 0.005.

## Reproduce the checks

Stop the service before measurements. The runner takes
`/tmp/abyss-ds41-gpu.lock` and uses the installed binary in Mantic's normal
container. Solo logs, prompt logits and JSON go under `artifacts/nemochonk/`.
Session measurements go under `artifacts/nemo-sessions-*/` with per-token
timestamps and results in `results.jsonl`. Run the score checks separately
from timing.

```bash
./tools/test.sh
.venv/bin/python -m tools.bench_nemochonk --check-rows
.venv/bin/python -m tools.bench_nemochonk --boundary 2048 --tokens 32 --check-rows
.venv/bin/python -m tools.bench_nemochonk --tokens 56 --check-rows --reference /opt/Strata/build-nemochonk/strata-nemochonk
.venv/bin/python -m tools.bench_nemochonk --contexts --tokens 32
.venv/bin/python -m tools.bench_nemochonk_sessions --suite parity --compare-placement
.venv/bin/python -m tools.bench_nemochonk_sessions --suite parity --cache-mib 96 --lengths 4092
.venv/bin/python -m tools.bench_nemochonk_sessions --suite anchor
.venv/bin/python -m tools.bench_nemochonk_sessions --suite cancel --compare-placement
.venv/bin/python -m tools.bench_nemochonk_sessions --suite spill
.venv/bin/python -m tools.bench_nemochonk_sessions --suite mixed
.venv/bin/python -m tools.bench_nemochonk_sessions --suite cached --arrivals
.venv/bin/python -m tools.bench_nemochonk_sessions --suite agents
.venv/bin/python -m tools.bench_nemochonk_sessions --suite solo --sessions 1
```

Both benchmark programs accept `--model nemochonk-derisked` and `--config`.
For Derisked the reference program receives the selected shard directory
directly. For the GGUF it needs the original
`NemoChonk-Nano-95B-A7B-Preview` folder beside the GGUF directory. It compares
the last prompt logits on the same arithmetic, Python and Italian prompts.
The checks require equal top tokens, KL at most 0.001 nats and absolute
NLL change at most 0.01 nats on the reference top token. The paired run
compares target-only, linear and automatic modes with identical
placement in one process. DMTP-5 proposes a chain of up to six tokens
and may decline to draft on a low-confidence step. Only the DFlash2
fallback tests tree proposals. The paired run resets the prompt cache
between cases.
`--check-rows` additionally compares all 262,144 FP32 scores before every
draw to the plain run, byte for byte. It also checks the terminal draw.
A benchmark that copies scores to the host includes that overhead.
The boundary check starts four tokens before sparse attention takes over.
Use `--boundary 4096` to test cache growth and the draft sliding window.

The context run extends one repeated sequence. Its prompt times cover
newly processed tokens, with reuse reported separately. The other expert
policies are measurement controls. Specify both `--prefill` and `--decode`
to compare `cpu`, `hip` and `mixed` against the default `ordered` layout.
These policies have different reduction orders and may produce different
logits. The service uses ordered execution for both phases.

The four-slot `parity` suite checks both sampled and
greedy decoders against independent solo runs. `--compare-placement` runs
all routed experts on the Radeon for the controls. Under `--check-rows`
the worker verifies reference and speculative requests in separate batches.
Each control writer needs a distinct control number until it finishes.
`--suite cancel --compare-placement` checks both policies while a second
request is active. `--cache-mib` caps the
dynamic GPU cache budget to force host spills. `anchor` uses one slot to
compare speculative and plain decoding after restoring the same prefix. It
requires exact agreement against cold prefill for both conversation turns
and raw extensions. `spill` runs one slot under a 64 MiB cap, verifies
replay with host KV and checks memory reclamation after a replacement.
`mixed` submits cold
prompts during generation and accepts a list of time budgets in `--slices`.

`cached` sweeps row budgets on repeated input, with optional prompt
additions to a fourth agent while the others stream. `agents` starts with
the solo control, fills the other three histories and measures multi-turn
requests with the preceding generated answers. It renders each chat turn
with the serving template, including removal of empty thinking markers.
The `solo` command repeats
the first part of `agents` with a different slot count. Both long suites process
over a million tokens and can take over an hour each. Aggregate decode
speed counts only tokens between the last first token and the first last
token of the active streams. Turns per minute include prompt work. The
timings include native transport and exclude HTTP and tokenization.

### Compare original and quantized scores

The native benchmarks accept `--quantize`. Use `--check-rows` for exact
speculative checks within a mode. Compare modes separately with the
teacher-forced runner, using the staged executable by default. Allow
about 16 GiB of temporary disk space under the checkout.

```bash
.venv/bin/python -m tools.score_nemochonk --quantize --out artifacts/preview-scores
.venv/bin/python -m tools.score_nemochonk --quantize --model nemochonk-derisked --out artifacts/derisked-scores
```

The runner records at least 5,760 plain target draws per model, including
EOS, on cold greedy and cached sampled tasks. It forces the same tokens
through the converted model, checks the histories and cache hits, and
compares full-vocabulary FP32 logits before filtering. The gate for each
model is at least 98% top-1 agreement and mean KL(original || S8_K) at
most 0.01 nats. NLL change is measured on the committed reference tokens.
A positive change means the converted model assigned lower probability
on average. Free-running answers can diverge after a single changed draw.

## Comparing staged NemoChonk builds

Keep the executable and matching HIP library for each build in a separate
directory under the checkout. Both benchmark tools accept `--binary-dir`.
The session tool also accepts `--staged` for `build-dev/src/nemochonk`.
Neither option installs the engine. Each session run records both binary
hashes, input token hashes, actual reuse, output IDs and timing data.
The paired suites also record the request limit, sampler and scheduler
options. Replace the mixed workload with `--sampling sampled` for top-k 40,
`--sampling greedy` for temperature zero or `--sampling default` for
temperature 1, top-p 1, top-k 0 and min-p 0.005. The parity suite compares
shortlist draws and the resulting random generator state against full
CPU sampling. Successful paired runs write `run.json` after the engine exits.
The assessor checks the complete planned matrix, build identities, asset
pins, workload settings and result checksum. Use `--legacy` only for
historical pairs that predate completion manifests. Those results lack
the same assurance of completeness.

For diagnostics, add `--profile` to the session benchmark. At shutdown,
`engine.log` reports prefill and verification separately. Host times cover
the routing fence, group preparation and launch, the wait for Radeon
results and the wait for reusable upload buffers. CUDA events measure
local expert execution and the interval until both results can merge.
Host and CUDA intervals overlap. Keep profiling off for timing comparisons.

By default, `throughput` tests one through the configured number of slots.
Use `--sessions 1` for the one-slot configuration. At each concurrency
level the suite sends independent fresh prompts
with a one-token reply, repeats the cached prompts, then appends the
generated answers and user questions through the chat template.
With `--arrivals`, a separate cold prompt arrives after all one to three
active decoders have produced eight tokens. The runner requires prompt
progress while they generate. Mixed turns/min counts all completions
through the last reply, including the new arrival. The mixed decode rate
and gaps cover only the original streams.

For example, with a baseline frozen in `artifacts/base`, run the following
from the repository root. Choose new output names for each run.

```bash
bench=(.venv/bin/python -m tools.bench_nemochonk_sessions)
args=(--suite throughput --lengths 4096 --arrivals --tokens 96 --repeats 3)
"${bench[@]}" --binary-dir artifacts/base "${args[@]}" --out artifacts/before1
"${bench[@]}" --staged "${args[@]}" --out artifacts/after1
.venv/bin/python -m tools.assess_nemochonk --pair artifacts/before1 artifacts/after1
cat serve/server.py serve/engine.py >artifacts/agent-source.txt
"${bench[@]}" --staged --suite throughput --lengths 16384 32768 --arrivals \
  --tokens 96 --repeats 3 --document artifacts/agent-source.txt --out artifacts/long1
"${bench[@]}" --staged --suite sustained --lengths 4096 --tokens 640 \
  --document artifacts/agent-source.txt --out artifacts/sustained1
"${bench[@]}" --staged --suite cancel
"${bench[@]}" --staged --suite capacity --tokens 96 --repeats 3
```

Pass multiple `--pair` arguments to compare separate processes. The tool
checks the same cases, inputs, sampler choices, reuse, finish reasons and
output tokens across runs. It reports medians within each process, then
the median of paired percentage changes. Run both builds in alternating
order. `capacity` grows four histories through 65,536, 131,072 and 261,120
tokens, checks cached decode with the automatic controller, then fills
four 262,144-token windows. The `--repeats` count also applies to the
last 32-token group. `cancel` interrupts a cached extension while three
other decoders run and verifies both the survivors and a retry. The retry
must discard a partially overwritten prompt. A cancelled extension of a
fully sealed 4,096-token prompt must still reuse all 4,096 tokens and
match the cold continuation.

The `sustained` suite sends a fresh prompt during one, two and three
long answers. Each original stream must emit a token after the new
request's first token. Increase `--tokens` for larger prompts. For
all arrivals, `tools.assess_nemochonk` also reports completed prompt
tokens and aggregate and per-client output rates from submission through
the earlier of the new first token and the first original stream's last
token. Only completed prompt blocks count toward input progress.
The assessor reports the longest gap and worst client p95 among gaps
intersecting that interval. It also times the first progress report at
or beyond 1,024 tokens and indicates whether all clients were still
generating then.

For cross-build score checks, run the same `parity` or `anchor` suite
with `--export-controls` on both builds and compare the two `controls.bin`
files with `cmp`. Each plain draw appends one 1 MiB FP32 row in fixture
order, including any terminal draw. A baseline predating the export
option needs the export instrumentation alone. Speculative draws are
checked against the corresponding plain rows in each process.
Keep these checks separate from the timing runs.

## Preview correctness checks on 22 December 2026

The post-release checks used the original Preview GGUF with DMTP-5 on the
RTX 3090 and Radeon 8060S. Each target precision has its own reference.
The comparison includes all 262,144 FP32 scores for every visited draw,
including EOS. The checks exercise both greedy and seeded sampling.

| Comparison | BF16 reference draws | S8_K reference draws | Result |
| --- | ---: | ---: | --- |
| Ordered placement against v0.3.0 | 576 | 541 | Byte-identical |
| Radeon controls against v0.3.0 | 576 | 541 | Byte-identical |
| 940 MiB cache, including a repeated short prompt | 768 | 733 | Byte-identical |
| Restored boundaries against the preceding post-release build | 304 | 304 | Byte-identical |

With three other sessions decoding, a retry after cancellation reused
all 4,096 tokens of an intact checkpoint and matched a cold replay.
A cancellation after overwriting a partial checkpoint correctly forced
a fresh read. The separate 64 MiB cache test moved 16 MiB of KV to host
memory and reclaimed it when the long history was replaced.

For a timing comparison against `6c9b9ab`, each of three trials per
precision primed two slots together. With one peer decoding, the test
cancelled a 96-token extension after a partial block and retried it.
The original worker reused zero tokens. The updated worker reused
4,096 every time. The first score vector and all 12 answer tokens
matched in each pair.

| Median time to first token on retry | Before | After |
| --- | ---: | ---: |
| BF16 | 2,338 ms | 98 ms |
| S8_K | 2,440 ms | 92 ms |

With the device cache limited to 300 MiB, four histories between 8,160
and 8,288 tokens exercised the DMTP-5 ring boundary. Host KV peaked at
216 MiB and returned to zero after all four histories were replaced.
The run included a cold arrival during decoding and a partial rewind
to token 7,680. All 328 plain score vectors per precision matched
`6c9b9ab` byte for byte.

Unequal-length sessions exercised 17, 511 and 512-token chunks and
context limits of 103, 2,057 and 4,099 tokens. The 2,057-token controls
matched byte for byte with CUDA graphs enabled and disabled. Mixed
MXFP4 groups of one through eight routes matched on both GPUs.
Compute Sanitizer reported no memory, initialization, synchronization
or race errors in the native device tests. The DFlash2 selector was
tested with synthetic inputs only.

For the separate quantization comparison, the agent fixtures now
encode control spellings in source code as literal user text. The
runner replayed the same prompts, cache states and BF16 token histories
through S8_K. Top-1 agreed at 7,405 of 7,492 positions (98.84%). Mean
KL(BF16 || S8_K) was 0.00154 nats. This corpus differs from earlier
score runs that interpreted source literals as template controls.

These runs did not exercise the Derisked checkpoint or four simultaneous
full 262,144-token windows.

## Preview expert scheduling and MXFP4 measurements

The build from `6c9b9ab` (engine `adc9cae6c08b`, HIP `65a04e2d800e`)
ran against the installed v0.3.0 pair (`1de67056fe5e`, HIP `b773d6eb7e6e`) on the
RTX 3090 at 250 W and Radeon 8060S. Both used the same Preview GGUF,
DMTP-5, four configured slots and the 262,144-token context setting.
All comparisons use the same target precision on both builds. BF16 is
still the default. S8_K requires `--quantize`.

### Fresh prompts and rendered follow-ups

Each build ran `tools.bench_nemochonk_sessions --suite throughput --dmtp
--lengths 4096 16384 32768 --repeats 3 --tokens 96 --arrivals` once per
precision. The 94 groups include warm-up, one fresh prompt per session
at each size and concurrency level, three cached repeats and three
rendered chat extensions. The first client uses greedy decoding and
alternate clients use seeded top-k 40 sampling. The prompt body repeats
source text. A separate coding replay below uses different files and
tool results.

The paired assessor matched input hashes, sampler settings, cache reuse,
finish reasons and generated tokens. Each percentage compares the medians
within a build at one size and session count. The table gives the median
and range across 12 combinations, or nine for arrivals. The arrival
test submits another prompt during one to three active answers. The
overlap ends when that prompt gets a token or an original answer ends,
whichever comes first. Lower gaps and first-token times are better.

| Measurement | BF16 | S8_K |
| --- | ---: | ---: |
| Fresh prompt tok/s | +22.7% (+16.6% to +23.2%) | +21.6% (+20.2% to +22.3%) |
| Cached decode tok/s | +3.6% (−0.2% to +4.3%) | +3.9% (+0.8% to +6.0%) |
| Rendered follow-up turns/min | +3.2% (+1.1% to +6.1%) | +5.7% (+3.5% to +7.1%) |
| Turns/min including the arriving prompt | +19.7% (+13.8% to +20.7%) | +19.3% (+13.7% to +20.2%) |
| Existing streams during overlap, tok/s | +1.7% (−1.3% to +4.6%) | −0.3% (−1.9% to +3.2%) |
| Worst client p95 gap during overlap | −2.7% (−6.9% to +2.6%) | +0.8% (−6.2% to +5.4%) |
| New prompt time to first token | −16.7% (−17.3% to −12.4%) | −16.4% (−16.9% to −12.3%) |

These are the new aggregate rates at each session count. Cached decode
counts only the time all answers overlap. Follow-up turns/min includes
time spent processing the extension.

| Target | Prompt | Prefill tok/s, 1 / 2 / 3 / 4 | Cached decode tok/s, 1 / 2 / 3 / 4 | Follow-up turns/min, 1 / 2 / 3 / 4 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 4,096 | 1687 / 1818 / 1781 / 1783 | 97.4 / 148.3 / 183.8 / 222.1 | 59.4 / 80.5 / 92.1 / 107.1 |
| BF16 | 16,384 | 1760 / 1769 / 1767 / 1768 | 94.0 / 152.1 / 195.5 / 216.2 | 55.5 / 85.6 / 87.3 / 102.3 |
| BF16 | 32,768 | 1735 / 1743 / 1743 / 1742 | 83.6 / 155.0 / 188.6 / 212.2 | 49.9 / 81.9 / 90.9 / 104.5 |
| S8_K | 4,096 | 1719 / 1729 / 1727 / 1721 | 108.2 / 163.0 / 204.0 / 238.4 | 64.8 / 90.2 / 100.9 / 115.8 |
| S8_K | 16,384 | 1698 / 1677 / 1677 / 1678 | 110.0 / 171.2 / 202.7 / 247.7 | 66.8 / 90.3 / 102.2 / 117.4 |
| S8_K | 32,768 | 1665 / 1654 / 1654 / 1655 | 97.8 / 172.3 / 207.4 / 235.3 | 62.3 / 102.2 / 108.2 / 116.3 |

A second 4K run reversed the build order. Fresh prompt throughput
and follow-up turns/min improved at every session count in both runs.
The one lower cached decode median was BF16 with one active session
at 4K, down 0.18% and 0.31%. The middle of three repeats slowed down
slightly in each run. The first and third repeats were faster, giving
0.42% and 0.32% higher aggregate throughput across the three repeats.
An extended 4K run kept four slots configured and one active. Over
12 identical cached turns, BF16 median decode rose from 99.9 to
102.6 tok/s (+2.7%). Only the second turn was slower.

### Sampled coding turns after v0.3.0

Each client started with a different coding task of about 4K tokens,
then submitted ten cached follow-ups with tool results. The replay
used temperature 1, top-k 64, top-p 0.95, min-p 0, seed 1017 and up
to 192 tokens per answer. Three additional synchronized decode rounds
measured aggregate output while all clients were generating.

The table compares v0.3.0 with the optimized engine. It shows the
median of two runs per build, reversing the build order for the second
pair. Within each pair, the inputs, generated lengths, cache counts
and finish reasons matched. This replay records lengths for the answers.
The separate traffic and score tests check token identity. All 16 paired
comparisons improved both completed turns/min and synchronized decode.

| Target | Sessions | Turns/min | Change | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 24.05 → 26.29 | +9.3% | 1276 → 1534 | 107.1 → 109.7 |
| BF16 | 2 | 29.50 → 32.47 | +10.1% | 1138 → 1362 | 167.6 → 169.8 |
| BF16 | 3 | 29.69 → 32.98 | +11.1% | 1177 → 1378 | 206.8 → 212.3 |
| BF16 | 4 | 30.62 → 34.45 | +12.5% | 1213 → 1419 | 221.6 → 228.4 |
| S8_K | 1 | 23.73 → 26.13 | +10.1% | 1304 → 1598 | 126.4 → 130.8 |
| S8_K | 2 | 29.56 → 33.10 | +12.0% | 1251 → 1539 | 180.8 → 188.3 |
| S8_K | 3 | 30.61 → 34.81 | +13.7% | 1266 → 1531 | 228.1 → 237.4 |
| S8_K | 4 | 32.92 → 37.43 | +13.7% | 1273 → 1557 | 248.5 → 258.8 |

### A new prompt during sustained sampling

The sustained suite sent a fresh 4K prompt during one to three answers
of up to 768 tokens each, using default sampling. Each build ran twice
with two arrivals per session count in each run, reversing build order.
The table reports the median of the two run medians. TTFT is the new
request's time to first token. The other columns describe the original
streams. The gap column uses the worst client p95 during prefill.
Full decode measures the entire interval when all original streams
were generating, including time after prefill.

| Target | Active answers | New TTFT, s | During prefill, tok/s | Full decode, tok/s | Worst p95 gap, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1 | 4.90 → 3.94 | 41.4 → 40.4 | 75.8 → 81.5 | 67.7 → 66.1 |
| BF16 | 2 | 5.14 → 4.09 | 69.2 → 67.2 | 116.5 → 125.4 | 71.2 → 70.0 |
| BF16 | 3 | 5.31 → 4.24 | 92.3 → 93.9 | 151.4 → 162.8 | 72.5 → 70.9 |
| S8_K | 1 | 4.59 → 3.68 | 47.2 → 41.9 | 91.0 → 98.9 | 62.2 → 62.0 |
| S8_K | 2 | 4.93 → 3.94 | 77.2 → 78.4 | 131.9 → 143.7 | 66.4 → 66.7 |
| S8_K | 3 | 5.13 → 4.12 | 100.9 → 102.4 | 167.6 → 179.1 | 66.5 → 68.2 |

The new request received its first token about 20% sooner. During
prefill alone, output throughput fell most with one S8_K stream,
from 47.2 to 41.9 tok/s. The two rates cover different portions of
the same generated answer. At the instant the optimized build emitted
the new request's first token, the original stream was level with
v0.3.0 in three trials and four tokens behind in one. By the time
v0.3.0 delivered that first token, the optimized build had produced
83–98 more tokens on the original stream. Across all six configurations,
full decode throughput rose 6.8–8.9%.

### Expert placement and score checks

The CUDA and HIP kernels matched the previous implementation byte for
byte on synthetic groups of every width from one through eight and on
mixed widths. Both the BF16 intermediate activations and FP32 outputs
were compared for prompt and verification arithmetic.

For Preview, each exported row contained all 262,144 FP32 scores. The
baseline and candidate matched byte for byte on 576 BF16 rows and 541
S8_K rows at 96, 2,044 and 4,092 tokens. This passed with placement
comparison enabled and again with normal expert replacement enabled.
A 940 MiB cache budget forced the average expert allocation from nine
slots per layer down to six and back to eight. Repeating the 96-token
inputs after that cycle added 192 matching rows per precision. A separate
test matched 304 rows per precision at DMTP-5 cache boundaries. Together
these checks covered 4,343 exported rows including repeated inputs.
Cancellation, retry, forced host spill and reclamation also passed.

The results cover Preview with DMTP-5. This pass did not test Derisked,
DFlash2 or four simultaneous full context windows.

## Preview prompt and decode measurements

On 21 December 2026 the staged engine `0fe6f6731841` and HIP helper
`17d59888a183` ran on the RTX 3090 at 250 W and Radeon 8060S. The reference
pair was `1d628b286571` and `901f97f26ab1`. Every run used the base Preview
GGUF. The changes preserve BF16 by default and keep S8_K behind
`--quantize`. Derisked and four simultaneous full windows were outside
this run.

### New prompts and cached turns

The DMTP-5 comparison uses the previous build's saved 4K, 16K and 32K
traffic records and one new process per precision. A separate fresh run
of the reference binary checked the 4K S8_K results. Each sweep contains
94 groups including warm-up. Fresh prompts use one output token. Cached
repeats and rendered chat follow-ups use three rounds with up to 96 output
tokens each. The benchmark alternates greedy and seeded top-k 40 requests.
The expert cache stays warm. These prompts repeat source text, so the
coding replay below is useful for estimating gains on more varied inputs.

For each size and session count the comparison takes the median within
a build, then calculates the percentage change. The table shows the median
and range of those changes across 12 combinations for regular turns and
nine for arrivals. The arrival gap is the worst client's p95 token interval
during the overlap. Lower gaps and first-token times are better.

| Measurement | BF16 | S8_K |
| --- | ---: | ---: |
| Fresh prompt tok/s | +24.5% (+5.3% to +31.4%) | +27.0% (+11.4% to +32.4%) |
| Cached decode tok/s | +1.7% (+0.7% to +2.4%) | +1.7% (+1.1% to +2.3%) |
| Rendered follow-up turns/min | +2.6% (+1.2% to +3.2%) | +3.1% (+2.4% to +8.6%) |
| Turns/min including the arriving prompt | +18.9% (+2.4% to +25.1%) | +25.3% (+7.9% to +26.4%) |
| Existing streams during overlap, tok/s | +4.1% (−0.6% to +7.0%) | +7.5% (+0.8% to +11.4%) |
| Worst client p95 gap during overlap | −4.9% (−7.5% to +2.3%) | −6.0% (−9.3% to −2.6%) |
| New prompt time to first token | −16.1% (−20.3% to −2.4%) | −20.4% (−21.0% to −7.6%) |

The benchmark matched the requests, cache reuse, finish reasons and
output tokens across both pairs. Cached decode and rendered turns/min
rose in every size and session combination. The table gives aggregate
rates for the staged build, with the session counts in ascending order.

| Target | Prompt | Prefill tok/s, 1 / 2 / 3 / 4 | Cached decode tok/s, 1 / 2 / 3 / 4 | Follow-up turns/min, 1 / 2 / 3 / 4 |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 4,096 | 1442 / 1477 / 1464 / 1464 | 97.5 / 143.2 / 179.4 / 215.4 | 58.6 / 76.5 / 87.5 / 101.2 |
| BF16 | 16,384 | 1450 / 1438 / 1432 / 1434 | 90.8 / 148.2 / 189.0 / 207.8 | 54.8 / 82.9 / 84.2 / 97.4 |
| BF16 | 32,768 | 1426 / 1417 / 1415 / 1416 | 81.5 / 148.7 / 184.4 / 205.1 | 48.9 / 79.7 / 88.6 / 101.5 |
| S8_K | 4,096 | 1433 / 1416 / 1416 / 1409 | 107.5 / 156.2 / 192.6 / 228.4 | 62.6 / 84.5 / 94.8 / 110.2 |
| S8_K | 16,384 | 1393 / 1383 / 1379 / 1379 | 104.6 / 168.0 / 195.9 / 240.6 | 62.7 / 85.9 / 96.8 / 109.6 |
| S8_K | 32,768 | 1372 / 1362 / 1362 / 1362 | 94.1 / 165.9 / 199.4 / 226.8 | 59.5 / 97.7 / 102.5 / 109.3 |

During the BF16 4K arrival with two active streams, output during overlap
fell 0.6% in the sweep and rose 3.1% in a fresh paired repeat. The worst
client p95 gap rose in both runs, by 1.5 ms and 0.7 ms respectively.
The new request reached its first token sooner in both.

### Greedy and sampled coding workloads

For DMTP-5 with one configured slot and 128K context, greedy decode
across the same eight prompts rose from **108.43 to 110.18 tok/s**
in BF16 and **127.08 to 129.51 tok/s** with S8_K. On the four coding
prompts alone it rose from 120.65 to 122.79 and from 141.57 to 144.77,
respectively. These are medians of three passes. All 48 output hashes
matched the reference for their precision.

The sampled agent test used four configured slots, about 4K initial
tokens per client and ten follow-ups per client including tool results.
It used temperature 1, top-k 64, top-p 0.95 and seed 1017. The table
compares the [previously reported DMTP-5 runs](#sampled-agent-replay)
with the staged build. Decode uses three separate synchronized rounds.
The prompt fixtures, response lengths, cache counts and finish reasons
matched at every level. Both staged runs had zero cache misses.

| Sessions | BF16 turns/min | S8_K turns/min | BF16 decode tok/s | S8_K decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 23.37 → 24.08 | 22.56 → 23.79 | 105.31 → 107.22 | 123.85 → 126.51 |
| 2 | 28.88 → 29.51 | 28.19 → 29.67 | 164.71 → 168.49 | 178.20 → 181.47 |
| 3 | 29.33 → 29.99 | 29.14 → 30.84 | 197.53 → 208.81 | 222.09 → 223.32 |
| 4 | 29.62 → 30.68 | 30.84 → 33.03 | unavailable | 250.63 → 252.64 |

In the second four-client BF16 round a 144-token answer ended about
0.42 seconds before the last stream started. The runner rejected the
aggregate, as it did on the reference build. The two rounds with
four-way overlap reached 211.21 and 234.70 tok/s. All 44 timed turns
completed. Effective initial prefill in the BF16 coding replay fell
from 1,189 to 1,141 tok/s at two sessions and from 1,189 to 1,177 at
three. It improved at one and four sessions. S8_K prefill improved at
all four concurrency levels. See the [coding benchmark commands](#reproduce-the-timing-runs).

### DFlash2 at 4K

The shorter DFlash2 test used the same traffic protocol with fresh pairs
of processes, once in BF16 and twice in opposite run orders for S8_K.
Each pair passed the output, cache and overlap checks. Median changes
across one to four sessions were as follows.

| Target | Fresh prompt tok/s | Cached decode tok/s | Rendered follow-up turns/min |
| --- | ---: | ---: | ---: |
| BF16 | +10.9% | +1.3% | +2.1% |
| S8_K | +15.8% | +1.2% | +2.5% |

With two S8_K decoders, cached throughput changed by −0.1% in the first
run and was up 0.8% across both runs. During a cold arrival at that
concurrency, output during overlap changed by −1.2% and +0.7%.
BF16 arrival first-token times ranged from 3.1% faster to 0.3% slower.
For the DFlash2 test, replace `--dmtp` with `--dflash2` in the throughput command below
and use `--lengths 4096`.

### Score checks

Each precision used its own saved full-vocabulary FP32 rows from the
reference pair. At 96, 2,044 and 4,092 prompt tokens, the staged build
matched all 576 BF16 rows and 541 S8_K rows byte for byte with each
drafter. The S8_K responses included early EOS. The checks compared
plain decoding against joint verification with widths 8, 12 and 16 and
changed expert placement on cold prompts. Each precision also matched
304 DMTP-5 cache-boundary rows. Cancellation, retry and forced host
spill passed. The separate default-sampler parity run used 96 and 4,092
prompt tokens in each precision. The CUDA test verified sparse prompt
selection against a CPU ordering through 262,144 keys.

On 7,396 teacher-forced positions the S8_K target agreed with BF16 on
98.84% of top tokens. Mean KL from BF16 to S8_K was 0.001587 nats and
mean NLL increased by 0.001083 nats. The overall and per-workload values
matched the reference report. This comparison measures the effects of
the optional weight conversion. The byte checks above compare the same
precision and history across builds.

### Sustained arrivals with the default sampler

The S8_K test used DMTP-5, unbounded top-k, min-p 0.005 and two trials
at each concurrency level. After eight tokens per active decoder, a new
4,096-token request arrived. Every original client continued generating
until after the new request had its first token. The table compares the
reference and staged builds during that overlap.

| Active decoders | Incoming first token, s | Existing streams, aggregate tok/s | Worst client p95 gap, ms |
| ---: | ---: | ---: | ---: |
| 1 | 5.25 → 4.58 | 45.32 → 47.38 | 67.5 → 62.4 |
| 2 | 5.69 → 4.92 | 72.64 → 77.29 | 72.0 → 66.9 |
| 3 | 6.15 → 5.12 | 95.75 → 100.96 | 73.4 → 66.6 |

An earlier scheduler let a small cached extension pass a peer of similar
size. In two 32K follow-ups, a 20-token reply finished before the other
stream could start. The final scheduler reserves priority for passing
bulk prompts. Both follow-ups then decoded jointly. On the four coding
prompts, the eight-row verification budget beat both 12 and 16 rows at
two, three and four sessions. The short-context budget stays at eight.

To reproduce the traffic tests, run these commands from the worktree
with matching binary pairs in `artifacts/base` and `artifacts/final`.
Use a fresh output directory for each run. Omit `--quantize` in the
throughput command for BF16.

```bash
bench=(.venv/bin/python -m tools.bench_nemochonk_sessions)
for build in base final; do
    "${bench[@]}" --binary-dir "artifacts/$build" --dmtp --quantize \
        --suite throughput --lengths 4096 16384 32768 --arrivals --tokens 96 \
        --repeats 3 --out "artifacts/traffic-$build"
    "${bench[@]}" --binary-dir "artifacts/$build" --dmtp --quantize \
        --suite sustained --lengths 4096 --sampling default --tokens 768 \
        --repeats 2 --out "artifacts/arrival-$build"
done
for test in traffic arrival; do
    .venv/bin/python -m tools.assess_nemochonk \
        --pair "artifacts/$test-base" "artifacts/$test-final"
done
```

## Preview drafter and expert transfer measurements

The tested engine is `1d628b286571` with Radeon helper `901f97f26ab1`.
The previous pair was `4024d355b9a0` and `073573f43670`. All results
below use the base Preview GGUF on the same RTX 3090 at 250 W and Radeon
8060S host. The external Strata runs use its own Ultra target.

### Fidelity checks

The placement suite exported 576 BF16 and 541 S8_K score vectors.
These and the 304 cache-boundary vectors per precision matched the previous
build byte for byte. Each vector contains all 262,144 FP32 scores.
The placement suite also compared both drafters against their own plain
controls, including greedy and seeded sampling, four concurrent slots
and Radeon-only expert execution versus normal placement. Cancellation
and forced host spill passed with DMTP-5. The CUDA test exhaustively
compared the packed MXFP4 lookup with the scalar unpacker for all
65,536 four-nibble inputs.

On 7,396 teacher-forced positions S8_K matched BF16's highest-scoring
token on 98.84% of rows. Mean KL from BF16 to S8_K was 0.001587 nats
and mean NLL increased by 0.001083 nats. The two captures used the
same tokens and cache histories. These comparisons do not require a
fresh prefill to equal a different cached history.

### Single-session Preview performance

These are greedy decode tokens/s. Each cold result is the median of
three complete passes. The four short prompts are weighted by their
elapsed time, just like the four 4K coding prompts.

| Target and drafter | All eight | Four coding | Four short |
| --- | ---: | ---: | ---: |
| Previous S8_K with DFlash2 | 92.52 | 87.98 | 98.44 |
| BF16 with DFlash2 | 86.19 | 82.00 | 90.84 |
| BF16 with DMTP-5 | 108.43 | 120.65 | 98.46 |
| S8_K with DFlash2 | 99.55 | 94.50 | 105.19 |
| S8_K with DMTP-5 | 127.08 | 141.57 | 115.07 |

The three mixed S8_K passes with DMTP-5 measured 125.59, 127.08 and
127.10 tokens/s. Changing the drafter preserved every generated ID in
24 requests per precision. Comparing S8_K to the previous S8_K build
also gave identical answers. The quantized and original targets can
produce different answers.

A separate test reused each full coding prompt before timing generation.
BF16 rose from 76.46 to 120.75 tokens/s and S8_K rose from 87.90 to
141.51. All 24 timed answers matched the corresponding previous build.
These tests reuse a fixed prefix. The sampled agent workload below
instead appends each response and a tool result.

### Local comparison with Strata

The same host ran Strata ncx v0.2.36.1 with the Ultra pack and Mantic
with the original MXFP4_MOE GGUF. Both used the same 24 prompt ID
sequences and produced 192 tokens in every timed request. The last
column is the total number of input tokens on the twelve 4K requests
divided by the sum of their wall times to first token. It includes
first-token overhead. The other columns are median decode tokens/s.

| Engine and settings | All eight | Four coding | Four short | 4K input tok/s |
| --- | ---: | ---: | ---: | ---: |
| Strata Ultra, speculation off | 48.32 | 49.56 | 47.14 | 945.0 |
| Strata Ultra, automatic | 48.41 | 50.79 | 44.97 | 907.9 |
| Strata Ultra, speculation on | 48.50 | 51.34 | 45.49 | 907.6 |
| Strata Ultra, speculation on with CPU experts | 98.92 | 101.40 | 96.55 | 904.5 |
| Mantic BF16, DMTP-5 | 108.43 | 120.65 | 98.46 | 1,207.6 |
| Mantic S8_K, DMTP-5 | 127.08 | 141.57 | 115.07 | 1,175.8 |

The RTX 3090 negotiated PCIe 4.0 ×4 during the run. Strata's automatic
mode enabled speculation. Its log reported 36% expert residency and the
first 4K prefill with speculation forced on transferred 23.53 GiB of
expert data over PCIe. The [Ampere settings](https://github.com/Niko1221/Strata/blob/5e99cab09deed62e2628d2b5a710dfe99cee9ab8/engine/src/nemochonk/ncx/ncx_arch.hpp#L228)
disable the default CPU expert pool at 35% residency. The extra CPU
run explicitly enables miss computation with 16 workers. Mantic can
compute nonresident experts on the Radeon from shared memory and send
the resulting vectors back to CUDA. These measurements include different
target formats and different answers. They cannot isolate the speedup
from adding the Radeon alone.

### Sampled agent replay

The [agent table](../README.md#earlier-dmtp-5-comparison) uses the frozen
four coding prompts, 11 closed-loop turns per session, temperature 1,
top-k 64, top-p 0.95 and seed 1017. All initial requests forced fresh
prefill. Follow-ups include assistant output and tool results. The decode
column uses three separate synchronized rounds. All runs used the
250 W power limit. We reran the BF16 agent suite after one initial round
lacked four-way overlap. A 144-token answer ended about 0.48 seconds
before the last prompt was ready, so that attempt had no valid four-way
decode rate. The retry also lacked simultaneous decode in the same round.
We report the original completed turns and leave its four-way decode
rate unavailable. The two valid rounds in the first attempt ran at
211.69 and 232.82 tokens/s. The retry reached 30.25 turns/min. Neither
attempt had a cache miss. The separate 4K–32K traffic benchmarks below
passed all overlap and output checks in both precision modes.

### Paired traffic at 4K, 16K and 32K

Each target precision used one process per build with 94 groups, 96
output tokens per measured turn, three repetitions and mixed greedy and
sampled requests. This includes fresh prompts, exact repeats, rendered
follow-ups and a new cold prompt during generation. All paired groups
matched on request and output identity, including cache reuse. The
table gives the median percentage change across 12 size and session
combinations or nine combinations for arrivals. The range runs from
the smallest to the largest change across those combinations.

| Metric | BF16 median (range) | S8_K median (range) |
| --- | ---: | ---: |
| Fresh prefill tok/s | +0.5% (−0.6% to +2.0%) | +0.9% (−0.8% to +1.9%) |
| Cached decode tok/s | +43.0% (+16.6% to +53.9%) | +48.0% (+19.1% to +64.6%) |
| Follow-up turns/min | +31.0% (+24.8% to +42.9%) | +37.9% (+28.6% to +45.9%) |
| Ongoing decode during arrivals, tok/s | +17.5% (+10.5% to +28.3%) | +14.3% (+4.8% to +27.6%) |
| Worst client p95 gap during arrivals | −9.3% (−15.7% to −6.3%) | −13.9% (−16.0% to −6.2%) |
| New first-token latency | −2.8% (−10.9% to −1.6%) | −2.7% (−11.2% to +4.0%) |

The fresh prefill differences are small. The clearest improvements
were in decoding and follow-up turns. With one active S8_K decoder, a
new 16K prompt took 15.87 seconds to its first token, up from 15.26.
All nine BF16 arrival cases had shorter first-token times.

| Prompt | BF16 cached tok/s at 1 / 2 / 3 / 4 sessions | S8_K cached tok/s at 1 / 2 / 3 / 4 sessions |
| --- | ---: | ---: |
| 4,096 | 96.6 / 141.0 / 176.3 / 211.5 | 105.8 / 153.7 / 188.7 / 224.5 |
| 16,384 | 89.2 / 144.8 / 185.6 / 204.9 | 102.6 / 165.1 / 192.7 / 235.2 |
| 32,768 | 80.3 / 146.6 / 180.9 / 203.7 | 92.3 / 164.1 / 196.2 / 223.7 |

These cases use the repeated-body benchmark. The chat benchmark uses
a different token distribution. Longer contexts on this revision and
Derisked GPU runs remain untested.

### Reproduce the timing runs

Use the frozen coding fixture from the [session benchmark](#reproduce-the-preview-session-benchmarks).
The solo comparison uses the four agent prompts in that fixture plus
four short prompts covering logic, math, prose and structured output.
Both engines receive identical Tekken IDs. Each process runs one
untimed warm-up, then three passes with greedy sampling, one configured
session, a 131,072-token context and up to 192 generated tokens per
request. The rate for a pass divides the total number of intervals
between emitted tokens by the sum of first-to-last wall times. The
reported value is the median pass. Cold requests have zero reused
tokens. A warm test first sends the entire prompt with a one-token limit
and checks reuse on the timed request. These are native engine timings.

```bash
py=.venv/bin/python
"$py" -m tools.bench_nemochonk_agent --prepare-only --length 4096 \
  --source "$source_dir" --out artifacts/preview-fixture
solo=("$py" -m tools.bench_nemo_solo --cases artifacts/preview-fixture/cases.json)
"${solo[@]}" --extra --quantize --dmtp --out artifacts/preview-s8-mtp
"${solo[@]}" --extra --quantize --dflash2 --out artifacts/preview-s8-dflash
"${solo[@]}" --extra --dmtp --out artifacts/preview-bf16-mtp
"${solo[@]}" --extra --dflash2 --out artifacts/preview-bf16-dflash
"${solo[@]}" --cached --quantize --dmtp --out artifacts/preview-s8-cached
```

For the independent engine, set `ncx` to the compiled
[Strata v0.2.36.1](https://github.com/Niko1221/Strata/tree/5e99cab09deed62e2628d2b5a710dfe99cee9ab8/engine/src/nemochonk/ncx)
executable inside this checkout's artifacts directory. Set `pack` to
the directory containing the matching Ultra and DMTP-5 packs.
Strata [reported 119.7 tok/s](https://github.com/Niko1221/Strata/releases/tag/v0.2.36)
on an RTX 3090. Its published prompts and environment differ from this
local comparison. Different target weights can also yield different
answers to the same input IDs.

```bash
for spec in on auto off; do
    "${solo[@]}" --extra --ncx "$ncx" --pack-dir "$pack" \
      --spec "$spec" --out "artifacts/strata-$spec"
done
"${solo[@]}" --extra --ncx "$ncx" --pack-dir "$pack" --spec on \
  --ncx-cpu-experts 16 --out artifacts/strata-cpu
```

Use `tools.assess_nemochonk --compare-drafters --pair BASE CANDIDATE`
to compare complete throughput suites across the two pinned Preview
companions. This still checks the target assets, precision, prompts,
sampling, cache hits, finish reasons and output tokens. By default
the assessor requires identical drafter settings too.

## Optimized Preview build

Engine `4024d355b9a0` and HIP helper `073573f43670` passed the host
and device checks. On Preview, the default reproduced the earlier
`116db8608d60` engine's 576 parity and 304 anchor rows byte for byte
over the full vocabulary. Both modes passed their own speculative row
checks, including concurrent sessions, cancellation, spill and recovery.
The tests also compared the GPU shortlist sampler with the original CPU
sampler and checked that the random streams stayed synchronized.

The teacher-forced run measured 98.84% top-1 agreement, mean KL
0.001587 nats and mean NLL change +0.001083 nats for S8_K relative to
the default. Agreement was 98.85% across 3,735 fresh positions and
98.83% across 3,661 cached positions. The four-session worker initially
held 116 experts per routed layer in default mode and 151 in S8_K mode.
The conversion covers the fused attention and GDP input matrices,
their output projections, the dense and shared FFN matrices and the
target vocabulary head. The Derisked loader supports the same flag.
Its new GPU path has not been qualified.

For the [4K agent comparison](../README.md#earlier-dflash2-build-and-opt-in-s8_k),
use the benchmark recipe below with `--length 4096` once per mode,
adding `--quantize` for the S8_K run. Use `--staged` to test before
installation. Keep each mode's outputs in a separate directory.

### Mixed and long-context tests

The solo test used a 131,072-token context and one session. It prefills
each of the four 4K agent prompts once, then alternates target-only and
automatic decoding for three passes at temperature zero with a 192-token
limit. Rates count tokens after the first token, weighted by duration
across the four prompts and then summarized by the median pass.

| Build | Target-only tok/s | Automatic tok/s |
| --- | ---: | ---: |
| Previous | 64.65 | 70.53 |
| Default | 64.73 | 76.46 |
| S8_K | 84.89 | 87.90 |

The `throughput` suite used periodic text, cold prompts, exact repeats,
rendered follow-ups and a fresh prompt arriving after eight tokens from
each of one to three decoders. It used 96-token limits, three repeats
and mixed greedy and sampled sessions. The default matched the previous
build on request identity, reuse, finish reasons and output tokens across
all 93 groups. Each table entry below is the change in median follow-up
turns/min compared with the previous build, in a single process per mode.
S8_K can generate different answers and subsequent inputs.

| Length | Mode | 1 session | 2 sessions | 3 sessions | 4 sessions |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K | Default | +2.2% | +0.6% | +1.5% | +2.4% |
| 4K | S8_K | +14.0% | +10.9% | +8.7% | +2.6% |
| 16K | Default | +0.9% | +12.4% | +9.8% | +0.3% |
| 16K | S8_K | +13.9% | −0.2% | +7.8% | +14.2% |
| 32K | Default | −1.5% | +13.0% | +6.5% | +12.0% |
| 32K | S8_K | +8.8% | +38.1% | +22.0% | +7.3% |

Default cached decode changed by −0.9% to +8.1% across the 12 cases.
When a new prompt arrived, default turns/min changed by −0.7% to +2.9%.
The largest gap observed on the existing streams rose from 98.5 to
102.3 ms. For 16K–32K arrivals S8_K turns/min fell by 4.9–6.4%.
The default and S8_K workers handled 84.2% and 88.7% of bulk routes on
the RTX, respectively. More resident experts did not guarantee faster
prompt processing. These single runs cannot resolve small differences
from benchmark noise.

The `capacity` suite grows four independent histories in a single pass,
then reuses the full prompt for each measured generation. Each length
gets one 64-token round with 1–4 simultaneous decoders. The following
rates are aggregate tok/s while every active stream is generating.
These runs measure cached decode under four-history memory pressure.
The earlier fresh-prompt agent benchmark used different histories and
a different sampling protocol.

| Context per history | Mode | 1 session | 2 sessions | 3 sessions | 4 sessions |
| --- | --- | ---: | ---: | ---: | ---: |
| 60K | Default | 63.11 | 88.61 | 110.37 | 127.59 |
| 128K | Default | 61.84 | 88.84 | 95.39 | 109.90 |
| 240K | Default | 55.59 | 67.49 | 79.09 | 92.24 |
| 60K | S8_K | 67.83 | 91.01 | 120.28 | 128.64 |
| 128K | S8_K | 74.43 | 92.02 | 103.38 | 108.23 |
| 240K | S8_K | 64.52 | 78.74 | 92.45 | 106.74 |

To repeat either suite, append `--quantize` for S8_K. Use distinct output
directories for each invocation.

```bash
.venv/bin/python -m tools.bench_nemochonk_sessions --suite throughput --lengths 4096 16384 32768 --arrivals --tokens 96 --repeats 3
.venv/bin/python -m tools.bench_nemochonk_sessions --suite capacity --lengths 60000 131072 245760 --tokens 64 --repeats 1
```

## Installed build checks on 21 December 2026

The Release build from `6d8fcc7` produced executable `116db8608d60`
and HIP library `e98b95e5b718` (SHA-256 prefixes). The Preview GGUF
ran with ordered experts on the RTX 3090 and Radeon 8060S. The native
host and device tests passed, including greedy reductions and a bad
draft row in one of four sessions. A live API check reported
`nemochonk` with 262,144 tokens per session. A solo request and four
simultaneous chat completion requests returned the expected answers.

The `parity` and `anchor` suites exported 576 and 304 plain target rows.
All 880 rows, each with 262,144 FP32 scores, matched the previous
`56d96ba1345c` build byte for byte with the same inputs and cache states.
The speculative checks also passed. The cancellation test retried a
cancelled prompt while preserving the other three streams. In the 64 MiB
cache test the engine replayed a 4,140-token prompt from cache with 16 MiB
on the host, then reclaimed that memory when the history was replaced.
These cases do not establish numerical equivalence for arbitrary prompts,
cache histories or session lengths.

### Reproduce the Preview session benchmarks

The [README tables](../README.md#nemochonk-nano-preview-session-throughput)
use the Flash 1214 benchmark's frozen v0.1.0 source tree. Set `source_dir`
to the extracted tree or use this checkout for a new workload. The
file order and excerpts depend on the exact contents of the source tree.
Leave the service stopped and configure four sessions with a 262,144-token
window. Each command launches an independent engine and takes the GPU lock.

```bash
set -e
source_dir=/path/to/mantic-0.1.0
for length in 4096 60000 131072 245760; do
  for run in 1 2 3; do
    .venv/bin/python -u -m tools.bench_nemochonk_agent --source "$source_dir" --dflash2 \
      --length "$length" --out "artifacts/preview-$length-$run"
  done
  .venv/bin/python -m tools.assess_ds41_sessions --table \
    "artifacts/preview-$length-"{1,2,3}/sessions.json
done
```

The runner renders the write, edit, heredoc and recall tasks with the
Preview chat template and Tekken tokenizer. Before each session count it
overwrites all four histories with distinct short prompts and verifies
that each is resident. It bypasses cache lookup for every initial prompt
and checks that no continuation reuses more than its own previous prompt.
Each worker submits its next request as soon as its answer finishes.
It appends that answer, the end token and the next of ten fixed tool
results. The three extra synchronized rounds append 48-token excerpts
from each original prompt, as in the Flash 1214 test. Tool outputs are
replayed, and generated commands are never executed. `cases.json` holds
the input token IDs. `sessions.json` records per-request measurements,
including `summary.turns_per_min` for each session count. Take the median
of those rates over the three runs.

An earlier pass bypassed initial lookups but left idle histories intact.
Some final synchronized requests matched a previous group's prompt in
full. The tables exclude that pass. A 250,000-token trial also had a
34-token answer finish before the other session began decoding, leaving
no common interval for that round. The longest reported workload targets
245,760 tokens and keeps the same requirement for three common intervals.

## Staged host checks on 21 December 2026

These CPU timings compare the new code with `1d36faf`. The installed
build checks above cover the subsequent GPU runs.

The default CPU sampler took 0.037 ms per row versus 0.626 ms previously
on 576 saved 262,144-entry rows, using the median of three alternating
runs. A separate replay linked the staged sampler object. Candidate IDs,
probability and total bytes, and three seeded draws per row matched on
1,072 saved target rows for both default and top-k 40 sampling. Another
108 rows drawn from those sets matched with min-p zero, with and without
top-k 40.

The table gives median wall time in milliseconds to prepare all requests
in a group using the real Tekken vocabulary, template and a mock engine.
Each document contained about 32K tokens followed by a short assistant
answer and user follow-up. Six alternating trials followed one warmup.
Changing the document suffix forced a segment miss. All IDs matched for
these 128-token output limits.

| Concurrent requests | Repeated document, before → after | Changed document, before → after |
| ---: | ---: | ---: |
| 1 | 20.31 → 4.64 | 20.71 → 13.67 |
| 2 | 60.22 → 9.27 | 60.57 → 27.60 |
| 3 | 157.47 → 14.10 | 155.53 → 44.76 |
| 4 | 266.45 → 20.36 | 265.03 → 59.51 |

For the explicit GPU regression test, build `nemochonk_device_test` in
the same pinned CMake environment as `mantic-nemochonk`. It checks greedy
reductions, draft selection, invalid DMTP scores, S8_K projections and
grouped MXFP4 operations. Add `--compare-hip` to compare CUDA and Radeon
expert results byte for byte for all eight group widths, shuffled routes,
prompt and verification kernels, and both staged and shared result buffers.
With serving stopped, use the normal GPU lock and container.

```bash
.venv/bin/python - <<'PYTHON'
import subprocess
from mantic_config import ROOT, load
from tools import launch
from tools.setup_model import gpu
with gpu():
    test = ROOT / "build-dev/src/nemochonk/nemochonk_device_test"
    subprocess.run(launch.tool_command(load(model="nemochonk"), "mantic-nemo-test", [test, "--compare-hip"]), check=True)
PYTHON
```

## Second throughput pass on 20 December 2026

This compares the [first optimized build](#staged-throughput-measurements-on-20-december-2026)
with the second pass on NemoChonk Nano MXFP4 and DFlash2 in automatic
mode. Both ran natively on the RTX 3090 and Radeon 8060S with ordered
experts. The executable and helper SHA-256 prefixes were
`07efd7e8e83e` and `5bcb505b60fc` before, `56d96ba1345c` and `e98b95e5b718`
after. The second pass uses another 35.1 MiB of pinned host staging
for expert uploads. The RTX memory budget is unchanged.

### Fresh and cached requests

Each cell gives the median before → after. Three pairs of processes
ran in baseline-first, candidate-first, baseline-first order. The
four-slot runs used the repeated Python prompt at 4K and the frozen
Python source above at 16K then 32K. Within each process, each session
count had one fresh group, three exact repeats, one arrival where a
slot was free and three consecutive rendered follow-ups. Greedy and
seeded clients alternated. The expert cache remained live throughout
each process. The assessor takes the median of repeats within each
process, then the median percentage change across matched pairs.

Fresh rate counts prompt tokens through the last first token.
Follow-ups include the previous answer and next user message, prompt
processing and up to 96 new tokens. Steady decode measures aggregate
output during the common generating interval of the exact repeats.
TTFT is time to first token. Across these 12 cases, paired gains were
2.7–19.8% in fresh rate, 7.4–18.6% in follow-up turns/min and
8.4–17.2% in steady decode. All three rates improved in every pair.

| Input per session | Active | Fresh tok/s | Follow-up turns/min | Steady decode tok/s | Slowest follow-up TTFT, ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 1025 → 1236 | 37.1 → 41.7 | 63.0 → 70.6 | 206 → 153 |
| 4,096 | 2 | 1237 → 1291 | 44.9 → 51.7 | 90.2 → 102.5 | 415 → 335 |
| 4,096 | 3 | 1138 → 1267 | 55.2 → 62.2 | 118.4 → 130.8 | 614 → 521 |
| 4,096 | 4 | 1071 → 1235 | 63.4 → 71.0 | 128.7 → 139.5 | 824 → 717 |
| 16,384 | 1 | 997 → 1169 | 32.6 → 38.3 | 59.1 → 67.3 | 219 → 168 |
| 16,384 | 2 | 1135 → 1188 | 43.0 → 51.1 | 80.4 → 94.0 | 445 → 356 |
| 16,384 | 3 | 1128 → 1177 | 49.8 → 57.5 | 102.1 → 119.5 | 698 → 562 |
| 16,384 | 4 | 1126 → 1168 | 52.9 → 61.8 | 106.0 → 121.8 | 931 → 738 |
| 32,768 | 1 | 1124 → 1175 | 32.8 → 37.9 | 65.3 → 76.6 | 221 → 180 |
| 32,768 | 2 | 1121 → 1157 | 41.7 → 44.8 | 75.4 → 86.7 | 460 → 399 |
| 32,768 | 3 | 1117 → 1150 | 46.5 → 53.8 | 98.8 → 113.6 | 726 → 585 |
| 32,768 | 4 | 1113 → 1143 | 52.8 → 61.9 | 102.8 → 117.7 | 967 → 758 |

The single-slot control used the source document at both lengths.
Follow-up turns/min rose by 18.5% at 4K and 19.6% at 32K.

| Input | Active | Fresh tok/s | Follow-up turns/min | Steady decode tok/s | Follow-up TTFT, ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 867 → 1040 | 33.5 → 39.7 | 56.9 → 67.7 | 221 → 154 |
| 32,768 | 1 | 1094 → 1177 | 33.0 → 39.2 | 65.3 → 76.7 | 220 → 162 |

### Arrivals during generation

After all existing clients emit at least eight tokens, a fresh request
asks for eight output tokens. Existing clients have a 96-token limit.
Decode covers their common generation interval. For each group we took
the largest client p95 and the maximum inter-token delay, then the median
across processes. Turns/min includes all clients. With two existing 4K
clients, the worst gap rose from 93 to 96 ms even as p95 fell from 88
to 81 ms.

| Input | Existing | New TTFT, s | Existing decode tok/s | p95 gap, ms | Max gap, ms | All turns/min |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 4.76 → 4.29 | 45.3 → 50.8 | 56 → 44 | 65 → 64 | 24.18 → 26.83 |
| 4,096 | 2 | 5.32 → 4.79 | 53.6 → 55.3 | 88 → 81 | 93 → 96 | 32.21 → 35.76 |
| 4,096 | 3 | 5.99 → 5.18 | 68.9 → 73.5 | 93 → 85 | 97 → 96 | 38.29 → 44.12 |
| 16,384 | 1 | 15.82 → 14.77 | 41.9 → 52.8 | 61 → 49 | 71 → 54 | 7.48 → 8.03 |
| 16,384 | 2 | 16.64 → 15.54 | 49.6 → 54.7 | 92 → 86 | 93 → 91 | 10.61 → 11.37 |
| 16,384 | 3 | 17.22 → 16.12 | 64.9 → 75.4 | 97 → 86 | 100 → 92 | 13.63 → 14.58 |
| 32,768 | 1 | 30.53 → 29.18 | 32.4 → 40.6 | 83 → 73 | 96 → 92 | 3.90 → 4.08 |
| 32,768 | 2 | 31.24 → 29.79 | 44.0 → 51.7 | 94 → 84 | 103 → 95 | 5.70 → 5.98 |
| 32,768 | 3 | 31.91 → 30.44 | 61.1 → 71.6 | 99 → 88 | 112 → 100 | 7.42 → 7.78 |

The incoming prompt often outlasted the other answers. With three
existing 32K histories the new prompt completed 1,536 → 1,024 tokens
before the first existing answer ended. That window shortened as
generation sped up. The time to the incoming first token includes the
remainder of prompt processing.

The separate `sustained` test used the 4K source document, a 640-token
limit and one arrival per concurrency level in each of three process
pairs. All original clients kept generating through the incoming first
token. The output column counts only original clients between submission
and that token. Gap statistics cover their full answers.

| Input | Existing | New TTFT, s | Output during arrival, tok/s | p95 gap, ms | Max gap, ms | All turns/min |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 8.97 → 7.37 | 34.5 → 38.0 | 67 → 66 | 79 → 79 | 8.36 → 9.70 |
| 4,096 | 2 | 9.25 → 7.04 | 51.2 → 55.8 | 84 → 79 | 95 → 87 | 9.20 → 10.84 |
| 4,096 | 3 | 8.39 → 7.09 | 66.2 → 70.9 | 90 → 83 | 96 → 102 | 10.68 → 12.29 |

All 4,096 incoming tokens completed in the overlap window. Paired
throughput gains during that window ranged from 7.2% to 10.0% per
existing client. With three clients, the median worst gap rose by 6 ms
while the median p95 fell by 7 ms.

### Four histories near capacity

Four conversations grew together. The first pair ran the optimized
build first with three 96-token repeats per level. The second pair
reversed the order and used nine repeats. Each cell gives median
aggregate decode in tokens/s, baseline → optimized. All four processes
held the histories without host KV spill.

| Pair | Tokens per history | One active | Two active | Three active | Four active |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 65,536 | 63.0 → 65.9 | 78.5 → 87.0 | 102.3 → 112.6 | 106.0 → 116.9 |
| 1 | 131,072 | 57.8 → 61.2 | 73.4 → 81.5 | 85.1 → 92.1 | 93.6 → 100.8 |
| 1 | 261,120 | 51.6 → 50.7 | 58.9 → 58.8 | 71.7 → 73.0 | 81.1 → 82.5 |
| 2 | 65,536 | 63.3 → 66.0 | 78.5 → 87.0 | 102.3 → 112.7 | 105.9 → 117.0 |
| 2 | 131,072 | 57.9 → 61.3 | 73.4 → 82.6 | 85.6 → 91.6 | 94.5 → 99.7 |
| 2 | 261,120 | 50.1 → 51.7 | 58.6 → 59.1 | 71.9 → 73.0 | 81.4 → 82.5 |

The 261,120-token groups left two RTX expert slots per layer, below
the threshold for decode swaps. The first pair's small aggregate losses
at one and two active sessions reversed in the second pair. With four
active, client one lost 0.27% in both common intervals. Its median count
during the overlap was 72 → 71 tokens in both pairs. Its own first-to-last
rate was 20.41 → 20.24 and 20.40 → 20.62 tokens/s respectively.

In the last test each client reused 262,112 tokens and generated 32,
filling four 262,144-token windows. The first pair measured one group
at 91.9 → 90.8 tokens/s, counting 86 → 84 tokens during the common
interval. The reverse pair measured nine groups at 88.6 → 92.8 tokens/s.
Through the last completion, the corresponding rates were 153.2 → 154.6
and 153.2 → 154.4 turns/min. The short common interval makes the decode
rate sensitive to a few tokens crossing its endpoints.

### Score and cache checks

The builds matched byte for byte on all 262,144 FP32 scores per plain
draw for 576 draws in `parity`, 304 in `anchor` and 192 on the 32K Python
source. All 1,488 visited speculative draws on the short prompts matched
the plain engine. The three original-shard controls agreed on the top
token with maximum KL 0.00055 nats and maximum absolute NLL difference
0.00551 nats. These comparisons hold inputs and cache states fixed.

Placement, 96 MiB pressure, 64 MiB spill and reclamation, cancellation
and retry, and the 2,048 and 4,096 attention boundaries passed. Separate
device checks matched the signed MXFP4 unpack and BF16 transpose bit for
bit. A draft comparison across 32 groups of one to four sessions matched
the updated KV rows, hidden outputs, proposal IDs, parents and paths,
including ring wraparound.

The paired timing runs checked input hashes, reuse, sampling mode, output
IDs and finish reasons. Full score comparisons extend through 32K.
HTTP overhead, long-document recall and general agreement with the
original shards remain unqualified.

## Staged throughput measurements on 20 December 2026

These native measurements compare the ordered NemoChonk engine after
the cache and API fixes with the optimized build. Both ran with DFlash2,
the same MXFP4 target and four available slots on the same RTX 3090 and
Radeon 8060S. Each cell gives baseline → optimized. The runs used three
separate pairs of processes in baseline-first, optimized-first and
baseline-first order. Each process measured one fresh group, three
cached repeats, one arrival where a slot was free and three consecutive
rendered follow-ups per session count. All paired input IDs, reused
lengths, output IDs and finish reasons matched.

The 4K run used the repeated Python prompt. The 16K and 32K runs used
the Python source document above in one process per build and pair.
Fresh means no prompt state was reused. The expert cache stays live
across requests. Each decode or follow-up allowed 96 output tokens,
with greedy and seeded sampling on alternating streams. Prompt rate
counts input tokens through the last first token. Follow-up turns/min
includes processing the preceding answer, scheduling and generation.
Steady decode measures the common generation interval on exact repeats.

| Input per session | Active | Fresh tok/s | Follow-up turns/min | Steady decode tok/s | Slowest follow-up TTFT, ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 371 → 1018 | 31.4 → 37.2 | 57.8 → 62.9 | 367 → 206 |
| 4,096 | 2 | 366 → 1235 | 36.2 → 44.8 | 78.6 → 90.4 | 795 → 416 |
| 4,096 | 3 | 365 → 1137 | 41.9 → 55.2 | 100.1 → 117.8 | 1216 → 614 |
| 4,096 | 4 | 366 → 1071 | 47.2 → 63.5 | 109.6 → 128.3 | 1656 → 822 |
| 16,384 | 1 | 358 → 997 | 29.0 → 33.3 | 55.6 → 59.0 | 370 → 218 |
| 16,384 | 2 | 351 → 1136 | 36.1 → 43.2 | 76.0 → 80.5 | 801 → 444 |
| 16,384 | 3 | 351 → 1127 | 41.4 → 49.9 | 96.6 → 102.1 | 1231 → 696 |
| 16,384 | 4 | 352 → 1126 | 42.4 → 52.9 | 98.3 → 106.1 | 1666 → 932 |
| 32,768 | 1 | 350 → 1124 | 28.8 → 32.9 | 62.4 → 65.3 | 381 → 220 |
| 32,768 | 2 | 347 → 1121 | 34.7 → 41.8 | 71.9 → 76.8 | 821 → 458 |
| 32,768 | 3 | 349 → 1118 | 38.3 → 46.6 | 92.6 → 98.9 | 1250 → 725 |
| 32,768 | 4 | 350 → 1114 | 42.6 → 52.9 | 95.3 → 103.5 | 1712 → 966 |

In three additional pairs with `--sessions 1 --lengths 4096 32768` and
the Python source, 4K prefill went from 357 to 864 tokens/s, follow-ups
from 29.0 to 33.5 turns/min and decode from 53.7 to 56.9 tokens/s.
At 32K the corresponding rates were 351 → 1,094, 29.3 → 32.6 and
62.6 → 65.5. Every pair improved all three rates at each session count.

### A new prompt while clients stream

The incoming prompt uses the same length as the existing histories
and requests eight tokens. First token is measured from its own submission.
The p95 gap is the largest client p95 in a run. The table gives medians
across process runs. Generation can finish before the arriving prompt
does, so these rows describe a finite burst of requests.

| Input | Existing streams | New first token, s | Existing decode tok/s | p95 gap, ms | All turns/min |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1 | 12.59 → 4.78 | 25.8 → 45.3 | 92 → 56 | 9.37 → 24.08 |
| 4,096 | 2 | 13.53 → 5.32 | 41.3 → 54.1 | 110 → 88 | 13.02 → 32.18 |
| 4,096 | 3 | 13.99 → 6.00 | 55.4 → 69.5 | 113 → 93 | 16.79 → 38.26 |
| 16,384 | 1 | 47.87 → 15.85 | 24.2 → 41.9 | 93 → 61 | 2.49 → 7.47 |
| 16,384 | 2 | 49.28 → 16.64 | 40.0 → 50.2 | 116 → 92 | 3.63 → 10.61 |
| 16,384 | 3 | 49.81 → 17.21 | 54.0 → 65.0 | 116 → 97 | 4.78 → 13.64 |
| 32,768 | 1 | 95.41 → 30.52 | 27.7 → 32.3 | 103 → 82 | 1.25 → 3.90 |
| 32,768 | 2 | 96.97 → 31.23 | 36.9 → 44.8 | 116 → 94 | 1.85 → 5.70 |
| 32,768 | 3 | 97.61 → 31.89 | 53.1 → 61.2 | 119 → 99 | 2.45 → 7.42 |

The largest measured step came from specializing the Radeon prefill kernels.
A separate component check with one process per build grew from short prompts to
three fresh 4K requests on the same repeated body. Their median rates
were 368 tokens/s on the baseline, 846 with the Radeon prefill kernels,
893 with expert promotion and intermediate head skipping, 946 with
packed transfers and 1,244 with the complete build. All 15 prompt
score vectors in each build matched. These are diagnostic measurements
with a different cache history from the table above.

### Numerical checks

The baseline with export instrumentation and the staged engine produced
byte-identical FP32 rows for 576 plain draws in `parity`, 304 in `anchor`
and 192 in a second `parity` run with `--lengths 32768 --document
artifacts/agent-source.txt`. Each of the 1,072 rows has 262,144 entries.
All checks used matching inputs and cache states across builds. The
staged engine also passed the
four-stream placement and 96 MiB spill comparisons, 64 MiB one-slot
reclamation, cancellation and retry, and the 2,048 and 4,096 boundary
checks. All 1,488 speculative draws in the short original-shard suite
matched the plain Mantic control. Against the three external shard
prompts, all top tokens agreed, with maximum KL 0.00055 nats and
maximum absolute NLL change 0.00551 nats.

### Four long histories

The capacity run used one process per build, with three cached repeats
at each stage. All four histories grew together. The prompt sizes
include the question and chat markers. Each next stage incorporates the
preceding answers. These are aggregate overlapping decode rates in
tokens/s. Each cell gives the median of three requests or groups.

| Tokens per history | One active | Two active | Three active | Four active |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 54.8 → 61.9 | 69.6 → 78.3 | 89.8 → 100.7 | 93.8 → 106.6 |
| 131,072 | 50.2 → 58.2 | 63.7 → 72.6 | 73.4 → 85.6 | 79.7 → 94.5 |
| 261,120 | 46.9 → 51.6 | 54.2 → 58.3 | 63.4 → 71.9 | 71.6 → 81.5 |

In the final single capacity check, four clients each reused 262,112
tokens and produced 32 more. Aggregate throughput rose from 79.1 to
88.5 tokens/s. The largest client p95 gap fell from 101 to 90 ms.
Both runs retained two RTX expert slots per layer and used no additional
host KV spill. Input IDs, reuse and output tokens matched throughout
this run. Full score vectors were checked separately through 32K.
These tests measure throughput and capacity on the stated prompts.
They do not measure long-document recall or HTTP overhead.

## Checks after the cache and API fixes

On the RTX 3090 and Radeon 8060S, all 48 speculative runs matched six
plain controls on 1,488 target draws, including their full score vectors.
The three original-shard controls agreed on the top token. The largest
KL was 0.00055 nats and the largest absolute change in NLL was 0.00551
nats, within the thresholds above.

The four one-slot turn-boundary cases reused 94, 511, 512 and 1,958
tokens. All four 32-token continuations matched cold prefill exactly,
including every target score. Four raw extensions also passed after
replaying the unfinished block.

The 12 short conversations from the review and 12 longer versions matched
fresh decoding on every checked score and token. The short versions
replayed their entire unfinished block. The longer versions actually
restored 52–59 tokens each.

With the dynamic GPU cache limited to 96 MiB, four sessions starting at
4,092 tokens used at most 224 MiB of extra host storage. All 768
speculative draws matched the solo controls, including every target score.
This tests mapped KV. The artificial cap excludes any extra space that
moving prompt snapshots would release, so those stay on the GPU.
In the separate 64 MiB one-slot test, the 4,140-token prompt used 16 MiB
of spill. Its repeat reused all 4,140 tokens. Replacing it with a short
prompt returned the additional pinned allocation to zero.

In a live API run, a forced weather tool followed by the result at
default reasoning reused 979 of 1,000 tokens. The 21 new tokens took
0.10 seconds to prefill. Truncating the tool input at 1, 2 or 4 output
tokens returned HTTP 200 without a partial tool object.

Four independent 2,174-token prompts each generated 96 tokens, two
greedy and two sampled. Each follow-up reused 2,172 of 2,291 prompt
tokens and processed 119. First-token times ranged from 1.47 to 1.69 s.
All four exact repeats matched. With three cached streams and a new
2,271-token prompt, the existing streams had p95 gaps of 108–110 ms
between nonempty text chunks. The arriving prompt made progress and
its first token took 10.37 s. A fifth request queued and completed.
These are short-context checks on one machine.

With `--suite agents --lengths 1024 --tokens 64 --repeats 1`, four
follow-ups read 88 or 89 new tokens each. Aggregate decode reached
119.7 tokens/s. The slowest first token took 1.33 s, and the largest
per-stream p95 token gap was 54 ms. The synthetic document is much
shorter than the long-window measurements below.

## Earlier concurrent measurements on 20 December 2026

The following measurements predate the cache and API fixes. In particular,
the native follow-up test used to append generated IDs directly, retaining
empty thinking markers that the API removes. Its reuse and timing figures
do not describe current API follow-ups.

These are synthetic capacity and timing tests on the RTX 3090 and Radeon
8060S. Each agent has its own rotated, repeated Python prompt body. This
doesn't establish the quality of long-document recall. Unless specified,
rates are medians across three runs. Gaps are measured between individual
token events at the native process boundary. The p95 column takes the
largest per-stream p95 across those runs.

### Choosing the verification budget

In the initial four-stream sweep, all four prompts were already cached.
Each cell gives aggregate overlapping tokens/s and p95 gap in ms. The sweep
predates the parallel sparse cutoff search and the shared activation
rounding thresholds. These measurements informed the scheduler defaults.

| Approximate history per agent | 8 rows | 12 rows | 16 rows |
| ---: | ---: | ---: | ---: |
| 65,536 | 89.8 / 74 | 86.4 / 91 | 88.4 / 104 |
| 131,072 | 73.2 / 91 | 84.5 / 111 | 85.8 / 125 |
| 261,120 | 57.5 / 120 | 62.1 / 142 | 67.3 / 159 |

Eight rows gave the best short-context result. At the longest context,
sixteen rows raised throughput but exceeded the 150 ms p95 target.

### Earlier four-slot build

The `agents` run used automatic DFlash2, four slots and 261,330 or
261,331 cached tokens per agent. Each steady request generated 128
greedy tokens. First token is the median of the slowest client in each
group, measured from sending its input IDs. Rates for individual
sessions are medians, so their sum can differ from the aggregate.

| Streams | Aggregate tok/s | Individual tok/s | First token | p95 / max gap | Turns/min |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 57.1 | 57.1 | 51 ms | 48 / 51 ms | 26.4 |
| 2 | 69.0 | 34.5, 34.5 | 104 ms | 78 / 82 ms | 32.4 |
| 3 | 77.4 | 20.1, 26.8, 30.4 | 144 ms | 88 / 89 ms | 35.2 |
| 4 | 84.2 | 18.5, 21.4, 23.0, 21.4 | 149 ms | 98 / 100 ms | 39.0 |
| 4 follow-ups | 99.2 | 23.4, 30.7, 19.3, 25.4 | 775 ms | 99 / 120 ms | 40.1 |

Each four-stream repeat shared 59–64 verification rounds per client.
The three follow-up turns included each agent's own generated answer.
Only 25 or 26 tokens needed fresh processing on each turn. The generated
content and draft acceptance can change between turns.

In a separate capacity check, four simultaneous requests each reused
262,112 tokens and generated 32 more. Two used greedy decoding and two
sampled. Together they reached 94.4 tokens/s with a worst p95 gap of
99 ms and a maximum gap of 101 ms. The mapped BF16 caches occupied 10 GiB
on the RTX, leaving three resident expert ranks per routed block. No
additional spill was necessary. The host embedding table and recurrent
checkpoints remain in use. This check uses the native interface, which
can fill the eight positions reserved by the API.

The live API check combined two OpenAI and two Anthropic streaming
requests. A fifth client queued and completed when a slot opened.
Disconnecting one stream cancelled that request after eight tokens.
The three remaining clients matched their uninterrupted replies.
The check also covered reasoning, seeded sampling, forced tool calls
and a tool result. The tool follow-up reused 1,237 of 1,260 input tokens.

### A new prompt during decoding

The benchmark submitted a cold prompt once every existing stream had
emitted at least eight tokens. There were three 4,096-token runs and
one 32,768-token run per group size. Rate and gaps cover the existing
streams. The last column gives the minimum number of progress reports
from the new prompt before any original request finished. Reports mark
an interrupted chunk or a completed chunk.

| Streams | New tokens in prompt | Aggregate tok/s | p95 / max gap | New first token | Progress reports |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 25.7 | 100 / 107 ms | 13.7 s | 54 |
| 1 | 32,768 | 25.6 | 101 / 106 ms | 96.1 s | 54 |
| 2 | 4,096 | 40.6 | 116 / 118 ms | 15.6 s | 52 |
| 2 | 32,768 | 39.9 | 116 / 118 ms | 103.3 s | 52 |
| 3 | 4,096 | 48.1 | 125 / 133 ms | 17.2 s | 56 |
| 3 | 32,768 | 48.0 | 125 / 132 ms | 110.6 s | 59 |

In the preceding run, two and three streams saw p95 gaps of 177 and
187 ms respectively. Profiling found intermittent high costs on the
Radeon input path starting at six latent rows. In one process the median
time to verify eight rows dropped from 115 to 45 ms when the Radeon
read mapped inputs directly. Bulk prefill was slower with direct reads.
The installed helper limits each input upload to 15 KiB for batches of
up to 128 rows and retains large transfers for longer chunks. Across
the two complete runs all 9,891 emitted token IDs matched. Timing varies
by process and workload. The 150 ms target is a measurement goal.

### One active client

The same build ran with one and four slots. Each row pools the three
64-token additions following the initial fill or extension. Decode rate
divides total tokens after the first by total native decode time. This
weights longer answers more heavily than short responses that stop
early. First-token latency is the median including native transport.

| Starting tokens | 1 slot tok/s | 4 slots tok/s | 1 slot first token | 4 slots first token |
| ---: | ---: | ---: | ---: | ---: |
| 65,536 | 61.4 | 62.3 | 209 ms | 208 ms |
| 131,072 | 71.5 | 71.0 | 223 ms | 221 ms |
| 261,120 | 65.8 | 71.7 | 253 ms | 251 ms |

Across all twelve requests, including the three history fills, all 1,295
generated tokens matched. The largest observed slowdown from enabling
four slots was 0.8%. These runs used one process per configuration, so
the result at 261,120 tokens may include variation between processes.
The four-slot configuration held five more expert ranks per routed block
because it maps embeddings from host memory. The initial 65,536-token
prompt took 176.3 seconds to first token with four slots and 178.2 seconds
with one slot. Subsequent history fills reused prior input.

### Numerical checks on the earlier four-slot build

The 54-run test used a 56-token limit and included greedy and seeded
sampling. All 48 speculative runs matched their six plain controls in
token IDs and every FP32 score on 1,488 visited rows, including terminal
draws. Strata loaded the four original shards independently and verified
the same input IDs. Its top token matched on each of the three last
prompt rows. The table gives KL from the shard distribution to the
GGUF distribution and the GGUF's change in NLL on the shard top token.

| Prompt | KL in nats | Change in NLL in nats |
| --- | ---: | ---: |
| Arithmetic | 0.000195 | −0.000629 |
| Python | 0.000126 | −0.005503 |
| Italian | 0.000549 | −0.001804 |

A hardware diagnostic checked every nonnegative FP32 bit pattern below
64 against the CPU's BF16 rounding thresholds for the clamped activation.
Direct GPU evaluation missed 1,027 cases on CUDA and 921 on HIP. The
shared thresholds produced zero mismatches on both devices across
1,115,684,864 inputs each. A separate GPU check compared sparse index
selection with a CPU sort for tied and random scores, branched paths,
mixed lengths up to 262,144 and batches up to 16 rows.

The placement test started four independent streams at each of 96,
2,044 and 4,092 prompt tokens. Two were greedy and two sampled. Plain
controls ran all routed experts on the Radeon. The normal placement
matched the controls on all 2,304 jointly generated tokens and 576
additional cold-start tokens, including the full score vectors. These
checks crossed the sparse attention switch and the first KV growth
and draft window boundaries.

With the dynamic RTX budget artificially capped at 96 MiB, the four
4,092-token controls forced up to 7,802 MiB of host allocations for
snapshots and KV buffers. All 768 subsequent speculative draws across
the four clients matched the solo score vectors and token IDs. This
exercise measures spill correctness under memory pressure. It does
not predict performance at full context with host-resident KV.

**Earlier cache discrepancy.** With the same prefix restored, DFlash2
matched plain decoding on every score and token for four 32-token
continuations. A separate cold run can use different matrix shapes and
group expert operations differently when the prefix ends inside a
512-token prefill chunk. On repeated synthetic input, this changed the
first greedy token for two of the four prompts. The table compares the
last prompt row of a cold run with the restored prefix plus 34 new tokens.

| Reused tokens | KL in nats | Same 32 generated IDs |
| ---: | ---: | :--- |
| 94 | 0.2547 | Yes |
| 511 | 2.6431 | No |
| 512 | 0 | Yes |
| 1,958 | 2.1000 | No |

The new block boundary and replay checks above cover the tested
extensions. Broader sampling coverage and long-context comparisons
with the original shards remain unqualified.

## Earlier single-session measurements on 20 December 2026

On the RTX 3090 and Radeon 8060S, the ordered kernel loaded 108 of 512
experts per routed block on the RTX at short context. The following
single-session runs used one warm process, 512-token prefill chunks and
fresh prompts. Each cell reports one run, so small differences can be noise.
The first-token column measures the automatic mode from the start of
native prompt processing through the first token. It includes a prompt
logit dump and excludes model loading, tokenization, HTTP and queue time.
Decode rates count tokens after the first. The timing sweep used active
OpenMP waiting. The service uses passive waiting to avoid spinning at idle.

| Prompt | In / out | First token | Plain tok/s | Linear 1 | Linear 2 | Tree 5 | Auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python, greedy | 24 / 56 | 98 ms | 57.1 | 65.9 | 82.9 | 82.8 | 85.6 |
| Italian, greedy | 18 / 46 | 83 ms | 55.7 | 54.1 | 50.3 | 42.7 | 53.9 |
| Python, sampled | 24 / 56 | 106 ms | 53.8 | 63.6 | 76.5 | 84.8 | 87.8 |
| Italian, sampled | 18 / 22 | 84 ms | 51.8 | 45.4 | 42.9 | 37.2 | 46.7 |
| Repeated text, greedy | 512 / 36 | 1.50 s | 56.1 | 67.7 | 74.1 | 86.6 | 74.2 |
| Repeated text, greedy | 4,096 / 24 | 12.05 s | 56.2 | — | — | 76.1 | 78.9 |

Sampling used temperature 0.8, top-p 0.95, min-p 0.005 and seed 777.
DFlash2 helped most with predictable continuations. The Italian requests
show the cost of keeping it active when few proposals match. The controller
can also spend several rounds discovering the faster shape.

For context, the local Strata build with MTP depth 2 reported 195 ms prefill
and 59.7 tok/s on the same GGUF and 24-token greedy Python request. It used
one GPU, 14 CPU threads, 2 GiB reserved VRAM and no expert profile.
Each engine reports its own times. The local Project Maya CUDA executable
rejected this GGUF with an unsupported configuration error. TensorFold
was a source reference only.

### API run

The local Podman service took about 44 seconds to become ready. For the
19-token arithmetic prompt, native prompt processing took 170.2 ms on
the first request, 0.6 ms on an immediate repeat with all 19 tokens reused
and 82.5 ms on a fresh request after other activity. These are service
timings from the completion responses. The run covered low-effort reasoning,
forced and automatic tool calls, streaming, seeded sampling, one queued
client and cancellation on disconnect. The next request after cancellation
returned the correct arithmetic result.

### Growing one sequence

The earlier engine used the service environment for this run, with passive
OpenMP waiting and DFlash2 in automatic mode. Each extension used a synthetic
repetition of the Python prompt body and requested 32 greedy output tokens.
The three timing columns measure only the new extension and its response.
The repeated input tests capacity and prefix reuse. It does not measure
recall or the quality of an answer about a long document.

| Prompt tokens | Reused | Prompt seconds | New prompt tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 0 | 1.42 | 361.4 | 47.6 |
| 4,096 | 512 | 9.37 | 382.3 | 48.8 |
| 32,768 | 4,096 | 75.69 | 378.8 | 48.2 |
| 131,072 | 32,768 | 263.53 | 373.0 | 57.2 |
| 262,104 | 131,103 | 360.54 | 363.3 | 64.9 |

The final extension reused 31 matching output tokens from the previous
request in addition to its 131,072 prompt tokens. It processed 131,001 new
tokens. The 32 output tokens and eight reserved positions filled the
configured 262,144-token budget.

### Earlier numerical checks

The single-session build passed the 54-run paired check with a 56-token limit.
All 48 speculative runs matched their six plain controls in generated IDs
and every FP32 score on 1,488 visited rows, including the final draws. This
covers three short prompts with greedy decoding and one sampling seed.
Another eight runs began with 2,044 prompt tokens and crossed the switch
to sparse attention. The six speculative runs matched their two plain
controls on all 192 generated tokens and their full score vectors.

Separately, Strata loaded the original four shards with one CPU worker,
expert profiling disabled and no expert residency or promotion. All three
top tokens matched. The GGUF and shard scores differed slightly.

| Last prompt row | KL in nats | Change in NLL in nats |
| --- | ---: | ---: |
| Arithmetic | 0.000156 | −0.001304 |
| Python | 0.000289 | +0.009930 |
| Italian | 0.000216 | −0.002857 |

An earlier kernel sweep found larger changes for the Python prompt.
The CPU, vectorized HIP and mixed paths changed NLL by +0.0133, +0.0247
and +0.0247 nats respectively. This is why the service keeps the ordered
FP32 reductions even where the alternatives prefilled faster.

These checks cover specific trajectories. They leave broader prompt
coverage, other sampling seeds and long-context agreement against the
original shards unqualified. The build remains marked unqualified.
