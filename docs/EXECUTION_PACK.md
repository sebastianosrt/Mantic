# Mantic execution packs (MEP1)

MEP1 is an optional, lossless expert container. It preserves the IQ1_M,
IQ2_XXS and IQ2_XS codes, scales, codebooks, expert IDs and routing. The native
layout uses the existing CUDA, HIP and CPU arithmetic. GGUF remains the source.

The asset root is `model_dir` in `mantic.yaml`, which defaults to `models/ds41`.
Downloads, base controls, patch, draft and converted files are independent
regular files. Neither symbolic nor hard links are needed. `shards.txt` maps
logical shard names to actual absolute paths, including the standalone Engram
file. An overlay puts metadata first, its attention patch second, then base
shards. The first matching tensor wins; expert offsets remain unchanged.

## Container and provenance

All integers are little endian. The header occupies 128 bytes:

| Field | Bytes |
| --- | ---: |
| Magic `MANTMEP1` | 8 |
| Version (1), layout (0 native; 1 experimental tile64) | 4 each |
| Record count, index length | 8 each |
| Source identity, index SHA-256, codebook SHA-256 | 32 each |

Each 64-byte index entry contains four uint32 values (layer, expert, gate/up
type, down type), two uint64 values (payload offset, payload length), and the
32-byte payload SHA-256. Records start on 4096-byte boundaries and contain
`gate | up | down`, followed by zero padding to the next boundary. Index order
is deterministic. A partial pack may omit experts; those reads use GGUF.

Source identity hashes normalized native geometry followed by `sources.sha256`,
which pins every ordered source's SHA-256, size and logical name. Thus base and
overlay packs have separate identities. Converters verify source hashes before
conversion. Source-file verification also caches device/inode/size/mtime/ctime
locally, so an unchanged restored source need not be rehashed at every offline
step. Runtime checks the source identity, compiled codebook identity,
entire index, geometry, file bounds and every payload checksum. Offline verification
writes a local `.verified` stamp binding device, inode, size, nanosecond mtime and
ctime, and header hash. Runtime reuses that completed verification only when all
fields match; replacement, writes or metadata changes force a full checksum scan.
The stamp is trusted local state, not a portable signature. Never modify packs
during serving. Without a valid local stamp, startup reads the complete pack;
startup time is reported separately.
An invalid configured pack fails startup. An absent optional pack leaves the
existing GGUF path active. Do not edit source files while converting or serving.

Whole expert reads serve warming and non-streamed prefetch. Streamed disk misses
retain their existing per-role chunk readiness protocol. Aligned destinations
receive direct I/O without a full bounce copy; only an unaligned final page
needs copying. Unaligned role/chunk reads retain the bounded bounce path, and
direct-I/O failure falls back to buffered reads. Cache slots still contain one
native representation with their original byte counts.

## Experimental tile64 layout

Each matrix is ordered by `[output_row/64, input_column/256]`. Within a tile,
codes and scale fields are grouped by sub-block and row. IQ1_M's global FP16
scale is reconstructed from its four stored nibbles; the remaining 48 scale
bits stay packed. This rearranges bits without rounding or expansion.

| Type | Native block bytes / 256 weights | Tile bytes / 64 rows |
| --- | ---: | ---: |
| IQ1_M | 56 | 3584 |
| IQ2_XXS | 66 | 4224 |
| IQ2_XS | 74 | 4736 |

Python inverse conversion must reproduce every original byte. The independent
C++ encoder and CUDA/HIP field-plane decoders are tested against that layout. CUDA
decodes directly into shared-memory tensor-core tiles, without materializing
FP16 weight matrices. `Group.layout` is explicit; the default is native.

The rebuilt CUDA 13 screens preserve native fused outputs bit-for-bit on
synthetic weights across all eight model type pairs, but tile/native speed ratios
are 0.927–0.989 at 1/8/32 rows. At 128 rows, the tiled path also loses to
cuBLAS. The HIP synthetic screen ranges from 0.9013 to 1.0715; its isolated
IQ2_XXS/IQ2_XXS win at 65 rows has not been qualified on real samples.

Consequently **tile64 is not accepted by the serving loader**, no HIP tile
dispatch is enabled, and the existing native representation remains in every
runtime memory tier. The tests exercise prefill-style consumers, including when
tested at one row; they do not establish production decode behavior. Source and
SASS inspection identify scalar loads and extra address/shift work, with unchanged
register counts. More diagnosis is required before another layout is selected.

## Reproduction

Restore pinned assets and generate controls:

```bash
.venv/bin/python -m tools.restore_assets --ablate --report artifacts/restored-assets.json
.venv/bin/python -m tools.prepare_assets
.venv/bin/python -m tools.prepare_assets --ablate
```

After a sample consumer demonstrates a benefit and passes the compact speed
gate, build and verify its full pack using the desired base or overlay controls:

```bash
.venv/bin/python -m tools.execution_pack build --pack models/ds41/pack --output models/ds41/native.mep
.venv/bin/python -m tools.execution_pack verify --pack models/ds41/pack --output models/ds41/native.mep
```

`--layout tile64` builds the experimental artifact. `--limit-gib` builds a
deterministic prefix for format development, not a workload-selected cache.
Outputs are written as `.partial`, fsynced, and renamed only after completion;
existing outputs and incomplete conversions are never overwritten. Preserve or
remove an incomplete conversion explicitly before restarting it.

Enable a verified native pack in the candidate configuration only.
Its path resolves relative to the configuration file.

```yaml
env:
  MANTIC_EXECUTION_PACK: models/ds41/native.mep
```
The launcher also mounts its parent directory into Podman
read-only when needed. The default configuration does not enable MEP1.

Run host checks with `./tools/test.sh`. `native_f16_test --tile64`
adds CUDA numerical/guard checks; `--bench --rows N` compares against both native
fused execution and dequantization plus cuBLAS. GPU checks hold
`/tmp/abyss-ds41-gpu.lock` with serving idle. `tools/bench_execution_pack.cpp`
screens direct I/O at 1/4/8 workers and 1/4/8 chunks, with alternating order.
Its throughput is an I/O result, not an inference speedup.

## Performance model and acceptance

The original expert payload is 123.0029296875 GiB across 15,360 experts and
543,581,798,400 weights: 1.94375 bits/weight on average. Record alignment adds
9 MiB; the header and index add 964 KiB including alignment. Total MEP1 size is
123.01263809204102 GiB. Permanent one-byte expansion would instead require
506.25 GiB before scales and metadata.

For non-overlapping fractions `f_io` and `f_kernel` of baseline elapsed time:

`speedup = 1 / (1 - f_io - f_kernel + f_io / io_gain + f_kernel / kernel_gain)`.

No MEP candidate has an end-to-end speed result. The native full conversion
was stopped before completion.

Measured diagnostic host-read waits provide an optimistic 1.0090x / 1.0049x
prefill bound for a hypothetical 1.25x reduction at 4K / 32K. These intervals
may overlap useful work. They are not additive to CUDA/HIP activity times and
are not measured candidate gains. Cold startup, warm prefill, cached TTFT and
decode are separate workloads.

Avoiding three FP16 weight intermediates corresponds to 135 MiB of logical
write/read traffic per expert. Existing fused kernels already avoid that traffic;
it is not a new tile64 benefit, nor necessarily measured DRAM traffic.

Deployment requires repeatable >=5% improvement in the chosen end-to-end
prefill/decode workloads, no repeatable >2% regression elsewhere, source-byte
integrity, lifecycle checks, and teacher-forced KL <=0.001 / NLL delta <=0.01.
Measure cold load, warm prefill, cached TTFT and decode separately. Keep larger
batches on the measured cuBLAS path. Build completion, mock API tests and kernel
microbenchmarks do not establish full-model or long-context qualification.
