# Next NemoChonk Nano throughput experiments

Use the [December 20 optimized engine](NEMOCHONK.md#staged-throughput-measurements-on-20-december-2026)
as the baseline. Freeze its executable and matching HIP library before
rebuilding. Keep ordered target arithmetic, the existing chat template,
prompt block boundaries, cache replay and DFlash2 enabled. Stage each
experiment separately on the RTX 3090 and Radeon 8060S.

## What the current runs show

The 32,768-token Python document runs used four available slots and
96-token replies. These medians come from three process runs with three
repeats per process. Round times and RTX route shares cover steady cached
decode. First-token times cover rendered follow-ups.

| Active | Verification ms/round | Draft ms/round | RTX share of decode routes | Slowest follow-up first token |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 28.0 | 5.8 | 22.9% | 220 ms |
| 2 | 39.3 | 8.8 | 26.3% | 458 ms |
| 3 | 40.7 | 11.3 | 24.8% | 725 ms |
| 4 | 42.9 | 15.1 | 27.7% | 966 ms |

For each group in `results.jsonl`, divide summed `verify_ms` and
`draft_ms` by summed `rounds`. A joint round counts once per participating
stream in both numerator and denominator. These are participant-weighted
durations. Verification includes sampling and commit. Compute route share
as summed `hits` divided by summed `routes`. Take medians within each
process before comparing processes.

Across each combined 16K and 32K run, the RTX handled 70.5% of eligible
bulk routes. Promotions uploaded about 106.5 GiB. Returned Radeon results
for those routes amounted to another 148.3 GiB, calculated from the
`engine.log` route misses times 768 FP32 values. These totals cover
eligible bulk chunks across the process. Timings are needed to determine
how much of either transfer delays the next layer.

## Experiment order

1. **Measure waits in the routed layers.** In [engine.cu](../src/nemochonk/engine.cu)
   and [helper.hip](../src/nemochonk/helper.hip), sample route readiness,
   CPU grouping, local CUDA work, HIP uploads, kernels, result staging,
   promotion waits and the final merge. Split observations by layer,
   verification width, prompt row count and active decoders. Use events
   within each device and a host clock for waits. Read events after the
   existing barriers. Overlapping GPU intervals cannot be added to predict
   wall time. Disable tracing for all acceptance runs.
2. **Reduce the cost of returning expert results.** First test a single
   host buffer registered with both runtimes for ordered HIP output.
   This removes the CPU copy from HIP staging into CUDA staging. Keep the
   current path on registration failure. Fence HIP writes before CUDA
   reads and the last CUDA read before buffer reuse or teardown. Then test
   two buffers and an independent copy stream for bulk chunks if the trace
   shows exposed transfer time. Preserve group membership, FP32 output,
   original route weights and merge order. Benchmark the two changes
   separately for 1–16 verification rows, short extensions and 512-row
   prompts. Keep the small upload limit on the Radeon.
3. **Test expert residency against elapsed time.** Replay per-layer route
   counts from fresh prompts, rendered follow-ups and decode. Compare
   today's two-chunk rule with a decayed demand estimate that also records
   short turns and verification. Rank replacements by estimated saved
   time after upload cost, with a byte budget and a minimum residence
   interval. Begin with swaps only at existing safe bulk boundaries.
   Test alternating unrelated documents and a cold process to expose
   cache churn. Reject policies that improve hit rate while slowing a
   client. Check shrink, refill, spill and cancellation after a swap.
4. **Batch the remaining per-session draft attention launches.**
   [Draft::propose](../src/nemochonk/dflash.cu) batches projections but
   loops over sessions for preparation, attention and merge in each of
   five layers. Try a session dimension with separate scratch offsets,
   ring bases and valid block counts. Retain all 16 bidirectional rows,
   the 128-key partitions and their merge order. Compare proposal IDs,
   parents, accepted paths and target scores for mixed lengths and ring
   wraparound. Account for extra scratch in the expert and KV budget.
   Retain the single-session path if batching adds overhead.
5. **Tune mixed scheduling last.** With three decoders, the incoming 32K
   prompt reached 1,536 completed tokens before the first stream's last
   token in all three runs. That overlap lasted about 3.33 seconds of a
   31.89-second median time to first token. Add a sustained case in
   [the session benchmark](../tools/bench_nemochonk_sessions.py) with
   longer answers or fixed successive turns so the arrival stays under
   load. Report completed prompt tokens during overlap, original client
   rates and gaps, arrival latency and all completions per minute.
   Compare the current 45 ms bulk cap with a time budget based on recent
   measured layer and decode costs. Keep yields at layer boundaries and
   reject improvements obtained by starving the new request.

## Acceptance for each candidate

* Run [the staged checks](NEMOCHONK.md#comparing-staged-nemochonk-builds)
  under the shared GPU lock with serving idle. Compare raw exported
  `parity`, `anchor` and 32K document score rows byte for byte, including
  terminal draws. Require identical input IDs, reuse, outputs and finish
  reasons. Test greedy and seeded sampling, placement, 2,048 and 4,096
  boundaries, cancellation and retry, and 64/96 MiB pressure cases.
* Screen each isolated change at 4K. For promising candidates run three
  alternating process pairs at 4K, 16K and 32K with one through four
  active streams, plus a one-slot control. Include fresh prompts, true
  chat extensions and arrivals during one through three active streams.
  Use the same frozen document and request order across builds.
* Compare paired medians with `tools.assess_nemochonk`. Keep repeatable
  gains in prompt processing or completed turns per minute with no
  repeatable aggregate or per-client decode loss. Report first-token
  times and p95 and maximum gaps separately. Repeat ambiguous results
  in reverse order. Run the capacity suite through four full windows
  on the combined candidate and check spill and expert counts. Keep
  the binaries staged and the installed service unchanged.
