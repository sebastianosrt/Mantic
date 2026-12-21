# Mantic v0.3.0

Mantic adds native NemoChonk Nano 95B A7B inference alongside DeepSeek
V4.1 Flash on the RTX 3090 and Radeon 8060S. Up to four text sessions
share the GPUs, with streaming, tool calls and prefix reuse.

## Get started

Verify `mantic-0.3.0.tar.gz` with `sha256sum -c mantic-0.3.0.tar.gz.sha256`.
The source archive includes both pinned llama.cpp trees. Git checkouts
need `git submodule update --init`. Follow the [build instructions](README.md#setup)
and install with Mantic stopped. Existing installations can keep their
`mantic.yaml`.

- Press `d` in `./mantic.sh` and select **NemoChonk Nano Derisked + DMTP-5**
  to download and start the model. The seven Blackfrost files and Strata
  companion total 64.4 GB. The launcher preserves `default_model`.
- For existing targets, choose **NemoChonk DMTP-5 companion only** or run
  `.venv/bin/python -m tools.restore_assets --model nemochonk-dmtp5`.
  Derisked requires this file. Preview uses it when present, with DFlash2
  as a fallback for older installations. Startup skips the timing comparison.
- Run `./mantic serve --model nemochonk-derisked` for the original weights.
  Add `--quantize` to convert selected projections to S8_K in memory.
  This changes scores and can change answers. MXFP4 experts stay intact.

## Performance and limits

On the [Preview 4K–32K workload](docs/NEMOCHONK.md#preview-prompt-and-decode-measurements),
the optimizations improved median prompt throughput by 24.5% in BF16
and 27.0% with S8_K over the earlier DMTP-5 build. Median cached decode
rose 1.7% in both modes. These results cover one to four active sessions.

The host suite passed 742 Python tests, 38 native tests and the HIP
compatibility check. Preview matched the optimized build on all 1,117
saved score vectors across BF16 and S8_K. Derisked passed both precisions
with four active decoders, cached turns, cancellation and host spill.
See the [NemoChonk checks](docs/NEMOCHONK.md#v030-validation) for score
comparisons and tested lengths. Four simultaneous full 256K windows remain
unqualified. The previously observed [DeepSeek dual-GPU numerical failure](docs/IMPLEMENTATION.md#numerical-checks)
still applies. Unsloth and Maya Flash 1214 layouts remain unqualified.
