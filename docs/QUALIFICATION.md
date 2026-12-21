# Release verification

## Host checks

Extract the verified source archive or use a clean checkout with both pinned submodules. Follow the
[installation instructions](../README.md#quick-start), build with `./tools/build.sh`
and run `./tools/test.sh`. This checks the HIP compatibility mappings, Python
tests and the native tests in [the host allowlist](../config/host-tests.json).
Set `MANTIC_TOKENIZER` to the absolute path of a prepared DeepSeek pack's
`tokenizer` directory to include the vocabulary-dependent tests.
Check the mock API with a health request and a streaming chat. In a Git checkout, verify that
`git status --porcelain` stays empty after setup.

## Hardware checks

Run one GPU workload at a time with other model services stopped. Verify
free RAM and GPU memory before loading. The launcher acquires the shared
`/tmp/abyss-ds41-gpu.lock` itself. For a standalone GPU test that does not
acquire the lock, use `flock` on that file. Keep the service idle between tests.

Install only with Mantic stopped. For NemoChonk, follow the
[direct loader checks](NEMOCHONK.md#reproduce-the-checks). Use
`--model nemochonk-derisked` for the shards and `--model nemochonk` for
Preview. Verify the selected drafter in `./mantic check` and `/health`.
Test the default BF16 target separately from the optional S8_K conversion.
See the [v0.3.0 checks](NEMOCHONK.md#v030-validation) for coverage.
For DeepSeek, verify the selected bundle checksums, prepare the
pack and run `./mantic check`. Start `./mantic serve` in the foreground. In a
second terminal check `/health` for the expected version, model, context and
`ok` status. Request a short completion, check the text and token counts,
then stop the server with Ctrl+C and confirm that the container and GPU
process have exited. Keep effective configuration and logs private.

## Interpreting results

A smoke test exercises startup, generation and shutdown. Broader claims need
separate evidence for the selected checkpoint, engine, runtime and settings.
For numerical changes compare teacher-forced scores with a fixed control.
The inherited thresholds are mean KL at most 0.001 and NLL delta at most 0.01.
Exercise long prompts, session reuse, cancellation and restart separately.
Report cold loading, prefill, cached first-token latency and decode separately.
See [execution pack criteria](EXECUTION_PACK.md#performance-model-and-acceptance)
for the additional requirements on experimental storage formats.
