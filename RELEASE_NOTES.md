# Mantic v0.1.0

This first source release serves DeepSeek V4.1 Flash 1017
on a Linux workstation with an RTX 3090, Radeon 8060S, 128 GB RAM and local NVMe.

- Run DeepSeek with a DSpark drafter and up to four concurrent conversations.
  Choose the base, Small or Coder checkpoint, or register another compatible quant.
- Enable image inputs with the optional DeepSeek vision projector.
- Use OpenAI-compatible chat completions or Anthropic messages, stream responses
  and monitor the service in the terminal dashboard.

## Installation

```bash
git clone --depth 1 --branch v0.1.0 --recurse-submodules --shallow-submodules https://github.com/sebastianosrt/Mantic.git
cd Mantic
```

Follow the [quick start](https://github.com/sebastianosrt/Mantic/blob/v0.1.0/README.md#quick-start).
Both pinned Git submodules are required. The automatic source archives omit them.
This release ships source only. The base download is approximately 254 GB.
The mock API runs without weights or GPUs.

## Validation and limits

The release passed 632 Python tests and 35 native host tests. A real DeepSeek
base-model request completed on the RTX 3090 and Radeon 8060S.

See the [validation record](https://github.com/sebastianosrt/Mantic/blob/v0.1.0/docs/IMPLEMENTATION.md)
for the tested configuration. A short inference check establishes basic serving
functionality only. Optional checkpoints, vision, long contexts and performance
require separate validation. The runtime image is built locally when missing.
Keep the service on loopback unless you have configured access controls.

See [upstream notices](https://github.com/sebastianosrt/Mantic/blob/v0.1.0/THIRD_PARTY_NOTICES.md).
