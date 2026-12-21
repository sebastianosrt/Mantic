# Third-party notices

These notices cover the upstream contributions identified below. This release
adds no license grant for Mantic's original changes. Model weights are obtained
separately under their publishers' terms.

## Engine and serving code

Mantic derives from [Abyss](https://github.com/zephel01/Abyss), including
Strata code. The terminal interface and Radeon expert kernels incorporate
code from [Project Maya](https://github.com/mw00/project-maya).
The [source lock](sources.lock.yaml) records the Abyss and llama.cpp revisions.
Both upstream projects carry the following MIT terms. The Strata notice
appears in both projects and the Project Maya notice covers its contributions.

MIT License

Copyright (c) 2026 Peasant Smith and the Project Maya contributors
Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Other dependencies

- [llama.cpp and GGML](https://github.com/ggml-org/llama.cpp) and [vendored GGML material](third_party/ggml/LICENSE)
- [ExLlamaV3](third_party/exllamav3/LICENSE)
- [JSON for Modern C++](third_party/nlohmann/LICENSE.MIT)

## DeepSeek notice

MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## NemoChonk Nano

The [Strata subset](src/nemochonk/strata) includes its
[MIT license](src/nemochonk/strata/LICENSE) and
[notices](src/nemochonk/strata/NOTICE.md). Mantic adapted the GGUF reader,
CUDA kernels, cache allocation code and sampler for a single RTX 3090.
Changes include branch-specific recurrent history and sparse attention,
stable top-k selection and deterministic sampling tie breaks.
The optional DMTP-5 drafter adapts the [Strata ncx kernels](https://github.com/Niko1221/Strata/tree/5e99cab09deed62e2628d2b5a710dfe99cee9ab8/engine/src/nemochonk/ncx)
for expert evaluation, attention, routing and token proposals. The MIT
license and the alesha-pro attribution in the notices above apply.
The [NemoChonk template](serve/nemochonk-chat_template.jinja) comes from
Strata's `terminal/data/nemochonk-chat_template.jinja` at the same revision
under the same MIT license.

The scalar S8_K codec and SM86 kernels in `s8_codec.hpp` and
`s8_kernels.cuh` are adapted from Strata's `nemochonk_codecs.hpp` and
`ncx` CUDA sources at revision `498e83443241ed51e7054ce5c89dcd90406aa10f`
under the same MIT license. Mantic supplies the loader, scratch buffers,
ordered launch sequence and matrix dispatch.

The [TensorFold subset](src/nemochonk/tensorfold) is distributed under the
[Apache License 2.0](src/nemochonk/tensorfold/LICENSE). Mantic extracted the
BF16 CUDA helpers and DFlash2 kernels and adapted the forward pass in
`src/nemochonk/dflash.cu` for Ampere and cuBLAS.
See [sources.lock.yaml](sources.lock.yaml) for both revisions.
