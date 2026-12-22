#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tools/build_mounts.sh
image=$(.venv/bin/python -c 'from tools.launch import ensure_image; print(ensure_image())')
exec podman run --rm --name mantic-build --cpus 4 --memory 12g \
  "${build_mounts[@]}" -w "$PWD" --entrypoint bash "$image" -lc \
  'cmake -S . -B build-dev -DMANTIC_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DMANTIC_IGPU_ARCH=gfx1151 -DMANTIC_GGML_DIR="$PWD/third_party/llama.cpp" -DMANTIC_BUILD_TESTS=ON && cmake --build build-dev --target mantic mantic_igpu mantic-nemochonk -j 3 && cmake -S src/vision -B build-dev/vision > /dev/null && cmake --build build-dev/vision --target mantic-vision -j 3'
