#pragma once
#include <cstdint>

namespace mantic::core::engram_detail {
inline constexpr int kEngCols = 24, kEngDim = 256, kEngRowMax = 272, kEngDead = -1;
// an image row's Engram "row number": no table row, the row decodes to zeros (llama.cpp's engram_keep = 0: the layer's
// add is x += g * val with val = engram_kv(rows) = 0, so the stream is unchanged)
inline constexpr uint64_t kEngRowZero = ~0ull;
inline constexpr int kV41Blk = 256;   // the prompt path's Engram rows a block

}
