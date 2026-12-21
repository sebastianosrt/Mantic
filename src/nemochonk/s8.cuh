#pragma once
#include "runtime.cuh"

namespace mantic::nemo {
struct Matrix {
    BF* bf{};
    int8_t* codes{};
    float* scales{};
    explicit operator bool() const { return bf || codes; }
};

// All target projections use one stream, including captured graphs.
struct S8 {
    int8_t *hi{}, *lo{};
    float *scales{};
    int capacity{};
    void init(Arena&, int chunk);
    template<class T>
    void linear(const BF*, Matrix, T*, int m, int n, int k, cudaStream_t);
};
void encode_s8(Matrix dst, const BF* data, size_t count, size_t offset);
}
