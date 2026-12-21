#pragma once
#include "strata/nc_kernels.cuh"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace mantic::nemo {
using BF = __nv_bfloat16;
using namespace strata::nemochonk;
constexpr int H = 3072, V = 262144, W = 16, L = 768, I = 4096, K = 10, E = 512;
constexpr float eps = 1e-5f;
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
inline void require(bool condition, const std::string& reason) {
    if (!condition) throw std::runtime_error(reason);
}

struct Arena {
    std::vector<void*> allocations, pinned;
    Arena() = default;
    Arena(const Arena&) = delete;
    ~Arena() {
        for (auto p : allocations) cudaFree(p);
        for (auto p : pinned) cudaFreeHost(p);
    }
    template<typename T> T* device(size_t n) {
        T* p;
        check(cudaMalloc(&p, sizeof(T)*n));
        allocations.push_back(p);
        return p;
    }
    template<typename T> T* host(size_t n) {
        T* p;
        check(cudaMallocHost(&p, sizeof(T)*n));
        pinned.push_back(p);
        return p;
    }
    void release_host(void* p) {
        require(std::erase(pinned,p)==1,"unknown mapped allocation");
        check(cudaFreeHost(p));
    }
    template<typename T> T* upload(const T* src, size_t n) {
        T* p = device<T>(n);
        check(cudaMemcpy(p, src, n*sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};

// One root (the pending target token) and up to 15 candidate tokens.
struct Proposal {
    int ids[W], parent[W];
    Path paths[W];
    int size;
    int position[W];
};
struct DraftInput {
    int slot, token, pos, count;
    bool tree;
};

struct Draft {
    struct Layer {
        BF *in, *post, *qkv, *qn, *kn, *out, *gu, *down, *conv[2], *base[2];
        BF *keys, *values;
        unsigned span, ring;
    } layers[5];
    BF *fc, *hidden, *norm, *predecessor, *successor, *projection;
    BF *features, *context, *qkv, *q, *x, *xc, *y, *dyn, *attn, *gu, *act, *logits, *hid;
    float *residual, *pm, *pl, *po, *values, *part;
    unsigned *ids, *indices;
    Proposal *plan;
    cudaStream_t stream;
    cublasHandle_t blas;
    int shortlist;
    void load(Arena&, const std::string&, cudaStream_t, cublasHandle_t, int chunk, int vocab, int parallel);
    struct Commit {
        const BF* taps;
        int slot, start, rows;
    };
    void absorb(const Commit* commits, int count, unsigned remaining=0);
    void select(const DraftInput*, int batch, Proposal* result);
    void propose(const DraftInput*, int batch, const BF* embedding, const BF* head, Proposal* result);
};
}
