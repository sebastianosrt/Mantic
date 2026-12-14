// src/core/device_map.hpp - device memory whose backing can change places.
//
// cudaMalloc gives an address range and its memory for good.  Here the two are apart (CUDA's virtual memory
// management, the driver API): a RANGE of addresses is reserved once and never moves - kernels, tables and graphs
// keep the pointers they were given - and GRANULES of physical memory, all of one size and all created up front,
// are mapped under parts of a range and taken away again.  So the expert pool's tail and the conversations'
// attention-cache rows share one stock of VRAM: what the one gives up the other maps (src/core/elastic.hpp says
// which granules; this file only does it).
//
// A granule that leaves a range goes back to the stock with its bytes as they were; whoever maps it next treats
// them as garbage.  Nothing here waits for a stream: the caller unmaps only what no queued work reads or writes.
//
// One device, one thread at a time (the model's own).  The CUDA context is the runtime's: after any runtime call
// on the device (cudaSetDevice + an allocation) the driver calls below see it as current.
#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mantic::core {

class DeviceMap {
public:
    DeviceMap() = default;
    DeviceMap(const DeviceMap&) = delete;
    DeviceMap& operator=(const DeviceMap&) = delete;
    ~DeviceMap() { clear(); }

    /// The driver's smallest granule on `device` (0: the calls are not available here).
    static size_t minimum(int device) {
        size_t g = 0;
        const CUmemAllocationProp p = prop(device);
        return cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS ? g : 0;
    }

    /// Granules of `granule` bytes on `device` (a multiple of minimum(device)).  Before anything else.
    bool init(int device, size_t granule, std::string& err) {
        clear();
        const size_t min = minimum(device);
        if (min == 0) {
            err = "device memory mapping is not available on CUDA" + std::to_string(device) +
                  " (cuMemGetAllocationGranularity failed)";
            return false;
        }
        if (granule == 0 || granule % min != 0) {
            err = "a granule of " + std::to_string(granule) + " bytes is not a multiple of the driver's " +
                  std::to_string(min);
            return false;
        }
        dev_ = device;
        gran_ = granule;
        return true;
    }

    size_t granule() const { return gran_; }
    size_t granules(size_t bytes) const { return gran_ ? (bytes + gran_ - 1) / gran_ : 0; }

    /// n more granules of physical memory into the stock.  false: the device gave fewer (those are kept).
    bool create(size_t n, std::string& err) {
        const CUmemAllocationProp p = prop(dev_);
        for (size_t i = 0; i < n; ++i) {
            CUmemGenericAllocationHandle h = 0;
            const CUresult r = cuMemCreate(&h, gran_, &p, 0);
            if (r != CUDA_SUCCESS) {
                err = "device memory: granule " + std::to_string(created_) + " of " +
                      std::to_string(created_ + n - i) + " did not allocate (" + name(r) + ")";
                return false;
            }
            stock_.push_back(h);
            ++created_;
        }
        return true;
    }

    /// A range of addresses for `bytes` (rounded up to whole granules), nothing mapped.  Its id, or -1.
    int reserve(size_t bytes, std::string& err) {
        Range R;
        R.h.assign(granules(bytes), 0);
        if (R.h.empty()) {
            err = "device memory: an empty range";
            return -1;
        }
        const CUresult r = cuMemAddressReserve(&R.base, R.h.size() * gran_, gran_, 0, 0);
        if (r != CUDA_SUCCESS) {
            err = "device memory: " + std::to_string(R.h.size() * gran_ >> 20) + " MB of addresses were not reserved (" +
                  name(r) + ")";
            return -1;
        }
        ranges_.push_back(std::move(R));
        return (int) ranges_.size() - 1;
    }

    uint8_t* base(int r) const { return (uint8_t*) ranges_[(size_t) r].base; }
    size_t size(int r) const { return ranges_[(size_t) r].h.size(); }           // in granules
    bool mapped(int r, size_t g) const { return ranges_[(size_t) r].h[g] != 0; }
    size_t mapped(int r) const { return ranges_[(size_t) r].n; }                 // granules mapped in the range
    size_t stock() const { return stock_.size(); }
    size_t created() const { return created_; }

    /// Granule g of range r gets memory from the stock (readable and writable when this returns).
    bool map(int r, size_t g, std::string& err) {
        Range& R = ranges_[(size_t) r];
        if (R.h[g] != 0) return true;
        if (stock_.empty()) {
            err = "device memory: no granule left for range " + std::to_string(r);
            return false;
        }
        const CUdeviceptr at = R.base + g * gran_;
        const CUmemGenericAllocationHandle h = stock_.back();
        CUresult e = cuMemMap(at, gran_, 0, h, 0);
        if (e == CUDA_SUCCESS) {
            CUmemAccessDesc d{};
            d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            d.location.id = dev_;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            e = cuMemSetAccess(at, gran_, &d, 1);
            if (e != CUDA_SUCCESS) cuMemUnmap(at, gran_);
        }
        if (e != CUDA_SUCCESS) {
            err = "device memory: mapping granule " + std::to_string(g) + " of range " + std::to_string(r) +
                  " failed (" + name(e) + ")";
            return false;
        }
        stock_.pop_back();
        R.h[g] = h;
        ++R.n;
        return true;
    }

    /// ... and gives it back to the stock.
    bool unmap(int r, size_t g, std::string& err) {
        Range& R = ranges_[(size_t) r];
        if (R.h[g] == 0) return true;
        const CUresult e = cuMemUnmap(R.base + g * gran_, gran_);
        if (e != CUDA_SUCCESS) {
            err = "device memory: unmapping granule " + std::to_string(g) + " of range " + std::to_string(r) +
                  " failed (" + name(e) + ")";
            return false;
        }
        stock_.push_back(R.h[g]);
        R.h[g] = 0;
        --R.n;
        return true;
    }

    void clear() {
        for (Range& R : ranges_) {
            for (size_t g = 0; g < R.h.size(); ++g)
                if (R.h[g] != 0) {
                    cuMemUnmap(R.base + g * gran_, gran_);
                    cuMemRelease(R.h[g]);
                }
            cuMemAddressFree(R.base, R.h.size() * gran_);
        }
        ranges_.clear();
        for (const CUmemGenericAllocationHandle h : stock_) cuMemRelease(h);
        stock_.clear();
        created_ = 0;
    }

private:
    struct Range {
        CUdeviceptr base = 0;
        std::vector<CUmemGenericAllocationHandle> h;   // a granule's memory, 0: none
        size_t n = 0;
    };
    static CUmemAllocationProp prop(int device) {
        CUmemAllocationProp p{};
        p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        p.location.id = device;
        return p;
    }
    static std::string name(CUresult r) {
        const char* s = nullptr;
        return cuGetErrorName(r, &s) == CUDA_SUCCESS && s != nullptr ? std::string(s) : "error " + std::to_string((int) r);
    }
    int dev_ = 0;
    size_t gran_ = 0, created_ = 0;
    std::vector<Range> ranges_;
    std::vector<CUmemGenericAllocationHandle> stock_;
};

}  // namespace mantic::core
