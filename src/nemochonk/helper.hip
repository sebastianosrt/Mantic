#include <hip/hip_runtime.h>
#include "expert_kernel.cuh"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace mantic::nemo {
static void hip_check(hipError_t e) {
    if (e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
class Radeon final : public Helper {
    hipStream_t stream{};
    Group* groups{};
    // Small dispatches can consume the command and latent rows directly
    // from coherent system memory. finish() fences the next CPU overwrite.
    struct Dispatch {
        Group groups[160];
        uint16_t latent[16*768];
    };
    Dispatch *command{}, *mapped{};
    float* mapped_result{};
    float *tiled{}, *latent{}, *inter{}, *result{}, *staging{};
    std::vector<void*> registered;
    std::vector<int> slots;
    std::vector<Group> grouped;
    int packed=0;
    float* direct=nullptr;
public:
    void init(int chunk) {
        hipDeviceProp_t prop{};
        hip_check(hipGetDeviceProperties(&prop,0));
        if (strncmp(prop.gcnArchName,"gfx1151",7)) throw std::runtime_error("expected gfx1151");
        hip_check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
        hip_check(hipHostMalloc(&command,sizeof(Dispatch),hipHostMallocMapped));
        hip_check(hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped),command,0));
        hip_check(hipMalloc(&groups,chunk*10*sizeof(Group)));
        hip_check(hipMalloc(&tiled,chunk*768*4));
        hip_check(hipMalloc(&latent,chunk*768*4));
        hip_check(hipMalloc(&inter,chunk*10*4096*4));
        hip_check(hipMalloc(&result,chunk*10*768*4));
        hip_check(hipHostMalloc(&staging,chunk*10*768*4));
    }
    ~Radeon() override {
        if (stream) (void)hipStreamSynchronize(stream);
        for (auto p : registered) (void)hipHostUnregister(p);
        if (command) (void)hipHostFree(command);
        (void)hipFree(groups);
        (void)hipFree(tiled);
        (void)hipFree(latent);
        (void)hipFree(inter);
        (void)hipFree(result);
        if (staging) (void)hipHostFree(staging);
        if (stream) (void)hipStreamDestroy(stream);
    }
    const uint8_t* map(void* base, size_t bytes) override {
        hip_check(hipHostRegister(base,bytes,hipHostRegisterMapped));
        registered.push_back(base);
        void* p;
        hip_check(hipHostGetDevicePointer(&p,base,0));
        return static_cast<const uint8_t*>(p);
    }
    void share_output(float* output,size_t bytes) override {
        if (hipHostRegister(output,bytes,hipHostRegisterDefault)==hipSuccess) {
            registered.push_back(output);
            direct=output;
            if (hipHostGetDevicePointer(reinterpret_cast<void**>(&mapped_result),output,0)!=hipSuccess) {
                mapped_result=nullptr;
                (void)hipGetLastError();
            }
        } else {
            // Some drivers cannot register another runtime's pinned pages.
            (void)hipGetLastError();
        }
    }
    void start(const Group* jobs, int n, const void* x, int rows, bool ordered, bool verify) override {
        int width=1;
        slots.clear();
        packed=0;
        // On gfx1151 the latency of a host upload above 16 KiB can jump
        // by ~2.5 ms per routed layer, starting at six latent rows.
        // Bound each copy for verification and short prompt additions.
        // Keep the bulk transfer for long prefill chunks.
        auto upload=[&](auto* dest,const auto* src,int count) {
            constexpr int small=15*1024/sizeof(*src);  // five FP32 or ten BF16 rows
            int step=rows<=128 ? small : count;
            for (int i=0;i<count;i+=step)
                hip_check(hipMemcpyAsync(dest+i,src+i,std::min(step,count-i)*sizeof(*src),
                                         hipMemcpyHostToDevice,stream));
        };
        Widths counts{};
        if (ordered) {
            grouped.resize(n);
            counts=group_by_width(jobs,n,grouped.data());
            jobs=grouped.data();
            for (int i=0;i<n;++i) packed+=jobs[i].count;
        } else {
            for (int i=0;i<n;++i) {
                width=std::max(width,jobs[i].count);
                slots.insert(slots.end(),jobs[i].slots,jobs[i].slots+jobs[i].count);
            }
        }
        if (verify && ordered && rows<=16) {
            memcpy(command->groups,jobs,n*sizeof(Group));
            memcpy(command->latent,x,rows*768*sizeof(uint16_t));
            launch_grouped<true>(mapped->groups,counts.data(),mapped->latent,tiled,rows,inter,
                                 mapped_result ? mapped_result : result,stream);
            hip_check(hipGetLastError());
            if (!mapped_result)
                hip_check(hipMemcpyAsync(direct ? direct : staging,result,packed*768*4,hipMemcpyDeviceToHost,stream));
            return;
        }
        upload(groups,jobs,n);
        auto input=reinterpret_cast<uint16_t*>(latent);
        if (ordered) upload(input,static_cast<const uint16_t*>(x),rows*768);
        else upload(latent,static_cast<const float*>(x),rows*768);
        if (verify && ordered)
            launch_grouped<true>(groups,counts.data(),input,tiled,rows,inter,result,stream);
        else if (ordered)
            launch_grouped(groups,counts.data(),input,tiled,rows,inter,result,stream);
        else launch_experts(groups,n,width,latent,inter,result,stream,false);
        hip_check(hipGetLastError());
        hip_check(hipMemcpyAsync(packed && direct ? direct : staging,result,(packed ? packed : rows*10)*768*4,hipMemcpyDeviceToHost,stream));
    }
    void finish(float* out) override {
        hip_check(hipStreamSynchronize(stream));
        if (packed && !direct) memcpy(out,staging,packed*768*4);
        for (int slot : slots) memcpy(out+slot*768,staging+slot*768,768*4);
    }
};
extern "C" __attribute__((visibility("default"))) Helper* nemo_helper_v5(int chunk,const unsigned* edges) {
    auto* helper=new Radeon;
    try {
        helper->init(chunk);
        hip_check(hipMemcpyToSymbol(HIP_SYMBOL(clamp_edges),edges,clamp_bins*sizeof(unsigned)));
    }
    catch (...) { delete helper; throw; }
    return helper;
}
}
