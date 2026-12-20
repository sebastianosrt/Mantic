#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mantic::nemo {
constexpr size_t matrix_bytes = 768*4096 / 32 * 17;
constexpr size_t expert_bytes = 2*matrix_bytes;
constexpr int group_size = 8;
// Output indices identify (token, router rank). Never reduce across
// experts inside a worker. Completion order must not affect rounding.
struct Group {
    const uint8_t* w;
    int count, slots[group_size];
    bool single;
    // Dense output offset for an ordered Radeon group. The input and
    // intermediate slots retain their original route numbering.
    uint16_t output;
};
// Counting sort changes only the job launch order. Keep the original
// membership, including single-route tails after a full eight-route group.
using Widths=std::array<int,group_size+1>;
inline Widths group_by_width(const Group* jobs,int n,Group* sorted) {
    Widths counts{}, cursor{};
    for (int i=0;i<n;++i) ++counts[jobs[i].count];
    for (int j=1;j<=group_size;++j) cursor[j]=cursor[j-1]+counts[j-1];
    // The pinned CUDA jobs leave unused slots uninitialized.
    for (int i=0;i<n;++i) std::memcpy(sorted+cursor[jobs[i].count]++,jobs+i,sizeof(Group));
    return counts;
}

// Score two successive bulk chunks independently. A single burst must
// not displace a resident expert. Lower expert IDs break ties.
struct Demand {
    using Counts=std::array<int,512>;
    Counts previous{};
    struct Swap { int incoming=-1, outgoing=-1; };

    Swap observe(const Counts& current,const Counts& slot) {
        Swap pick;
        int high=0, low=INT32_MAX;
        for (int id=0;id<512;++id) {
            int floor=std::min(previous[id],current[id]);
            int peak=std::max(previous[id],current[id]);
            if (slot[id]<0 && floor>high) { high=floor; pick.incoming=id; }
            if (slot[id]>=0 && peak<low) { low=peak; pick.outgoing=id; }
        }
        previous=current;
        if (pick.outgoing<0 || high<2*std::max(1,low)) return {};
        return pick;
    }
};
void pack_ordered(const uint8_t*, uint8_t*);
void cpu_experts(const Group*, int, const float*, float*, float*, int);
struct Helper {
    virtual ~Helper() = default;
    virtual const uint8_t* map(void*, size_t) = 0;
    virtual void start(const Group*, int, const float*, int, bool, bool) = 0;
    virtual void finish(float*) = 0;
};
// Positive BF16 encodings below 16, in increasing order.
constexpr unsigned clamp_bins=0x4180;
void build_clamp_edges(unsigned* edges);
using MakeHelper = Helper*(*)(int,const unsigned*);
}
