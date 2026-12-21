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

// Use separate popularity estimates for bulk prompts and verification.
// Lower expert IDs break ties in both estimates.
struct Demand {
    using Counts=std::array<int,512>;
    Counts previous{}, recent{};
    struct Swap {
        int incoming=-1, outgoing=-1;
        int victim(const Counts& slot) const {
            return incoming>=0 && slot[incoming]<0 && outgoing>=0 ? slot[outgoing] : -1;
        }
    };

    // The verification stream often visits a different set of experts.
    // Decay by 1/32 per round and cap correlated siblings at two votes.
    // A replacement needs two votes and twice the resident score.
    Swap decode(const Counts& current,const Counts& slot,bool eligible) {
        Swap pick;
        int high=0, low=INT32_MAX;
        for (int id=0;id<512;++id) {
            int value=recent[id]=recent[id]*31/32+std::min(current[id],2)*128;
            if (!eligible) continue;
            if (slot[id]<0 && value>high) { high=value; pick.incoming=id; }
            if (slot[id]>=0 && value<low) { low=value; pick.outgoing=id; }
        }
        if (pick.outgoing<0 || high<256 || high<low*2) return {};
        return pick;
    }
    static constexpr int limit=5;
    using Changes=std::array<Swap,limit>;
    static int budget(int remote,int routes) {
        // Increase the transfer budget as the Radeon workload grows.
        // Each 400 remote routes beyond one third of the total can
        // cover roughly one additional expert upload.
        return std::clamp((3*remote-routes)/1200,1,limit);
    }
    // Require high demand across two eligible prompt chunks. Pick
    // disjoint pairs, taking the strongest replacement first.
    Changes observe(const Counts& current,const Counts& slot,int budget) {
        Changes changes{};
        Counts score;
        for (int id=0;id<512;++id)
            score[id]=slot[id]<0 ? std::min(previous[id],current[id]) : std::max(previous[id],current[id]);
        previous=current;
        for (int i=0;i<std::min(budget,limit);++i) {
            int high=0, low=INT32_MAX;
            Swap pick;
            for (int id=0;id<512;++id) {
                if (slot[id]<0 && score[id]>high) { high=score[id]; pick.incoming=id; }
                if (slot[id]>=0 && score[id]<low) { low=score[id]; pick.outgoing=id; }
            }
            if (pick.outgoing<0 || high<2*std::max(1,low)) break;
            changes[i]=pick;
            score[pick.incoming]=0;
            score[pick.outgoing]=INT32_MAX;
        }
        return changes;
    }
};
void pack_ordered(const uint8_t*, uint8_t*);
void cpu_experts(const Group*, int, const float*, float*, float*, int);
struct Helper {
    virtual ~Helper() = default;
    virtual const uint8_t* map(void*, size_t) = 0;
    // Ordered routes transfer the original BF16 bits. CPU, mixed and
    // unordered HIP controls continue to pass expanded FP32 latents.
    // Optionally DMA ordered results directly into the CUDA-pinned return
    // buffer. Both devices are fenced before a later layer can reuse it.
    virtual void share_output(float*,size_t) = 0;
    virtual void start(const Group*, int, const void*, int, bool, bool) = 0;
    virtual void finish(float*) = 0;
};
// Positive BF16 encodings below 16, in increasing order.
constexpr unsigned clamp_bins=0x4180;
void build_clamp_edges(unsigned* edges);
using MakeHelper = Helper*(*)(int,const unsigned*);
}
