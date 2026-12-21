#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mantic::nemo {
constexpr size_t matrix_bytes = 768*4096 / 32 * 17;
constexpr size_t expert_bytes = 2*matrix_bytes;
constexpr int group_size = 8;
constexpr int routed_layers=28, priority_layers=6;

// Each allocation still holds 28 experts. Redirect one slot in four from
// each of twelve late layers to the six layers with the most exposed HIP
// work. Above half capacity, pay those slots back in reverse proportion
// so a full 512 ranks stores exactly 512 different experts per layer.
constexpr int rank_owner(int rank,int cell) {
    constexpr int donors[]={9,11,13,15,17,19,20,21,22,23,24,25};
    if (rank<256 && rank%4==3) {
        for (int j=0;j<2*priority_layers;++j)
            if (donors[j]==cell) return j%priority_layers;
    }
    if (rank>=256 && rank%2==1 && cell<priority_layers)
        return donors[cell+priority_layers*((rank/2)%2)];
    return cell;
}

struct ExpertSlots {
    // The loaded prefix of order maps one-to-one to physical addresses.
    // Reclaimed space can return empty and fill asynchronously on demand.
    std::array<int,512> slot{}, order{};
    std::vector<uint8_t*> address;
    int loaded=0;

    int capacity() const { return int(address.size()); }
    void pop() {
        if (loaded==capacity()) slot[order[--loaded]]=-1;
        address.pop_back();
    }
};

// The current round stages work for the next draft. Separate cursors
// keep alternating solo and joint traffic from starving a set of layers.
struct UploadRotation {
    static constexpr int joint=4, solo=10, max_pending=(routed_layers+joint-1)/joint;
    int solo_phase=0, joint_phase=0;
    int period=joint, phase=0;
    void advance(bool one) {
        period=one ? solo : joint;
        int& cursor=one ? solo_phase : joint_phase;
        cursor=(cursor+1)%period;
        phase=cursor;
    }
    bool eligible(int layer) const { return layer%period==phase; }
};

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

// A full group reuses its weight loads. A partial group still has to
// read an entire expert. Leave space on the Radeon for compulsory misses
// and the transfer back to CUDA, then move only whole local groups.
inline int lend_groups(Group* local,int count,std::vector<Group>& remote,
                       const uint8_t* mapped,const int* ids,int* mask) {
    int cost=0, busy=0;
    for (int i=0;i<count;++i) cost+=local[i].count+2;
    for (auto& g:remote) busy+=g.count+2;
    // On the 3090 and 8060S a route costs about 3x as much remotely.
    // Moving one group closes the gap by its cost on both devices.
    constexpr int ratio=3;
    int spare=(cost-ratio*busy)/((1+ratio)*(group_size+2));
    if (spare<=0) return count;
    int kept=0;
    for (int i=0;i<count;++i) {
        auto& g=local[i];
        if (spare && g.count==group_size) {
            remote.push_back(g);
            remote.back().w=mapped+ids[g.slots[0]]*expert_bytes;
            for (int r:g.slots) mask[r]&=~1;
            --spare;
        } else {
            if (i!=kept) std::memcpy(local+kept,&g,sizeof(g));
            ++kept;
        }
    }
    return kept;
}

// A resident expert may run on either device. During verification lend
// only independent one-route jobs, up to 30% of total groups including
// compulsory misses. Keep the original route number for the final sum.
inline int lend_verification(Group* local,int count,std::vector<Group>& remote,
                             const uint8_t* mapped,const int* ids,int* mask) {
    int spare=(count+int(remote.size()))*3/10-int(remote.size());
    if (spare<=0) return count;
    int kept=0;
    for (int i=0;i<count;++i) {
        auto& g=local[i];
        if (spare && g.count==1) {
            int r=g.slots[0];
            remote.push_back({mapped+ids[r]*expert_bytes,1,{r},true,0});
            mask[r]&=~1;
            --spare;
        } else {
            if (i!=kept) std::memcpy(local+kept,&g,sizeof(g));
            ++kept;
        }
    }
    return kept;
}

// Use separate popularity estimates for bulk prompts and verification.
// Lower expert IDs break ties in both estimates.
struct Demand {
    using Counts=std::array<int,512>;
    Counts previous{}, recent{};
    struct Swap {
        int incoming=-1, outgoing=-1;
        int victim(const Counts& slot,int used=0,int capacity=0) const {
            if (incoming<0 || slot[incoming]>=0) return -1;
            if (outgoing<0) return used<capacity ? used : -1;
            return slot[outgoing];
        }
    };

    // The verification stream often visits a different set of experts.
    // Decay by 1/32 per round and cap correlated siblings at two votes.
    // A replacement needs two votes and twice the resident score.
    Swap decode(const Counts& current,const Counts& slot,bool eligible,bool room=false) {
        Swap pick;
        int high=0, low=INT32_MAX;
        for (int id=0;id<512;++id) {
            int value=recent[id]=recent[id]*31/32+std::min(current[id],2)*128;
            if (!eligible) continue;
            if (slot[id]<0 && value>high) { high=value; pick.incoming=id; }
            if (slot[id]>=0 && value<low) { low=value; pick.outgoing=id; }
        }
        if (room && high>=128) return {pick.incoming,-1};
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
    Changes observe(const Counts& current,const Counts& slot,int budget,int room=0) {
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
            if (i<room && high>0) pick.outgoing=-1;
            else if (pick.outgoing<0 || high<2*std::max(1,low)) break;
            changes[i]=pick;
            score[pick.incoming]=0;
            if (pick.outgoing>=0) score[pick.outgoing]=INT32_MAX;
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
