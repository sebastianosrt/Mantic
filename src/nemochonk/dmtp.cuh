#pragma once
#include "s8.cuh"
#include <memory>

namespace mantic::nemo {
// The ring is part of the slot's checkpoint. Leave a guard for speculative
// writes so a rejected chain never destroys a still-visible context cell.
struct MtpState {
    static constexpr int ring=8192;
    BF last[H];
    int8_t keys[ring*256], values[ring*256];
    float ks[ring], vs[ring];
};
struct Dmtp {
    virtual ~Dmtp()=default;
    virtual MtpState* state(int slot)=0;
    virtual void absorb(int slot,int start,const int* ids,const BF* hidden,int rows,bool anchored=false)=0;
    virtual void propose(const DraftInput* inputs,int count,Proposal* results)=0;
};
std::unique_ptr<Dmtp> load_dmtp(Arena&,const std::string&,cudaStream_t,cublasHandle_t,
                                const BF*,Matrix,int,int,bool);
}
