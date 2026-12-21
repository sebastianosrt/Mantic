// Explicit GPU qualification only. Run with serving stopped under the shared lock.
#include "runtime.cuh"
#include <limits>

namespace mantic::nemo {
void check_greedy(Arena& arena) {
    std::vector<float> logits(W*V,-3.f);
    for (int r=0;r<W;++r) {
        logits[r*V+V-1]=logits[r*V+r+17]=4;
    }
    logits[5*V+500]=NAN;
    logits[6*V+V-1]=-INFINITY;
    logits[7*V]=INFINITY;
    auto device=arena.upload(logits.data(),logits.size());
    auto ids=arena.device<int>(W*nc_argmax_stride);
    auto values=arena.device<float>(W*nc_argmax_stride);
    for (int count:{1,3,8,12,W}) {
        nc_argmax_f32(device,count,V,ids,values,nullptr);
        int result[W];
        check(cudaMemcpy(result,ids,count*sizeof(int),cudaMemcpyDeviceToHost));
        for (int r=0;r<count;++r)
            require(result[r]==(r>=5 && r<=7 ? -1 : r+17),"greedy reduction failed");
    }
}

void check_selector(Arena& arena) {
    constexpr int batch=4, depth=3, rows=batch*depth;
    Draft d{};
    auto zeros=arena.device<BF>(32*256);
    check(cudaMemset(zeros,0,32*256*sizeof(BF)));
    d.predecessor=d.successor=d.hid=zeros;
    d.plan=arena.device<Proposal>(batch);
    d.values=arena.device<float>(rows*32);
    d.ids=arena.device<unsigned>(rows*32);
    for (bool tree:{false,true}) for (int bad:{0,1}) for (bool sentinel:{false,true}) {
        DraftInput inputs[batch]{};
        Proposal out[batch]{};
        for (int j=0;j<batch;++j) inputs[j]={j,j+1,0,depth,tree};
        float scores[rows*32]{};
        unsigned ids[rows*32]{};
        for (int i=0;i<rows*32;++i) ids[i]=i%32;
        // The second session alone has a poisoned root or successor row.
        int offset=(depth+bad)*32;
        if (sentinel) std::fill_n(ids+offset,32,std::numeric_limits<unsigned>::max());
        else scores[offset+31]=NAN;
        check(cudaMemcpy(d.ids,ids,sizeof(ids),cudaMemcpyHostToDevice));
        check(cudaMemcpy(d.values,scores,sizeof(scores),cudaMemcpyHostToDevice));
        d.select(inputs,batch,out);
        for (int j=0;j<batch;++j) {
            require(out[j].size==(j==1 ? 1 : depth+1),"incorrect fallback session");
            require(out[j].ids[0]==j+1 && out[j].parent[0]==-1 &&
                    out[j].paths[0].size==1 && out[j].paths[0].rows[0]==0,"invalid root");
            if (j==1) continue;
            for (int k=1;k<=depth;++k) {
                require(out[j].parent[k]==(tree ? 0 : k-1),"unexpected parent");
                require(out[j].ids[k]==(tree ? k-1 : 0),"unexpected proposal token");
            }
        }
    }
}
}

int main(int argc, char** argv) {
    using namespace mantic::nemo;
    bool caught=false;
    try {
        nc_check_cublas(CUBLAS_STATUS_EXECUTION_FAILED,"test GEMM",12,34,56);
    } catch (const std::runtime_error& e) {
        caught=std::string(e.what()).find("test GEMM failed with cuBLAS status ")==0 &&
               std::string(e.what()).find("M=12, N=34, K=56")!=std::string::npos;
    }
    require(caught,"missing cuBLAS failure");
    if (argc==2 && std::string(argv[1])=="--host-only") return 0;
    require(argc==1,"unexpected arguments");
    Arena arena;
    check_greedy(arena);
    check_selector(arena);
}
