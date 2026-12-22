// Explicit GPU qualification only. Run with serving stopped under the shared lock.
#include "runtime.cuh"
#include "expert_kernel.cuh"
#include "topk.cuh"
#include "index.cuh"
#include "s8.cuh"
#include "strata/mtp.cuh"
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <numeric>
#include <random>
#include <limits>

namespace mantic::nemo {
__global__ void compare_nibbles(int* errors) {
    unsigned w=blockIdx.x*256+threadIdx.x;
    float4 v=unpack_mx(w);
    if (__float_as_uint(v.x)!=__float_as_uint(elem(w)) ||
        __float_as_uint(v.y)!=__float_as_uint(elem(w>>8)) ||
        __float_as_uint(v.z)!=__float_as_uint(elem(w>>4)) ||
        __float_as_uint(v.w)!=__float_as_uint(elem(w>>12))) atomicAdd(errors,1);
}
void check_mx(Arena& arena) {
    int errors=0;
    auto d=arena.upload(&errors,1);
    compare_nibbles<<<256,256>>>(d);
    check(cudaMemcpy(&errors,d,sizeof(errors),cudaMemcpyDeviceToHost));
    require(!errors,"MXFP4 unpack differs from scalar layout");
}

// Compare the grouped prompt dispatch with one output row per lane
// group. Include unused routes to catch writes outside a group's slots.
template<int width>
void check_grouped_mx(Arena& arena) {
    std::mt19937 rng(193);
    std::vector<uint8_t> weights(expert_bytes);
    for (size_t i=0;i<weights.size();++i)
        weights[i]=i%matrix_bytes<L*I/2 ? rng()%256 : 116+rng()%10;
    unsigned edges[clamp_bins];
    build_clamp_edges(edges);
    check(cudaMemcpyToSymbol(clamp_edges,edges,sizeof(edges)));
    constexpr int routes=group_size*K;
    Group job{arena.upload(weights.data(),weights.size()),width,{70,11,45,33,26,6,52,68},false,0};
    auto jobs=arena.upload(&job,1);
    std::vector<uint16_t> latent(group_size*L);
    for (auto& x:latent) {
        float v=float(int(rng()%2049)-1024)/512;
        unsigned bits;
        memcpy(&bits,&v,sizeof(bits));
        x=bits>>16;
    }
    auto x=arena.upload(latent.data(),latent.size());
    auto tile=arena.device<float>(latent.size()/2);
    auto hidden=arena.device<float>(routes*I/2);
    auto output=arena.device<float>(routes*L);
    auto run=[&](bool reference) {
        check(cudaMemset(hidden,0xff,routes*I*2));
        check(cudaMemset(output,0xff,routes*L*4));
        if (reference) {
            tile_latent<<<group_size,192>>>(x,reinterpret_cast<ushort4*>(tile));
            mx_rows<false,width,true><<<256,128>>>(jobs,tile,hidden);
            mx_rows<true,width,true><<<48,128>>>(jobs,hidden,output);
        } else {
            Widths counts{};
            counts[width]=1;
            launch_grouped(jobs,counts.data(),x,tile,group_size,hidden,output,cudaStream_t{});
        }
        std::vector<uint8_t> bytes(routes*(I*2+L*4));
        check(cudaMemcpy(bytes.data(),hidden,routes*I*2,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(bytes.data()+routes*I*2,output,routes*L*4,cudaMemcpyDeviceToHost));
        return bytes;
    };
    require(run(true)==run(false),"grouped MXFP4 activation or output drift");
}

// Compare the actual HIP helper with CUDA, including packed result offsets
// after sorting mixed widths and nonconsecutive verification routes.
void check_hip(Arena& arena) {
    auto so=std::filesystem::canonical("/proc/self/exe").parent_path()/"libmantic_nemo_hip.so";
    void* lib=dlopen(so.c_str(),RTLD_LOCAL|RTLD_NOW);
    if (!lib) throw std::runtime_error(dlerror());
    auto make=reinterpret_cast<MakeHelper>(dlsym(lib,"nemo_helper_v5"));
    require(make,"missing Radeon helper");
    constexpr int chunk=129, capacity=chunk*K;
    std::mt19937 rng(347);
    unsigned edges[clamp_bins];
    build_clamp_edges(edges);
    check(cudaMemcpyToSymbol(clamp_edges,edges,sizeof(edges)));
    std::vector<uint8_t> weights(2*expert_bytes);
    for (size_t i=0;i<weights.size();++i)
        weights[i]=i%matrix_bytes<L*I/2 ? rng()%256 : 116+rng()%10;
    auto local=arena.upload(weights.data(),weights.size());
    std::unique_ptr<Helper> helper(make(chunk,edges));
    auto remote=helper->map(weights.data(),weights.size());
    std::vector<BF> latent(chunk*L);
    for (auto& x:latent) x=BF(float(int(rng()%2049)-1024)/512);
    // CUDA receives expanded values, HIP receives their original BF16 bits.
    std::vector<float> expanded(latent.begin(),latent.end());
    auto x=arena.upload(expanded.data(),expanded.size());
    auto tile=arena.device<float>(chunk*L/2);
    auto hidden=arena.device<float>(capacity*I/2);
    auto output=arena.device<float>(capacity*L);
    auto packed=arena.host<float>(capacity*L);
    std::vector<float> expected(capacity*L);
    for (bool direct:{false,true}) {
        if (direct) helper->share_output(packed,capacity*L*sizeof(float));
        for (int rows:{16,chunk}) {
            std::vector<int> routes(rows*K);
            std::iota(routes.begin(),routes.end(),0);
            std::shuffle(routes.begin(),routes.end(),rng);
            std::vector<Group> groups;
            for (int r=0;r<rows*K;) {
                Group g{};
                g.w=remote+(groups.size()%2)*expert_bytes;
                g.output=r;
                g.count=std::min<int>(1+groups.size()%group_size,rows*K-r);
                std::copy_n(routes.data()+r,g.count,g.slots);
                groups.push_back(g);
                r+=g.count;
            }
            bool verify=rows==16;
            std::fill_n(packed,rows*K*L,NAN);
            helper->start(groups.data(),groups.size(),latent.data(),rows,true,verify);
            helper->finish(packed);
            for (size_t i=0;i<groups.size();++i) groups[i].w=local+(i%2)*expert_bytes;
            std::vector<Group> sorted(groups.size());
            auto counts=group_by_width(groups.data(),groups.size(),sorted.data());
            auto jobs=arena.upload(sorted.data(),sorted.size());
            if (verify) launch_grouped<true>(jobs,counts.data(),x,tile,rows,hidden,output,cudaStream_t{});
            else launch_grouped(jobs,counts.data(),x,tile,rows,hidden,output,cudaStream_t{});
            check(cudaMemcpy(expected.data(),output,rows*K*L*sizeof(float),cudaMemcpyDeviceToHost));
            for (int r=0;r<rows*K;++r)
                require(!memcmp(packed+r*L,expected.data()+routes[r]*L,L*sizeof(float)),
                        "HIP and CUDA expert outputs differ at packed route "+std::to_string(r));
        }
    }
    helper.reset();
    dlclose(lib);
}

void check_prompt_index(Arena& arena) {
    constexpr int k=index::width, rows=6;
    auto scores=arena.device<float>(rows*index::max_keys);
    auto dst=arena.device<int>(rows*k);
    std::mt19937 rng(1109);
    for (int stride:{2051,4096,32769,262144}) {
        std::vector<float> x(stride*rows);
        for (int i=0;i<rows;++i) for (int j=0;j<stride;++j) {
            float v=i==0 ? 1.f : i==1 ? (j%3 ? 0.f : -0.f) :
                    i==2 ? float(rng()%5) : i==3 ? 1.f+(rng()%100)*1.e-6f :
                    float(int(rng()%2000000)-1000000);
            x[i*stride+j]=v;
        }
        check(cudaMemcpy(scores,x.data(),x.size()*4,cudaMemcpyHostToDevice));
        index::prompt_select<<<rows,256>>>(scores,stride,stride-rows,dst);
        int indices[rows*k];
        check(cudaMemcpy(indices,dst,sizeof(indices),cudaMemcpyDeviceToHost));
        for (int r=0;r<rows;++r) {
            int n=stride-rows+r+1;
            std::vector<int> order(n);
            std::iota(order.begin(),order.end(),0);
            auto key=[&](int i) {
                unsigned v;
                memcpy(&v,&x[stride*r+i],4);
                return v>>31 ? ~v : v^0x80000000u;
            };
            std::partial_sort(order.begin(),order.begin()+std::min(n,k),order.end(),
                              [&](int a,int b) { return key(a)==key(b) ? a<b : key(a)>key(b); });
            order.resize(std::min(n,k));
            std::sort(order.begin(),order.end());
            order.resize(k,-1);
            require(std::equal(order.begin(),order.end(),indices+r*k),"sparse prompt index differs");
        }
    }
}

void check_shortlist(Arena& arena) {
    std::vector<float> logits(W*V);
    std::mt19937 rng(44);
    for (auto& f:logits) f=int(rng()%2048)-1024;
    for (int j=0;j<V;++j) logits[j]=j%2 ? -0.f : 0.f;
    logits[2*V+1]=-INFINITY;
    logits[4*V-1]=NAN;
    TopK t;
    t.init(arena);
    t.select(arena.upload(logits.data(),logits.size()),W,nullptr);
    check(cudaDeviceSynchronize());
    for (int r=0;r<W;++r) {
        auto list=t.host+r*64;
        if (r==2 || r==3) {
            require(list[0].id<0,"missed invalid score");
            continue;
        }
        auto x=logits.data()+V*r;
        std::vector<int> ids(V);
        std::iota(ids.begin(),ids.end(),0);
        std::partial_sort(ids.begin(),ids.begin()+64,ids.end(),[&](int a,int b) {
            return x[a]==x[b] ? a<b : x[a]>x[b];
        });
        for (int j=0;j<64;++j)
            require(list[j].id==ids[j] && list[j].value==x[ids[j]],"GPU top-k mismatch");
    }
}

void check_proxy(Arena& arena) {
    using namespace mtp;
    std::vector<BF> weights(4*H,BF(0.f));
    std::vector<float> input(H);
    MtpLmHeadView head{};
    head.bf=arena.upload(weights.data(),weights.size());
    int rows[]={0,1,2,3}, empty[]={-1,-1,-1,-1};
    float values[]={0,0,0,0};
    auto ids=arena.upload(rows,4);
    auto scores=arena.upload(values,4);
    auto out=arena.device<MtpProxyResult>(1);
    auto run=[&](const int* candidates,float z) {
        auto x=arena.upload(input.data(),H);
        auto list=arena.upload(candidates,4);
        auto sum=arena.upload(&z,1);
        k_mtp_proxy_rescore<<<1,512>>>(x,head,ids,scores,sum,scores,list,1,out);
        MtpProxyResult result;
        check(cudaMemcpy(&result,out,sizeof(result),cudaMemcpyDeviceToHost));
        return result;
    };
    auto valid=run(rows,4);
    require(valid.tok==0 && valid.prob==.25f,"DMTP changed a valid zero-token proposal");
    auto rejected=[](MtpProxyResult r) { return r.tok<0 && r.prob==0; };
    require(rejected(run(empty,0)),"DMTP accepted an empty candidate set");
    require(rejected(run(rows,NAN)),"DMTP accepted a nonfinite proxy sum");
    input[0]=NAN;
    require(rejected(run(rows,4)),"DMTP accepted nonfinite exact scores");
}

void check_s8(Arena& arena) {
    S8 s8;
    s8.init(arena,65);
    for (int k:{1536,3072,4096,12288}) {
        constexpr int n=132;
        std::vector<BF> matrix(n*k), data(65*k);
        std::mt19937 rng(2);
        for (auto& value:matrix) value=float(int(rng()%31)-15)/64;
        for (int i=0;i<k;++i) data[i]=float(int(rng()%31)-15)/64;
        for (int i=k;i<65*k;++i) data[i]=data[i%k];
        Matrix w{nullptr,arena.device<int8_t>(n*k),arena.device<float>(n*k/64)};
        encode_s8(w,matrix.data(),matrix.size(),0);
        auto x=arena.upload(data.data(),data.size());
        auto y=arena.device<BF>(65*n);
        BF ref[n], result[65*n];
        for (int m:{1,2,3,4,5,6,7,8,9,65}) {
            s8.linear(x,w,y,m,n,k,nullptr);
            check(cudaMemcpy(result,y,m*n*sizeof(BF),cudaMemcpyDeviceToHost));
            if (m==1) memcpy(ref,result,n*sizeof(BF));
            if (m<=8) for (int r=0;r<m;++r)
                require(!memcmp(ref,result+r*n,n*sizeof(BF)),"S8_K row drift");
            for (int j=0;j<n;++j) {
                float dot=0;
                for (int i=0;i<k;++i) dot+=float(matrix[j*k+i])*float(data[i]);
                for (int r=0;r<m;++r)
                    require(std::abs(dot-float(result[r*n+j]))<.12f,"S8_K dot product mismatch");
            }
        }

        // Float outputs use the narrow DP4A kernels even above eight rows.
        // Distinct inputs catch an incorrect offset in either plane or scale.
        constexpr int rows=17;
        for (int i=0;i<rows*k;++i) data[i]=float(int(rng()%31)-15)/64;
        check(cudaMemcpy(x,data.data(),rows*k*sizeof(BF),cudaMemcpyHostToDevice));
        auto out=arena.device<float>(rows*n);
        float plain[rows*n], batch[rows*n];
        for (int r=0;r<rows;++r) s8.linear(x+r*k,w,out+r*n,1,n,k,nullptr);
        check(cudaMemcpy(plain,out,sizeof(plain),cudaMemcpyDeviceToHost));
        check(cudaMemset(out,0xff,sizeof(batch)));
        s8.linear(x,w,out,rows,n,k,nullptr);
        check(cudaMemcpy(batch,out,sizeof(batch),cudaMemcpyDeviceToHost));
        require(!memcmp(plain,batch,sizeof(batch)),"S8_K float batch differs from single rows");
    }
}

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
        check(cudaMemset(d.plan,0xa5,batch*sizeof(Proposal)));
        d.select(inputs,batch,out);
        for (int j=0;j<batch;++j) {
            require(out[j].size==(j==1 ? 1 : depth+1),"incorrect fallback session");
            require(out[j].ids[0]==j+1 && out[j].parent[0]==-1 &&
                    out[j].paths[0].size==1 && out[j].paths[0].rows[0]==0,"invalid root");
            if (j==1) continue;
            for (int k=0;k<W;++k) {
                const auto& path=out[j].paths[k];
                require(path.size==(k>depth ? 0 : tree && k ? 2 : k+1),"invalid selector path length");
                for (int i=path.size;i<W;++i)
                    require(!path.rows[i],"selector retained an earlier path");
                require(!out[j].position[k],"selector retained an earlier position");
            }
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
    bool hip=argc==2 && std::string(argv[1])=="--compare-hip";
    require(argc==1 || hip,"unexpected arguments");
    Arena arena;
    check_mx(arena);
    check_grouped_mx<2>(arena);
    check_grouped_mx<3>(arena);
    check_grouped_mx<group_size>(arena);
    if (hip) check_hip(arena);
    check_greedy(arena);
    check_prompt_index(arena);
    check_shortlist(arena);
    check_s8(arena);
    check_proxy(arena);
    check_selector(arena);
}
