#include "experts.hpp"
#include "strata/s8_codec.hpp"
#include "engine.hpp"
#include <bit>
#include <cassert>
#include <stdexcept>

namespace {
void check_protocol() {
    using namespace mantic::nemo;
    const char* args[]={"nemo","--benchmark","--max-context","16","--quantize"};
    auto options=parse_options(5,args);
    assert(options.context==16 && options.quantize);
    args[3]="16rows";
    try { parse_options(5,args); assert(false); }
    catch (const std::invalid_argument&) {}

    std::string line="GEN 2\trid=a1\tseed=18446744073709551615 temperature=8e-1 "
                     "top_p=1 min_p=0 top_k=262144 think_budget=2 think_end=35 force=1,2 0,262143\r";
    assert(request_id(line)=="a1" && !request_id("GEN 2 grid=1 0,1"));
    auto r=parse_request(line,options);
    assert(r.limit==2 && r.seed==UINT64_MAX && r.sampling.temp==.8f && r.budget==2);
    assert(r.sampling.top_k==262144 && r.prompt==std::vector<int>({0,262143}));
    assert(r.forced==std::vector<int>({1,2}));
    assert(parse_request("GEN 15 1",options).limit==15);
    for (auto bad:{"GEN 1.5 1","GEN 16 1","GEN 1","GEN 1 1,","GEN 1 1,,2","GEN 1 1 2",
                   "GEN 1 2test","GEN 1 262144","GEN 1 -1","GEN 1 1 ignored=2",
                   "GEN 1 rid= 1","GEN 1 rid=a rid=b 1","GEN 1 force=1, 1","GEN 2 force=1 1",
                   "GEN 1 seed=-1 1","GEN 1 seed=18446744073709551616 1","GEN 1 think_budget=-1 1",
                   "GEN 1 top_k=3.5 1","GEN 1 top_p=0.9test 1","GEN 1 temperature=0.1junk 1",
                   "GEN 1 temperature=1e-40 1","GEN 1 temperature=inf 1","GEN 1 min_p=nan 1","GEN 1 top_p=0 1"}) {
        try { parse_request(bad,options); assert(false); }
        catch (const std::invalid_argument&) {}
    }
}

void check_codec() {
    using namespace mantic::nemo::s8codec;
    float x[256]{}, reconstructed[256];
    uint8_t bytes[262];
    encode_s8k_sb(x,bytes);
    for (auto v:bytes) assert(v==0);
    for (int i=0;i<256;++i) x[i]=(i*37%251-125)/128.f;
    fwht128_inplace(x,256);
    encode_s8k_sb(x,bytes);
    // FNV-1a of all 262 bytes from upstream nemochonk_codecs.hpp.
    uint64_t hash=14695981039346656037ull;
    for (auto b:bytes) hash=(hash^b)*1099511628211ull;
    assert(hash==0x99972e0f6f9788dbull);
    decode_s8k_sb(bytes,reconstructed);
    for (int i=0;i<256;++i) assert(std::abs(x[i]-reconstructed[i])<.02f);
}

void check_suffix() {
    using namespace mantic::nemo;
    Suffix s;
    std::vector<int> prefix{1001,1002,1003,1004,1005,1006};
    s.reset(prefix);
    assert(s.match(7).empty());
    s.append(1300);
    s.append(1400);
    s.append(4);
    for (int x:prefix) s.append(x);
    assert(s.match(7).size()==2 && s.match(7)[1]==1400);
    assert(s.match(1).size()==1 && s.match(1)[0]==1300);
    s.reset(prefix);
    assert(s.match(7).empty());
    Controller controller;
    controller.trials=10;
    controller.accepted=1;
    controller.draft_cost=25;
    for (int i=0;i<4;++i) assert(controller.plain());
    assert(!controller.plain());

    for (bool offered:{false,true}) {
        Controller choice;
        for (int i=0;i<8;++i) {
            assert(!choice.plain());
            if (offered) choice.observe(0,true);
            choice.solo_cost(true,1,25);
        }
        for (int i=0;i<4;++i) {
            assert(choice.plain());
            choice.solo_cost(false,1,14);
        }
        assert(!choice.plain());
    }
    Controller fast;
    for (int i=0;i<20;++i) {
        fast.solo_cost(true,1,10);
        assert(!fast.plain());
    }
    fast.solo_cost(true,2,60);
    assert(!fast.plain() && fast.empty_rounds==0);
}

void check_clamp_edges() {
    using namespace mantic::nemo;
    std::vector<unsigned> edges(clamp_bins);
    build_clamp_edges(edges.data());
    auto activation=[](unsigned input) {
        float y=16*std::tanh(std::bit_cast<float>(input)/16);
        auto u=std::bit_cast<unsigned>(y);
        unsigned fraction=u&0xffff, hi=u>>16;
        return hi+unsigned(fraction>32768 || (fraction==32768 && (hi&1)));
    };
    for (unsigned i=0;i<edges.size();++i) {
        assert(edges[i]>0 && (!i || edges[i]>edges[i-1]));
        assert(activation(edges[i]-1)==i);
        assert(activation(edges[i])==i+1);
    }
}

void check_prompt_cache() {
    using namespace mantic::nemo;
    std::vector<int> ids(96,1025);
    ids[93]=4;
    ids[94]=34;
    ids[95]=35;
    auto turn=prompt_block(ids,512);
    assert(turn.rows==94 && turn.sealed);
    assert(reusable_prefix(ids,turn.rows,ids)==96);
    auto follow=ids;
    follow[94]=1026;
    assert(reusable_prefix(ids,turn.rows,follow)==94);
    follow[21]=1027;
    assert(reusable_prefix(ids,turn.rows,follow)==0);
    ids[93]=8;
    assert(prompt_block(ids,512).rows==94);
    ids.resize(19);
    ids[16]=4;
    auto short_turn=prompt_block(ids,512);
    assert(short_turn.rows==19 && !short_turn.sealed);
    ids.resize(527,1025);
    assert(prompt_block(ids,512).sealed && prompt_block(ids,512).rows==512);
    assert(reusable_prefix(ids,512,std::span(ids).first(512))==0);
    assert(reusable_prefix(ids,512,std::span(ids).first(526))==512);
    assert(reusable_prefix(ids,512,std::span(ids).first(511))==0);
}

void check_admission() {
    using namespace mantic::nemo;
    SlotViews requests[4]{};
    for (auto& request:requests) for (int i=0;i<4;++i) {
        auto& v=request[i];
        v.idle=true;
        v.holds=v.conversation=32768;
        v.last_used=i;
    }
    // A cold request competes with two exact hits and one sealed prefix.
    for (int i=1;i<4;++i)
        requests[i][i-1].common=requests[i][i-1].skip=(i==3 ? 32256 : 32768);
    SlotPlan order{0,1,2,3};
    do {
        SlotViews batch[4];
        for (int i=0;i<4;++i) batch[i]=requests[order[i]];
        auto plan=reserve_slots(batch);
        for (int i=0;i<4;++i) assert(plan[i]==(order[i]+3)%4);
    } while (std::next_permutation(order.begin(),order.end()));

    for (auto& request:requests) request[2].idle=request[3].idle=false;
    assert(reserve_slots(requests)[0]==-1);
    auto plan=reserve_slots(std::span(requests).first(2));
    assert(plan[0]==1 && plan[1]==0);
    requests[0]=requests[1];
    plan=reserve_slots(std::span(requests).first(2));
    assert(plan[0]==0 && plan[1]==1);
    requests[1][1]=requests[1][0];
    plan=reserve_slots(std::span(requests).first(2));
    assert(plan[0]==0 && plan[1]==1);
    // A cold request should evict one copy before the older distinct slot.
    SlotViews cold[2]{};
    for (auto& request:cold) for (int i=0;i<3;++i) {
        request[i].idle=true;
        request[i].holds=request[i].conversation=32768;
        request[i].last_used=i;
    }
    plan=reserve_slots(cold,{0,4,2,0});
    assert(plan[0]==1 && plan[1]==0);
    assert(idle_pages(8,0,false)==0);
    assert(idle_pages(3,4097,false)==3);
    assert(idle_pages(3,4097,true)==2);
    assert(idle_pages(8,4096,false)==1);
    assert(idle_pages(64,262144,true)==64);
}

void check_history() {
    using namespace mantic::nemo;
    // Include wrap, a short final chunk, and an extension from an anchor.
    for (unsigned ring:{4608,16896}) for (unsigned start:{0,17111})
        for (unsigned n:{ring-1,ring,ring+511,ring+512,32768u,65537u}) {
            std::vector<unsigned> all(ring), kept(ring);
            for (unsigned pos=0;pos<n;) {
                unsigned end=std::min(n,pos+(pos==512 ? 173 : 512));
                for (unsigned i=pos;i<end;++i) {
                    unsigned slot=(start+i)%ring;
                    all[slot]=start+i+1;
                    if (keep_draft_chunk(n-end,ring)) kept[slot]=start+i+1;
                }
                pos=end;
            }
            assert(all==kept);
            assert(!keep_draft_chunk(ring,ring));
        }
}

void check_grouping() {
    using namespace mantic::nemo;
    Group jobs[10]{}, sorted[10]{};
    int widths[]={8,1,3,7,5,4,6,2,1,8};
    for (int i=0;i<10;++i) {
        jobs[i].count=widths[i];
        jobs[i].single=widths[i]==1;
        jobs[i].output=8*i;
        for (int j=0;j<widths[i];++j) jobs[i].slots[j]=i+10*j;
    }
    auto counts=group_by_width(jobs,10,sorted);
    int index=0;
    for (int width=1;width<=8;++width) {
        assert(counts[width]==1+(width==1 || width==8));
        for (int i=0;i<10;++i) if (widths[i]==width) {
            const auto& job=sorted[index++];
            assert(job.count==width && job.output==8*i && job.single==(width==1));
            for (int j=0;j<width;++j) assert(job.slots[j]==i+10*j);
        }
    }
    assert(index==10);
    assert(group_by_width(nullptr,0,nullptr)==Widths{});

    int mask[80], ids[80]{};
    for (int i=0;i<80;++i) mask[i]=2*i+1;
    std::vector<Group> remote;
    uint8_t mapped[1]{};
    assert(lend_groups(jobs,10,remote,mapped,ids,mask)==9);
    assert(remote.size()==1 && remote[0].w==mapped && remote[0].count==8);
    for (int j=0;j<8;++j) assert(remote[0].slots[j]==10*j);
    for (int j=0;j<80;++j) assert(mask[j]==2*j+(j%10!=0));
    for (int j=0;j<9;++j) assert(jobs[j].output==8*(j+1));
    assert(lend_groups(jobs,9,remote,mapped,ids,mask)==9);
    assert(remote.size()==1);
}

void check_expert_layout() {
    using namespace mantic::nemo;
    std::array<ExpertSlots,routed_layers> layers;
    uint8_t bytes[512][routed_layers]{};
    for (auto& pool:layers) {
        pool.slot.fill(-1);
        for (int id=0;id<512;++id) pool.order[id]=511-id;
    }
    for (int rank=0;rank<512;++rank) {
        for (int i=0;i<routed_layers;++i) {
            int m=rank_owner(rank,i);
            assert(m>=0 && m<routed_layers);
            auto& pool=layers[m];
            assert(pool.capacity()<512);
            pool.address.push_back(&bytes[rank][i]);
            int id=pool.order[pool.loaded];
            pool.slot[id]=pool.loaded++;
        }
        if (rank==175) {
            for (int m=0;m<6;++m) assert(layers[m].loaded==264);
            assert(layers[9].loaded==132 && layers[6].loaded==176);
        }
    }
    for (auto& pool:layers) assert(pool.capacity()==512);
    for (int rank=511;rank>=0;--rank) for (int i=routed_layers-1;i>=0;--i) {
        auto& pool=layers[rank_owner(rank,i)];
        auto address=pool.address.back();
        assert(address==&bytes[rank][i]);
        int id=pool.order[pool.loaded-1];
        pool.pop();
        assert(pool.slot[id]==-1 && pool.capacity()==pool.loaded);
        // A pending fill can lose its destination before the next draft.
        Demand::Swap pending{id,-1};
        pool.address.push_back(address);
        assert(pending.victim(pool.slot,pool.loaded,pool.capacity())==pool.loaded);
        pool.pop();
        assert(pending.victim(pool.slot,pool.loaded,pool.capacity())==-1);
    }
    for (auto& pool:layers) assert(!pool.loaded && !pool.capacity());
}

void check_upload_rotation() {
    using namespace mantic::nemo;
    UploadRotation rotation;
    int solo[routed_layers]{}, joint[routed_layers]{};
    for (int round=0;round<40;++round) {
        bool one=round%2;
        rotation.advance(one);
        int active=0;
        for (int m=0;m<routed_layers;++m) if (rotation.eligible(m)) {
            ++active;
            ++(one ? solo[m] : joint[m]);
        }
        assert(active<=UploadRotation::max_pending);
        assert(one ? active==2 || active==3 : active==7);
    }
    for (int i=0;i<routed_layers;++i) assert(solo[i]==2 && joint[i]==5);
}

void check_verification_split() {
    using namespace mantic::nemo;
    Group jobs[160]{};
    std::vector<Group> remote;
    uint8_t mapped[1]{};
    int ids[160]{}, mask[160];
    for (int i=0;i<160;++i) {
        jobs[i]={nullptr,1,{i},true,0};
        mask[i]=2*i+1;
    }
    // Saturated 16-row dispatch. The first 48 slots keep their IDs.
    assert(lend_verification(jobs,160,remote,mapped,ids,mask)==112);
    assert(remote.size()==48);
    for (int i=0;i<160;++i) {
        auto& g=i<48 ? remote[i] : jobs[i-48];
        assert(g.slots[0]==i && g.count==1 && g.single);
        assert(g.w==(i<48 ? mapped : nullptr));
        assert(mask[i]==2*i+(i>=48));
    }
    // A compulsory remote majority leaves all resident jobs alone.
    assert(lend_verification(jobs,10,remote,mapped,ids,mask)==10);
    remote.resize(1);
    for (int i=0;i<9;++i) jobs[i].count=2;
    jobs[3].count=1;
    assert(lend_verification(jobs,9,remote,mapped,ids,mask)==8);
    assert(remote.size()==2 && remote[1].slots[0]==51 && mask[51]==102);
    for (int i=0;i<8;++i) assert(jobs[i].count==2 && jobs[i].slots[0]==48+i+(i>=3));
    assert(lend_verification(jobs,8,remote,mapped,ids,mask)==8);
}

void check_demand() {
    using namespace mantic::nemo;
    Demand demand;
    Demand::Counts slots, loads{};
    slots.fill(-1);
    slots[1]=0;
    slots[3]=1;
    loads[1]=3;
    loads[3]=1;
    loads[5]=12;
    assert(demand.observe(loads,slots,1)[0].incoming==-1);
    loads[5]=0;
    loads[7]=3;
    assert(demand.observe(loads,slots,1)[0].incoming==-1);
    loads[9]=loads[7];
    auto change=demand.observe(loads,slots,1)[0];
    assert(change.incoming==7 && change.outgoing==3);
    loads[3]=2;
    assert(demand.observe(loads,slots,1)[0].incoming==-1);
    slots.fill(-1);
    assert(demand.observe(loads,slots,1)[0].incoming==-1);
    loads[1]=0;
    auto fill=demand.observe(loads,slots,3,1);
    assert(fill[0].incoming==7 && fill[0].outgoing<0 && fill[1].incoming<0);
    assert(fill[0].victim(slots,0,1)==0 && fill[0].victim(slots,0,0)<0);
    slots[7]=0;
    assert(fill[0].victim(slots,1,2)<0);
    auto next=demand.decode(loads,slots,true,true);
    assert(next.incoming==3 && next.victim(slots,1,2)==1);
    slots.fill(0);
    assert(demand.observe(loads,slots,1)[0].incoming==-1);
}

void check_replacements() {
    using namespace mantic::nemo;
    Demand demand;
    Demand::Counts slots, loads{};
    slots.fill(-1);
    slots[0]=2;
    slots[1]=0;
    slots[2]=1;
    loads[1]=1;
    loads[2]=5;
    loads[3]=11;
    loads[4]=4;
    loads[5]=12;
    assert(Demand::budget(0,5120)==1);
    assert(Demand::budget(3200,4800)==4);
    assert(Demand::budget(5120,5120)==Demand::limit);
    assert(demand.observe(loads,slots,5)[0].incoming==-1);
    loads[5]=3;
    auto picks=demand.observe(loads,slots,5);
    assert(picks[0].incoming==3 && picks[0].victim(slots)==2);
    assert(picks[1].incoming==4 && picks[1].victim(slots)==0);
    assert(picks[2].victim(slots)==-1);
    assert(demand.observe(loads,slots,1)[1].incoming==-1);

    // Score capped sibling routes even outside this layer's upload turn.
    loads={};
    loads[8]=10;
    assert(demand.decode(loads,slots,false).incoming==-1);
    assert(demand.recent[8]==256);
    loads[8]=1;
    auto swap=demand.decode(loads,slots,true);
    assert(swap.incoming==8 && swap.outgoing==0 && swap.victim(slots)==2);
    assert(demand.recent[8]==376);
    // A resize can evict the planned victim or refill the incoming expert.
    slots[0]=-1;
    assert(swap.victim(slots)==-1);
    slots[0]=2;
    slots[8]=3;
    assert(swap.victim(slots)==-1);
    slots.fill(-1);
    assert(demand.decode(loads,slots,true).incoming==-1);
    for (int i=0;i<256;++i) demand.decode({},slots,false);
    assert(demand.recent[8]==0);
    auto fill=demand.decode(loads,slots,true,true);
    assert(fill.incoming==8 && fill.victim(slots,0,1)==0);
    assert(fill.victim(slots,1,1)==-1 && fill.victim(slots,0,0)==-1);
    slots[8]=0;
    assert(fill.victim(slots,1,2)==-1);
    slots.fill(-1);
    loads[9]=3;
    demand.observe(loads,slots,3,2);
    auto warm=demand.observe(loads,slots,3,2);
    assert(warm[0].incoming==9 && warm[1].incoming==8 && warm[2].incoming==-1);
    assert(warm[0].victim(slots,0,2)==0 && warm[1].victim(slots,1,2)==1);
}

void check_scheduler() {
    using namespace mantic::nemo;
    Controller a,b,c,d;
    Controller* models[]={&a,&b,&c,&d};
    int limits[]={7,7,7,7};
    for (int n=2;n<=4;++n) for (int budget=8;budget<=16;++budget) {
        auto plan=depths(models,limits,n,budget);
        int rows=n;
        for (int i=0;i<n;++i) {
            assert(plan[i]>=1 && plan[i]<=limits[i]);
            rows+=plan[i];
            assert(std::abs(plan[i]-plan[0])<=1);
        }
        assert(rows<=budget);
    }
    // Starving one history of proposals must never turn drafting off.
    for (int i=0;i<32;++i) a.observe(0,true);
    b.observe(5,false);
    limits[2]=1;
    auto plan=depths(models,limits,4,12);
    assert(plan[0]==1 && plan[1]>1 && plan[2]==1);
    Cadence schedule;
    assert(schedule.time_layers(0,0,512));
    assert(!schedule.time_layers(0,12,512));
    schedule.observe(39,512,30);
    assert(!schedule.time_layers(0,0,384));
    assert(schedule.time_layers(0,0,64));
    assert(schedule.time_layers(2,12,512));
    assert(schedule.budget(2,131072,false)==8);
    assert(schedule.budget(2,262140,false)==12);
    assert(schedule.budget(3,65536,false)==8);
    assert(schedule.budget(4,131072,false)==12);
    schedule.decode_ms[3]=90;
    assert(schedule.budget(3,261120,true)==6);
    assert(schedule.budget(3,261120,false)==12);
    auto short_plan=depths(models,limits,3,6);
    assert(short_plan[0]==1 && short_plan[1]==1 && short_plan[2]==1);
    assert(!schedule.yield(0,3,512,200,65));
    for (int i=0;i<32;++i) schedule.observe(3,64,5);
    assert(schedule.yield(2,3,512,35,65));
    assert(!schedule.yield(2,3,64,35,65));
    schedule.observe(4,384,12);
    assert(schedule.estimate(4,512)==16);
    assert(!schedule.yield(2,4,384,33,65));
    assert(schedule.yield(2,4,384,34,65));
    assert(schedule.yield(2,4,384,10,20));
    schedule.observe(3,512,49);
    assert(schedule.yield(2,3,512,49,65));
    schedule.decode_ms[2]=100;
    assert(schedule.yield(2,3,64,35,65));
    int left[]={4096,24,0,45};
    double cost[]={-1,12,-1,50};
    assert(schedule.next(left,cost,45)==1);
    assert(schedule.next(left,cost,45)==0);
    assert(schedule.next(left,cost,45)==1);
    assert(schedule.next(left,cost,10)==3);
    assert(schedule.next(left,cost,45)==1);
    assert(schedule.next(left,cost,45)==0);
    assert(schedule.next({}, {},45)==-1);
    // Expediting a final small block can finish a short answer before
    // another cached continuation reaches its first decode round.
    schedule.cursor=0;
    left[0]=110;
    assert(schedule.next(left,cost,45)==0);
    assert(schedule.next(left,cost,45)==1);
    assert(schedule.bucket(1)==0 && schedule.bucket(1024)==10);
}

void check_repack() {
    using namespace mantic::nemo;
    constexpr size_t blocks = matrix_bytes / 17;
    std::vector<uint8_t> original(matrix_bytes), packed(matrix_bytes);
    std::mt19937 rng(44);
    for (auto& byte : original) byte = uint8_t(rng());
    pack_ordered(original.data(), packed.data());
    for (size_t block = 0; block < blocks; ++block) {
        const auto* src = original.data() + block * 17;
        assert(packed[blocks * 16 + block] == src[0]);
        // Decode the four values consumed by each lane in the GPU loop.
        // GGUF keeps columns 0..15 in the low nibbles and 16..31 in the high.
        for (size_t lane = 0; lane < 8; ++lane) {
            size_t offset = (block / 8 * 8 + lane) * 16 + (block % 8) * 2;
            assert(packed[offset] == src[1 + lane]);
            assert(packed[offset + 1] == src[9 + lane]);
        }
    }
}

void check_candidates() {
    using namespace strata::nemochonk;
    std::mt19937 rng(31);
    for (int n:{17,8192,8193,32768}) {
        std::vector<float> logits(n);
        std::vector<std::pair<float,int>> reference, actual;
        for (int i=0;i<n;++i) {
            logits[i]=i%3 ? float(int(rng()%151)-75)/32 : (i%2 ? -0.f : 0.f);
            reference.emplace_back(logits[i],i);
        }
        std::stable_sort(reference.begin(),reference.end(),[](auto a,auto b){return a.first>b.first;});
        for (int k:{0,1,7,128,n}) {
            auto peak=nc_sample_candidates(logits.data(),n,{1,1,0,k},actual);
            assert(peak==reference.front().first);
            assert(actual.size()==size_t(k ? std::min(n,k) : n));
            assert(std::equal(actual.begin(),actual.end(),reference.begin()));
        }
        for (float bad:{NAN,INFINITY,-INFINITY}) {
            logits.back()=bad;
            bool failed=false;
            try { nc_sample_candidates(logits.data(),n,{1,1,.005f,0},actual); }
            catch (const std::runtime_error&) { failed=true; }
            assert(failed);
        }
    }
}

void check_sampling() {
    using namespace strata::nemochonk;
    std::vector<float> logits(262144, -100.f);
    logits[65536] = logits[262143] = 4;
    logits[0] = 3;
    NcSamplingParams sample{1,1,.005f,0};
    float edge=nc_min_cutoff(4,sample);
    for (int k:{0,64,65,262144}) {
        sample.top_k=k;
        assert(nc_shortlist_complete(sample,4,std::nextafter(edge,-INFINITY)));
        assert(nc_shortlist_complete(sample,4,edge)==(k==64));
        assert(nc_shortlist_complete(sample,4,4)==(k==64));
    }
    assert(!nc_shortlist_complete({1,1,0,0},4,-100));
    NcSamplingDist dist;
    nc_sampling_dist(logits.data(), logits.size(), {1, 1, .01f, 0}, dist);
    assert(dist.ids == std::vector<int>({65536, 262143, 0}));
    const double peak = 1.0 / (2 + std::exp(-1.0));
    assert(std::abs(dist.total - 1) < 1e-12);
    assert(std::abs(dist.w[0] - peak) < 1e-12 && dist.w[1] == dist.w[0]);
    assert(std::abs(dist.w[2] - peak * std::exp(-1.0)) < 1e-12);
    nc_sampling_dist(logits.data(), logits.size(), {1, .75f, 0, 3}, dist);
    assert(dist.ids == std::vector<int>({65536, 262143}));
    assert(std::abs(dist.total - 2 * peak) < 1e-12);
    nc_sampling_dist(logits.data(), logits.size(), {1, 1, 0, 1}, dist);
    assert(dist.ids == std::vector<int>({65536}));
    std::mt19937_64 rng(77), untouched = rng;
    assert(nc_sample_logits(logits.data(), logits.size(), {0, 1, 0, 0}, rng) == 65536);
    assert(rng == untouched);

    // Disabling min-p admits all finite scores, even below -1e30.
    float tied[2]={-2e30f,-2e30f};
    nc_sampling_dist(tied,2,{1,1,0,0},dist);
    assert(!dist.greedy && dist.ids.size()==2 && dist.w[0]==.5 && dist.w[1]==.5);
    for (float bad:{NAN,INFINITY,-INFINITY}) {
        tied[1]=bad;
        try { nc_sample_logits(tied,2,{0,1,0,0},rng); assert(false); }
        catch (const std::runtime_error&) {}
    }
    assert(rng==untouched);
}
}

void check_shards();

int main() {
    check_protocol();
    check_shards();
    check_codec();
    check_suffix();
    check_clamp_edges();
    check_prompt_cache();
    check_admission();
    check_history();
    check_candidates();
    check_scheduler();
    check_grouping();
    check_expert_layout();
    check_upload_rotation();
    check_verification_split();
    check_demand();
    check_replacements();
    check_repack();
    check_sampling();
}
