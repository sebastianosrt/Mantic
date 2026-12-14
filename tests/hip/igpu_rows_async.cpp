// C ABI lifecycle and compact-input parity. Build with -pthread -ldl, as the parity test.
// Error injection cases require libmantic_igpu built with -DMANTIC_IGPU_TESTING=1.
#define main igpu_rows_reference_main
#include "igpu_rows_parity.cpp"
#undef main
#include "igpu/rows_call.hpp"
#include "prefill/unique_rows.hpp"
#include "prefill/async_job.hpp"
#include <chrono>
#include <future>
#include <thread>

namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
void lifecycle(Api& api, bool inject, bool test_close, const char* fatal = nullptr) {
    auto start = api.symbol<mantic_igpu_rows_start_fn>("mantic_igpu_rows_start");
    auto start_wait = api.symbol<mantic_igpu_rows_start_wait_fn>("mantic_igpu_rows_start_wait");
    auto finish = api.symbol<mantic_igpu_rows_finish_fn>("mantic_igpu_rows_finish");
    auto reserve = api.symbol<mantic_igpu_rows_reserve_fn>("mantic_igpu_rows_reserve");
    auto poke = api.symbol<mantic_igpu_poke_fn>("mantic_igpu_poke");
    const int E = test_close ? 4096 : 5120, FF = test_close ? 2048 : 2304;
    constexpr int N = 9, NT = 5;
    size_t reserved_bytes = 0, repeated_bytes = 0;
    require(reserve(E, FF, 384, 16384, &reserved_bytes) == 0 && reserved_bytes > 0,
            "bounded scratch reservation failed");
    require(reserve(E, FF, 384, 16384, &repeated_bytes) == 0 && repeated_bytes == reserved_bytes,
            "scratch reservation is not idempotent");
    require(reserve(E, FF, 384, 16385, nullptr) == 1 && reserve(E, FF, 0, N, nullptr) == 1 &&
            reserve(E + 1, FF, 2, N, nullptr) == 1 && finish(nullptr) == 1,
            "invalid reserve accepted work or held the lane");
    const size_t gu_bytes = size_t(FF) * (E / 256) * block_bytes(29);
    const size_t stride = 2 * gu_bytes + size_t(E) * (FF / 256) * block_bytes(16);
    Host blob(api, 2 * stride), input(api, size_t(NT) * E * sizeof(float));
    Host output(api, size_t(N) * E * sizeof(float)), map(api, N * sizeof(int));
    std::mt19937 rng(1017);
    const void* blobs[] = {blob.p, blob.as<uint8_t>() + stride};
    for (int e = 0; e < 2; ++e) {
        auto* b = blob.as<uint8_t>() + e * stride;
        weights(b, 2 * gu_bytes, 29, rng); weights(b + 2 * gu_bytes, stride - 2 * gu_bytes, 16, rng);
    }
    for (int i = 0; i < NT * E; ++i) input.as<float>()[i] = float(int(rng() % 2048) - 1024) / 1024.f;
    for (int r = 0; r < N; ++r) map.as<int>()[r] = 2 * ((r * 7 + 2) % 3);
    std::vector<float> saved(input.as<float>(), input.as<float>() + NT * E);
    int r0[] = {0, 4}, nr[] = {4, 5};
    int n_input = NT;
    auto submit = [&] { return start(29, 16, E, FF, 2 * gu_bytes, 10.f, 2, blobs, r0, nr, map.as<int>(),
                                    input.as<float>(), n_input, 0, N, output.as<float>(), E); };
    auto submit_wait = [&](int us) { return start_wait(29, 16, E, FF, 2 * gu_bytes, 10.f, 2, blobs, r0, nr,
        map.as<int>(), input.as<float>(), n_input, 0, N, output.as<float>(), E, us); };
    auto sync = [&] { return api.rows(29, 16, E, FF, 2 * gu_bytes, 10.f, 2, blobs, r0, nr, map.as<int>(),
                                     input.as<float>(), n_input, 0, N, output.as<float>(), E); };
    require(sync() == 0, "synchronous fixture failed");
    const std::vector<float> reference(output.as<float>(), output.as<float>() + N * E);
    // Compare compact input to a complete original input call, with repeated,
    // nonconsecutive token ids. Route order and output rows must remain unchanged.
    std::vector<int> unique(N), scratch;
    n_input = mantic::prefill::compact_rows(map.as<int>(), N, NT, unique.data(), scratch);
    require(n_input == 3, "compact input count");
    for (int row=0; row<n_input; ++row)
        std::memcpy(input.as<float>()+size_t(row)*E, saved.data()+size_t(unique[row])*E, E*sizeof(float));
    saved.assign(input.as<float>(),input.as<float>()+NT*E);
    require(sync()==0 && !std::memcmp(reference.data(),output.p,reference.size()*sizeof(float)),"compact inputs differ");
    // Busy retains ownership even when kernels have already completed. It must not
    // mutate descriptors, resize scratch, or silently queue duplicate work.
    require(submit() == 0, "start failed");
    require(reserve(E, FF, 4096, 16384, &repeated_bytes) == 1 && repeated_bytes == 0,
            "scratch reservation mutated a busy lane");
    require(submit() == 1 && sync() == 1 && submit_wait(2000) == 1,
            "second prompt submission did not refuse");
    const float weight = 1.f;
    std::vector<float> one(E);
    require(api.one(29,16,E,FF,2*gu_bytes,10.f,1,blobs,&weight,input.as<float>(),one.data()) == 1,
            "decode entered reserved lane");
    poke();
    mantic_igpu_rows_result result{};
    require(finish(&result) == 0 && result.elapsed_ms >= 0 && result.gu_type == 29 && result.d_type == 16,
            "finish/timing failed");
    require(finish(nullptr) == 1, "double finish was accepted");
    require(!std::memcmp(reference.data(), output.p, reference.size()*sizeof(float)), "async differs from sync");
    require(!std::memcmp(saved.data(), input.p, saved.size()*sizeof(float)), "async changed input");
    require(reserve(E, FF, 384, 16384, &repeated_bytes) == 0 && repeated_bytes == reserved_bytes,
            "reserved row call grew device scratch");
    for (int wait_us : {0, 2000, 2001}) {
        require(submit_wait(wait_us) == 0 && finish(nullptr) == 0 && finish(nullptr) == 1,
                "optional mutex wait did not preserve single reservation");
        require(!std::memcmp(reference.data(), output.p, reference.size()*sizeof(float)),
                "optional mutex wait changed output");
    }
    // The prefill executor starts and finishes HIP on one persistent worker.
    // Its caller must remain free while the input DMA is still pending, and
    // a cancellation lease must drain before input/output mappings are freed.
    mantic::prefill::AsyncJob<int> worker;
    for (int pass = 0; pass < 4; ++pass) {
        std::promise<void> input_ready, entered;
        auto ready = input_ready.get_future().share();
        worker.submit([&] {
            entered.set_value(); ready.wait();
            mantic::igpu::RowsCall call(finish);
            const int rc = submit(); call.submitted(rc);
            return call.pending() ? call.drain() : rc;
        });
        entered.get_future().wait();
        require(!worker.ready(), "executor ignored pending inputs");
        input_ready.set_value();
        {
            mantic::prefill::AsyncJob<int>::Lease lease(worker);
            if (pass != 3) require(lease.collect() == 0, "executor HIP completion failed");
        }
        require(finish(nullptr) == 1, "executor left a live reservation");
        require(!std::memcmp(reference.data(), output.p, reference.size()*sizeof(float)), "executor differs from sync");
        require(!std::memcmp(saved.data(), input.p, saved.size()*sizeof(float)), "executor changed input");
    }
    // Invalid requests return unavailable with no reservation, no output write.
    const int good_token = map.as<int>()[3];
    map.as<int>()[3] = n_input;
    require(submit() == 1 && finish(nullptr) == 1, "invalid token map submitted work");
    map.as<int>()[3] = good_token;
    const void* good = blobs[1]; blobs[1] = saved.data();
    require(submit() == 1 && finish(nullptr) == 1, "unregistered expert submitted work"); blobs[1] = good;
    require(!std::memcmp(reference.data(), output.p, reference.size()*sizeof(float)), "refusal changed output");
    // Cancellation is a scope exit: the guard must join, then allow immediate reuse.
    { mantic::igpu::RowsCall call(finish); const int rc=submit(); call.submitted(rc); require(rc==0,"cancel start"); }
    require(finish(nullptr) == 1 && sync() == 0, "cancel did not release reservation");
    // Registration and unregister must wait for the owner to finish, rather than
    // changing the mapped ranges underneath queued kernels.
    void* extra = nullptr; require(posix_memalign(&extra,4096,4096)==0,"extra allocation");
    std::memset(extra,0,4096);
    for (int operation : {0,1}) {
        require(submit()==0,"registration start");
        std::promise<void> entered; auto ready=entered.get_future();
        auto future=std::async(std::launch::async,[&] {
            entered.set_value();
            if (operation == 0) { char err[256]={}; return api.reg(extra,4096,err,sizeof err); }
            api.unreg(extra); return 0;
        });
        ready.wait();
        require(future.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout,"mapping mutation bypassed reservation");
        require(finish(nullptr)==0 && future.get()==0,"mapping mutation/finish failed");
    }
    std::free(extra);
    if (inject) {
        using Hold = void (*)(void (*)(void*), void*);
        const auto hold = api.symbol<Hold>("mantic_igpu_test_rows_with_lock");
        struct Contention { std::promise<void> entered, release; } contention;
        auto entered = contention.entered.get_future();
        auto held = std::async(std::launch::async, [&] {
            hold([](void* opaque) {
                auto& c = *static_cast<Contention*>(opaque);
                c.entered.set_value(); c.release.get_future().wait();
            }, &contention);
        });
        entered.wait();
        const int refused = submit_wait(2000);
        contention.release.set_value(); held.get();
        if (refused == 0) finish(nullptr); // fail cleanly even if a broken implementation submitted
        require(refused == 1 && finish(nullptr) == 1, "mutex timeout queued a reservation");
        require(!std::memcmp(reference.data(), output.p, reference.size()*sizeof(float)),
                "mutex timeout mutated output");
        require(submit_wait(2000) == 0 && finish(nullptr) == 0,
                "mutex timeout did not permit immediate reuse");
        setenv("MANTIC_IGPU_TEST_ROWS_FAIL","reserve_alloc",1);
        require(reserve(E,FF,512,16384,nullptr)==1,"reserve allocation fault did not refuse cleanly");
        unsetenv("MANTIC_IGPU_TEST_ROWS_FAIL");
        require(sync()==0 && !std::memcmp(reference.data(),output.p,reference.size()*sizeof(float)),
                "reservation failure damaged prior storage");
        setenv("MANTIC_IGPU_TEST_ROWS_FAIL","submit",1);
        require(submit()==-1 && finish(nullptr)==1,"failed submission did not drain");
        require(!std::memcmp(saved.data(),input.p,saved.size()*sizeof(float)),"submission failure changed input");
        unsetenv("MANTIC_IGPU_TEST_ROWS_FAIL"); require(sync()==0,"reuse after submission failure");
        setenv("MANTIC_IGPU_TEST_ROWS_FAIL","finish",1);
        require(submit()==0 && finish(nullptr)==-1,"finish failure did not drain");
        unsetenv("MANTIC_IGPU_TEST_ROWS_FAIL"); require(sync()==0,"reuse after finish failure");
    }
    if (fatal) {
        setenv("MANTIC_IGPU_TEST_ROWS_FAIL", fatal, 1);
        if (!std::strcmp(fatal, "unregister")) api.unreg(input.p);
        else api.close();
        std::_Exit(99); // returning would authorize unsafe host cleanup
    }
    if (test_close) {
        require(submit()==0,"close start");
        auto future=std::async(std::launch::async,[&] { api.close(); });
        require(future.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout,"close bypassed reservation");
        require(finish(nullptr)==0,"finish before close failed"); future.get();
        require(submit()==1,"closed lane accepted work");
    } else if (inject) {
        setenv("MANTIC_IGPU_TEST_ROWS_FAIL","drain",1);
        require(submit()==0 && finish(nullptr)==-2 && submit()==-2,"failed drain did not poison lane");
        unsetenv("MANTIC_IGPU_TEST_ROWS_FAIL");
    }
    std::puts("async lifecycle: parity, refusal, cancellation, mapping lifetime and close passed");
}
}
int main(int argc, char** argv) {
    if (argc<2 || argc>3) return 2;
    setenv("MANTIC_IGPU_TIMEOUT_MS","0",1);
    try {
        Api api(argv[1]);
        if (argc==3 && !std::strcmp(argv[2], "--fatal-unregister")) lifecycle(api,false,false,"unregister");
        if (argc==3 && !std::strcmp(argv[2], "--fatal-close")) lifecycle(api,false,false,"close");
        const bool inject=argc==3;
        lifecycle(api,inject,true);
        char error[256]={}; require(api.open(5120,2304,error,sizeof error)==0,"reopen failed");
        lifecycle(api,inject,false);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
