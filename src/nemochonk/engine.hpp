#pragma once
#include "strata/nc_sampling.hpp"
#include <atomic>
#include "scheduler.hpp"
#include <functional>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace mantic::nemo {
using Sampling = strata::nemochonk::NcSamplingParams;
struct Options {
    std::string model, drafter, mode="auto", decode="ordered", prefill="ordered", dump, export_controls;
    int context=262144, chunk=512, threads=14, depth=3, vocab=65536;
    int parallel=1, width=0, slice=65;
    int cache_mib=0;
    bool compare_placement=false;
    bool quantize=false;
    bool use_dmtp() const { return drafter.ends_with(".strata"); }
    bool profile=false, graphs=true, benchmark=false, check_rows=false;
};
struct Request {
    std::vector<int> prompt, forced;
    int limit=128;
    Sampling sampling{1.f,1.f,.005f,0};
    uint64_t seed=42;
    int budget=0, depth=0;
    int control=0, width=0, slice=0;
    std::optional<bool> fresh;
    std::string mode;
};
Options parse_options(int argc,const char* const* argv);
std::optional<std::string> request_id(std::string_view line);
Request parse_request(const std::string& line,const Options& options);
struct Stats {
    int generated=0, reused=0, accepted=0, offered=0, rounds=0;
    int joint=0, peak=0;
    uint64_t hits=0, routes=0;
    double pp=0, decode=0, draft=0, verify=0;
    std::string finish="length";
};
struct Job {
    Request request;
    std::atomic<bool> cancel{false};
    bool done=false;
    std::function<void(const std::string&,bool)> respond;
    void send(const std::string& line) { respond(line,false); }
    void finish(const std::string& line) {
        done=true;
        respond(line,true);
    }
};
struct Engine {
    virtual ~Engine() = default;
    virtual void submit(std::span<Job* const> jobs)=0;
    virtual void step(const std::atomic<bool>& incoming)=0;
};
std::unique_ptr<Engine> load(const Options&);
}
