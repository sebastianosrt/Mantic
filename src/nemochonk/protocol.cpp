#include "engine.hpp"
#include <charconv>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace mantic::nemo {
namespace {
void require(bool ok,const std::string& msg) {
    if (!ok) throw std::invalid_argument(msg);
}
template<typename T>
T number(std::string_view text) {
    T value;
    auto end=text.data()+text.size();
    auto result=std::from_chars(text.data(),end,value);
    if (result.ec!=std::errc{} || result.ptr!=end) throw std::invalid_argument("invalid number");
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(value) || std::fpclassify(value)==FP_SUBNORMAL)
            throw std::invalid_argument("invalid sampler number");
    }
    return value;
}

void tokens(std::string_view text,std::vector<int>& ids,int limit) {
    for (;;) {
        auto sep=text.find(',');
        int id=number<int>(text.substr(0,sep));
        if (id<0 || id>=262144) throw std::invalid_argument("invalid token");
        if (int(ids.size())>=limit) throw std::invalid_argument("token list exceeds limit");
        ids.push_back(id);
        if (sep==text.npos) return;
        text.remove_prefix(sep+1);
    }
}
}

// The reader registers the ID before any STOP can arrive. Use the same
// field boundaries here as the scheduler uses when parsing the full line.
std::optional<std::string> request_id(std::string_view line) {
    constexpr auto space=" \t\n\v\f\r";
    size_t pos=0;
    while ((pos=line.find("rid=",pos))!=line.npos) {
        if (!pos || std::string_view(space).find(line[pos-1])!=line.npos) {
            pos+=4;
            return std::string(line.substr(pos,line.find_first_of(space,pos)-pos));
        }
        pos+=4;
    }
    return {};
}

Options parse_options(int argc,const char* const* argv) {
    Options o;
    for (int i=1;i<argc;++i) {
        std::string k=argv[i];
        if (k=="--quantize") { o.quantize=true; continue; }
        if (k=="--serve") continue;
        if (k=="--check-rows") { o.check_rows=true; continue; }
        if (k=="--compare-placement") { o.compare_placement=true; continue; }
        if (k=="--profile") { o.profile=true; continue; }
        if (k=="--benchmark") { o.benchmark=true; continue; }
        if (k=="--no-graphs") { o.graphs=false; continue; }
        require(++i<argc,"expected value for "+k);
        std::string v=argv[i];
        if (k=="--model") o.model=v;
        else if (k=="--drafter") o.drafter=v;
        else if (k=="--mode") o.mode=v;
        else if (k=="--prefill") o.prefill=v;
        else if (k=="--decode") o.decode=v;
        else if (k=="--parallel") o.parallel=number<int>(v);
        else if (k=="--verify-rows") o.width=number<int>(v);
        else if (k=="--prompt-slice-ms") o.slice=number<int>(v);
        else if (k=="--cache-mib") o.cache_mib=number<int>(v);
        else if (k=="--depth") o.depth=number<int>(v);
        else if (k=="--threads") o.threads=number<int>(v);
        else if (k=="--chunk") o.chunk=number<int>(v);
        else if (k=="--vocab") o.vocab=number<int>(v);
        else if (k=="--max-context") o.context=number<int>(v);
        else if (k=="--export-controls") o.export_controls=v;
        else if (k=="--dump") o.dump=v;
        else require(false,"unknown option "+k);
    }
    require(!o.profile || o.benchmark,"profiling requires --benchmark");
    require(!o.check_rows || o.benchmark,"row comparisons require --benchmark");
    require(o.export_controls.empty() || o.check_rows,"control export requires --check-rows");
    require(!o.compare_placement || (o.check_rows && o.decode=="ordered"),
            "placement comparisons require --check-rows and ordered experts");
    require(!o.cache_mib || (o.benchmark && o.cache_mib>=64),"invalid benchmark cache size");
    require(o.mode=="auto" || o.mode=="off" || o.mode=="linear" || o.mode=="tree","invalid mode");
    for (auto v:{o.prefill,o.decode}) require(v=="hip" || v=="cpu" || v=="mixed" || v=="ordered","invalid expert policy");
    require((o.prefill=="ordered")== (o.decode=="ordered"),"ordered layout needs both phases");
    require(o.parallel>=1 && o.parallel<=max_sessions && (!o.width || (o.width>=8 && o.width<=16)) &&
            o.slice>=1 && o.slice<=10000,"invalid scheduling options");
    require(o.depth>=1 && o.depth<=15 && o.threads>=1 && o.threads<=32 &&
            o.chunk>=16 && o.chunk<=1024 && o.context>=16 && o.context<=262144 &&
            o.vocab>=2048 && o.vocab<=262144 && o.vocab%2048==0,"invalid runtime dimensions");
    return o;
}

Request parse_request(const std::string& line,const Options& options) {
    Request r;
    std::istringstream input(line);
    std::string word;
    require(input>>word && word=="GEN" && input>>word,"expected GEN and token count");
    r.limit=number<int>(word);
    require(r.limit>0 && r.limit<options.context,"invalid token count");
    bool tagged=false;
    while (input>>word) {
        auto sep=word.find('=');
        if (sep==word.npos) {
            tokens(word,r.prompt,options.context-r.limit);
            require(!(input>>word),"unexpected fields after prompt");
            break;
        }
        auto k=word.substr(0,sep),v=word.substr(sep+1);
        if (k=="rid") {
            require(!tagged && !v.empty() && v.size()<=64,"invalid request ID");
            tagged=true;
        } else if (k=="force" && options.benchmark) {
            tokens(v,r.forced,r.limit);
            require(int(r.forced.size())==r.limit,"forced token count differs from limit");
        } else if (k=="control" && options.benchmark) {
            r.control=number<int>(v);
            require(r.control>=0 && r.control<max_sessions,"invalid control");
        } else if (k=="fresh" && options.benchmark) {
            require(v=="0" || v=="1","invalid cache control");
            r.fresh=v=="1";
        } else if (k=="width" && options.benchmark) {
            r.width=number<int>(v);
            require(r.width>=8 && r.width<=16,"invalid width");
        } else if (k=="slice" && options.benchmark) {
            r.slice=number<int>(v);
            require(r.slice>=1 && r.slice<=10000,"invalid slice");
        } else if (k=="mode" && options.benchmark) {
            require(v=="off" || v=="auto" || v=="linear" || v=="tree","invalid mode");
            r.mode=v;
        } else if (k=="depth" && options.benchmark) {
            r.depth=number<int>(v);
            require(r.depth>=1 && r.depth<=15,"invalid depth");
        } else if (k=="temperature") r.sampling.temp=number<float>(v);
        else if (k=="top_p") r.sampling.top_p=number<float>(v);
        else if (k=="top_k") r.sampling.top_k=number<int>(v);
        else if (k=="min_p") r.sampling.min_p=number<float>(v);
        else if (k=="seed") r.seed=number<uint64_t>(v);
        else if (k=="think_budget") r.budget=number<int>(v);
        else require(k=="think_end" && v=="35","unsupported NemoChonk option "+k);
    }
    require(r.sampling.temp>=0 &&
            r.sampling.min_p>=0 && r.sampling.min_p<=1 && r.sampling.top_p>0 && r.sampling.top_p<=1 &&
            r.sampling.top_k>=0 && r.sampling.top_k<=262144,"invalid sampler");
    require(r.budget>=0,"invalid thinking budget");
    require(!options.check_rows || r.limit<=512,"row comparisons support up to 512 tokens");
    require(!r.prompt.empty(),"expected prompt tokens");
    return r;
}
}
