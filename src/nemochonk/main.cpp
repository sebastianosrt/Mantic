#include "engine.hpp"
#include <condition_variable>
#include <deque>
#include <iostream>
#include <sstream>
#include <thread>
#include <unordered_map>

using namespace mantic::nemo;

namespace {
void require(bool ok,const std::string& msg) {
    if (!ok) throw std::invalid_argument(msg);
}
Options parse(int argc,char** argv) {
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
        else if (k=="--parallel") o.parallel=std::stoi(v);
        else if (k=="--verify-rows") o.width=std::stoi(v);
        else if (k=="--prompt-slice-ms") o.slice=std::stoi(v);
        else if (k=="--cache-mib") o.cache_mib=std::stoi(v);
        else if (k=="--depth") o.depth=std::stoi(v);
        else if (k=="--threads") o.threads=std::stoi(v);
        else if (k=="--chunk") o.chunk=std::stoi(v);
        else if (k=="--vocab") o.vocab=std::stoi(v);
        else if (k=="--max-context") o.context=std::stoi(v);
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
Request request(const std::string& line,const Options& options) {
    Request r;
    std::istringstream input(line);
    std::string word;
    require(input>>word && word=="GEN" && input>>r.limit && r.limit>0,"expected GEN and token count");
    while (input>>word) {
        auto sep=word.find('=');
        if (sep==word.npos) {
            std::istringstream ids(word);
            while (std::getline(ids,word,',')) {
                int id=std::stoi(word);
                require(id>=0 && id<262144,"invalid token");
                r.prompt.push_back(id);
            }
            break;
        }
        auto k=word.substr(0,sep),v=word.substr(sep+1);
        if (k=="rid") continue;
        if (k=="force" && options.benchmark) {
            std::istringstream tokens(v);
            while (std::getline(tokens,word,',')) {
                int id=std::stoi(word);
                require(id>=0 && id<262144,"invalid forced token");
                r.forced.push_back(id);
            }
            require(int(r.forced.size())==r.limit,"forced token count differs from limit");
        } else if (k=="control" && options.benchmark) {
            r.control=std::stoi(v);
            require(r.control>=0 && r.control<max_sessions,"invalid control");
        } else if (k=="fresh" && options.benchmark) {
            require(v=="0" || v=="1","invalid cache control");
            r.fresh=v=="1";
        } else if (k=="width" && options.benchmark) {
            r.width=std::stoi(v);
            require(r.width>=8 && r.width<=16,"invalid width");
        } else if (k=="slice" && options.benchmark) {
            r.slice=std::stoi(v);
            require(r.slice>=1 && r.slice<=10000,"invalid slice");
        } else if (k=="mode" && options.benchmark) {
            require(v=="off" || v=="auto" || v=="linear" || v=="tree","invalid mode");
            r.mode=v;
        } else if (k=="depth" && options.benchmark) {
            r.depth=std::stoi(v);
            require(r.depth>=1 && r.depth<=15,"invalid depth");
        } else if (k=="temperature") r.sampling.temp=std::stof(v);
        else if (k=="top_p") r.sampling.top_p=std::stof(v);
        else if (k=="top_k") r.sampling.top_k=std::stoi(v);
        else if (k=="min_p") r.sampling.min_p=std::stof(v);
        else if (k=="seed") r.seed=std::stoull(v);
        else if (k=="think_budget") r.budget=std::stoi(v);
        else require(k=="think_end" && v=="35","unsupported NemoChonk option "+k);
    }
    require(std::isfinite(r.sampling.temp) && r.sampling.temp>=0 &&
            r.sampling.min_p>=0 && r.sampling.min_p<=1 && r.sampling.top_p>0 && r.sampling.top_p<=1 &&
            r.sampling.top_k>=0 && r.sampling.top_k<=262144,"invalid sampler");
    require(!options.check_rows || r.limit<=512,"row comparisons support up to 512 tokens");
    require(!r.prompt.empty() && r.prompt.size()+r.limit<=size_t(options.context),"prompt and response exceed context");
    return r;
}
}

int main(int argc,char** argv) try {
    auto o=parse(argc,argv);
    auto model=load(o);
    std::mutex mu;
    std::condition_variable cv;
    struct Command {
        std::string id, line;
        Job job;
    };
    using Entry=std::shared_ptr<Command>;
    std::deque<Entry> queue;
    std::vector<Entry> running;
    std::unordered_map<std::string,Entry> registered;
    bool closed=false;
    std::atomic<bool> incoming{false};
    std::mutex output;
    auto say=[&](const std::string& id,const std::string& line) {
        std::lock_guard lock(output);
        if (!id.empty()) std::cout<<"@"<<id<<" ";
        std::cout<<line<<std::endl;
    };
    std::cout<<"INFO family=nemochonk draft="<<(o.use_dmtp() ? "dmtp5" : "dflash2")<<" kv=bf16 prefill="<<o.prefill<<" decode="<<o.decode
             <<" precision="<<(o.quantize ? "s8_k" : "bf16")<<" sessions="<<o.parallel<<std::endl;
    std::cout<<"READY "<<o.context<<" stop mux="<<o.parallel<<std::endl;
    // Register the cancellation flag before reading the next command. Only
    // the scheduler thread owns model state, even while the inbox fills.
    std::thread reader([&]{
        std::string line;
        while (std::getline(std::cin,line)) {
            std::lock_guard lock(mu);
            if (line=="QUIT" || line=="STOP") {
                for (auto& cmd:queue) cmd->job.cancel=true;
                for (auto& cmd:running) cmd->job.cancel=true;
                if (line=="QUIT") break;
            } else if (line.starts_with("STOP ")) {
                auto i=registered.find(line.substr(5));
                if (i!=registered.end()) i->second->job.cancel=true;
            } else {
                auto cmd=std::make_shared<Command>();
                auto at=line.find(" rid=");
                if (at!=line.npos) {
                    at+=5;
                    cmd->id=line.substr(at,line.find(' ',at)-at);
                    if (cmd->id.empty() || cmd->id.size()>64 || !registered.emplace(cmd->id,cmd).second) {
                        say("","ERR invalid or duplicate request ID");
                        continue;
                    }
                }
                cmd->line=std::move(line);
                cmd->job.send=[&,id=cmd->id](const std::string& msg){say(id,msg);};
                queue.push_back(cmd);
                incoming=true;
                cv.notify_one();
            }
        }
        std::lock_guard lock(mu);
        closed=true;
        cv.notify_one();
    });
    try {
        for (;;) {
            std::vector<Entry> start;
            {
                std::unique_lock lock(mu);
                std::erase_if(running,[&](auto& cmd){
                    if (cmd->job.done) registered.erase(cmd->id);
                    return cmd->job.done;
                });
                cv.wait(lock,[&]{return closed || !queue.empty() || !running.empty();});
                if (running.empty() && queue.empty()) break;
                incoming=false;
                // Untagged benchmark commands retain strictly sequential I/O.
                while (!queue.empty() && int(running.size())<o.parallel) {
                    if (!running.empty() && (queue.front()->id.empty() || running.front()->id.empty())) break;
                    running.push_back(queue.front());
                    start.push_back(queue.front());
                    queue.pop_front();
                }
            }
            Job* admitted[max_sessions];
            int count=0;
            for (auto& cmd:start) {
                try {
                    cmd->job.request=request(cmd->line,o);
                    cmd->line.clear();
                    admitted[count++]=&cmd->job;
                } catch (const std::logic_error& e) {
                    cmd->job.send(std::string("ERR ")+e.what());
                    cmd->job.done=true;
                }
            }
            if (count) model->submit({admitted,size_t(count)});
            model->step(incoming);
        }
    } catch (const std::exception& e) {
        std::cerr<<"[nemo] fatal: "<<e.what()<<std::endl;
        std::_Exit(1);
    }
    reader.join();
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"[nemo] "<<e.what()<<std::endl;
    return 1;
}
