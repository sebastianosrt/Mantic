#include "engine.hpp"
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>

using namespace mantic::nemo;

int main(int argc,char** argv) try {
    auto o=parse_options(argc,argv);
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
            if (line.ends_with('\r')) line.pop_back();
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
                if (auto id=request_id(line)) {
                    cmd->id=std::move(*id);
                    if (cmd->id.empty() || cmd->id.size()>64 || !registered.emplace(cmd->id,cmd).second) {
                        say("","ERR invalid or duplicate request ID");
                        continue;
                    }
                }
                cmd->line=std::move(line);
                cmd->job.respond=[&,id=cmd->id](const std::string& msg,bool terminal) {
                    // The client may reuse this ID as soon as it sees DONE
                    // or ERR, even while a peer is still in model->step().
                    if (terminal && !id.empty()) {
                        std::lock_guard guard(mu);
                        registered.erase(id);
                    }
                    say(id,msg);
                };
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
                std::erase_if(running,[](auto& cmd){return cmd->job.done;});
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
                    auto& req=cmd->job.request;
                    req=parse_request(cmd->line,o);
                    cmd->line.clear();
                    if (o.check_rows) {
                        auto writes=[&](const Request& r){return (r.mode.empty() ? o.mode : r.mode)=="off";};
                        // Readers may share a finished control. A writer
                        // clears it at admission and needs exclusive access.
                        for (auto& peer:running) {
                            if (peer==cmd) break;
                            auto& other=peer->job.request;
                            if (!peer->job.done && req.control==other.control && (writes(req) || writes(other)))
                                throw std::invalid_argument("score control in use");
                        }
                    }
                    admitted[count++]=&cmd->job;
                } catch (const std::logic_error& e) {
                    cmd->job.finish(std::string("ERR ")+e.what());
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
