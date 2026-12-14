// Offline I/O screen. O_DIRECT excludes the Linux page cache; startup checksum time is excluded.
// This measures expert reads only, not inference latency. Run while serving is idle.
#include "core/execution_pack.hpp"
#include "core/shard_manifest.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <thread>

namespace ep = mantic::core::execution_pack;
namespace io = mantic::core::shard_io;
struct Layer { size_t gu, down, bytes; uint64_t offsets[3]; int files[3]; };
int main(int argc, char** argv) {
    if (argc != 4) { std::cerr << "usage: bench_execution_pack PACK MEP CODEBOOK_SHA256\n"; return 2; }
    try {
        const std::string pack = argv[1];
        ep::Reader reader(argv[2], pack + "/native_experts.txt", argv[3]);
        std::vector<std::string> names, paths; std::string error;
        if (!mantic::core::read_shard_manifest(pack + "/shards.txt", names, paths, error)) throw std::runtime_error(error);
        std::map<std::string, int> fds;
        for (size_t i = 0; i < paths.size(); ++i) {
            const int fd = open(paths[i].c_str(), O_RDONLY | O_DIRECT);
            if (fd < 0) throw std::runtime_error("O_DIRECT required for this screen");
            fds[names[i]] = fd;
        }
        std::vector<Layer> layers;
        std::ifstream input(pack + "/native_experts.txt"); std::string line;
        size_t max_bytes = 0;
        while (std::getline(input, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream s(line); int layer, gu, down; uint64_t unused; Layer l{}; std::string names[3];
            s >> layer >> gu >> down >> unused >> l.bytes >> l.offsets[0] >> l.offsets[1] >> l.offsets[2] >> names[0];
            if (!(s >> names[1] >> names[2])) names[1] = names[2] = names[0];
            l.gu = size_t(5120)*2304/256*ep::block_bytes(gu); l.down = l.bytes - 2*l.gu;
            for (int role = 0; role < 3; ++role) l.files[role] = fds.at(names[role]);
            layers.push_back(l); max_bytes = std::max(max_bytes, l.bytes);
        }
        if (layers.size() != 40) throw std::runtime_error("Expected 40 layers");
        std::vector<int> keys(15360); std::iota(keys.begin(), keys.end(), 0);
        std::mt19937 rng(7156); std::shuffle(keys.begin(), keys.end(), rng); keys.resize(64);
        uint64_t total = 0; for (int key : keys) total += layers[key/384].bytes;
        // Same expert set, worker count, byte count, and destinations on both sides.
        for (int workers : {1, 4, 8}) for (int chunks : {1, 4, 8}) for (int repeat = 0; repeat < 3; ++repeat) {
            for (int turn = 0; turn < 3; ++turn) {
                const int mode = (turn + repeat) % 3; // alternate ordering to reduce thermal/time bias
                const int parts = mode == 2 ? 1 : 3*chunks;
                std::vector<uint8_t*> buffers;
                for (size_t i = 0; i < keys.size(); ++i) {
                    auto* p = static_cast<uint8_t*>(std::aligned_alloc(4096, ep::align(max_bytes)));
                    if (!p) throw std::bad_alloc();
                    // Fault destination pages outside the timed interval.
                    std::memset(p, 0, ep::align(max_bytes)); buffers.push_back(p);
                }
                std::atomic<int> next{0}; std::atomic<bool> failed{false};
                const auto start = std::chrono::steady_clock::now(); std::vector<std::thread> threads;
                for (int w = 0; w < workers; ++w) threads.emplace_back([&] {
                    try {
                        for (;;) {
                            const int job = next.fetch_add(1); if (job >= int(keys.size())*parts) break;
                            const int item = job / parts, key = keys[item], layer = key / 384, e = key % 384;
                            const auto& l = layers[layer]; uint8_t* dst = buffers[item];
                            if (mode == 2) { if (!reader.read_expert(layer, e, dst)) failed = true; continue; }
                            const int role = (job % parts) / chunks, chunk = job % chunks;
                            const size_t length = role == 2 ? l.down : l.gu, piece = ep::align((length + chunks - 1) / chunks);
                            const size_t lo = std::min(length, size_t(chunk)*piece), hi = std::min(length, lo+piece);
                            dst += role*l.gu + lo;
                            if (hi == lo) continue;
                            if (mode == 1) { if (!reader.read_part(layer, e, role, dst, lo, hi-lo)) failed = true; }
                            else if (!io::read_direct(l.files[role], -1, l.offsets[role]+e*length+lo, hi-lo, dst)) failed = true;
                        }
                    } catch (...) { failed = true; }
                });
                for (auto& thread : threads) thread.join();
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                for (auto* p : buffers) std::free(p);
                if (failed) throw std::runtime_error("Read failed or partial pack lacks sampled experts");
                std::cout << "{\"mode\":\"" << (mode == 0 ? "gguf" : mode == 1 ? "mep_parts" : "mep_whole")
                          << "\",\"workers\":" << workers << ",\"chunks\":" << chunks << ",\"repeat\":" << repeat
                          << ",\"bytes\":" << total << ",\"seconds\":" << sec << ",\"GB_s\":" << total/sec/1e9 << "}" << std::endl;
            }
        }
        for (const auto& [name, fd] : fds) close(fd);
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
