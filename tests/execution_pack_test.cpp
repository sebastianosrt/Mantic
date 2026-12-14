#include "core/execution_pack.hpp"
#include "core/shard_manifest.hpp"
#include "core/tile64.hpp"
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    if (argc == 7 && std::string(argv[1]) == "--tile") {
        std::ifstream input(argv[2], std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(input)), {}), packed(bytes.size());
        mantic::core::execution_pack::tile64_pack(bytes.data(), packed.data(), std::stoi(argv[4]), std::stoi(argv[5]), std::stoi(argv[6]));
        std::ofstream(argv[3], std::ios::binary).write(reinterpret_cast<const char*>(packed.data()), packed.size());
        return 0;
    }
    assert(argc == 4);
    std::string pack = argv[2], error;
    std::vector<std::string> aliases, paths;
    assert(mantic::core::read_shard_manifest(pack + "/shards.txt", aliases, paths, error));
    assert(aliases.size() == 1 && aliases[0] == "source.bin");
    mantic::core::execution_pack::Reader reader(argv[1], pack + "/native_experts.txt", argv[3]);
    std::array<unsigned char, 1024> out{};
    for (int role = 0; role < 3; ++role) {
        assert(reader.read_part(0, 0, role, out.data(), 13, out.size()));
        for (size_t i = 0; i < out.size(); ++i) assert(out[i] == (i + 13) % 256);
    }
    assert(!reader.read_part(0, 1, 0, out.data(), 0, out.size()));
    constexpr size_t length = size_t(5120)*2304/256*56*3;
    auto* whole = static_cast<unsigned char*>(std::aligned_alloc(4096, length + 4096));
    assert(whole); std::memset(whole, 0xa5, length + 4096);
    assert(reader.read_expert(0, 0, whole));
    for (size_t i = 0; i < length; ++i) assert(whole[i] == i % 256);
    for (size_t i = length; i < length + 4096; ++i) assert(whole[i] == 0xa5);
    // Aligned prefix and a sub-page tail must not overwrite the destination guard.
    std::memset(whole, 0xa5, 8192);
    assert(reader.read_part(0, 0, 0, whole, 0, 4096 + 73));
    for (size_t i = 0; i < 4096 + 73; ++i) assert(whole[i] == i % 256);
    for (size_t i = 4096 + 73; i < 8192; ++i) assert(whole[i] == 0xa5);
    std::free(whole);
    bool failed = false;
    try { reader.read_part(0, 0, 2, out.data(), 2580480, 1); }
    catch (const std::exception&) { failed = true; }
    assert(failed);
    std::cout << "native MEP and manifest passed\n";
}
