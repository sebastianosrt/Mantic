#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <openssl/sha.h>
#include "shard_io.hpp"

namespace mantic::core::execution_pack {
using Digest = std::array<unsigned char, 32>;
inline Digest hash(const void* p, size_t n) {
    Digest d{}; SHA256(static_cast<const unsigned char*>(p), n, d.data()); return d;
}
struct Header {
    char magic[8]; uint32_t version, layout; uint64_t count, index_bytes;
    Digest source, index, codebook;
};
struct Record {
    uint32_t layer, expert, gu, down; uint64_t offset, bytes; Digest checksum;
};
static_assert(sizeof(Header) == 128 && sizeof(Record) == 64);
inline uint64_t align(uint64_t n) { return (n + 4095) & ~uint64_t(4095); }
inline size_t block_bytes(unsigned t) { return t == 29 ? 56 : t == 16 ? 66 : t == 17 ? 74 : 0; }
inline std::string verification_stamp(const struct stat& st, const Header& h) {
    static const char hex[] = "0123456789abcdef";
    std::string digest;
    for (unsigned char b : hash(&h, sizeof(h))) { digest += hex[b >> 4]; digest += hex[b & 15]; }
    return "MANTIC_MEP_VERIFIED_V1 " + std::to_string(st.st_dev) + " " + std::to_string(st.st_ino) + " " +
        std::to_string(st.st_size) + " " + std::to_string(uint64_t(st.st_mtim.tv_sec)*1000000000 + st.st_mtim.tv_nsec) + " " +
        std::to_string(uint64_t(st.st_ctim.tv_sec)*1000000000 + st.st_ctim.tv_nsec) + " " + digest;
}

class Reader {
    int fd_ = -1;
    int direct_ = -1;
    std::vector<Record> records_;
    void read_at(void* out, size_t n, uint64_t offset) const {
        size_t got = 0;
        while (got < n) {
            const auto r = pread(fd_, static_cast<char*>(out) + got, n - got, offset + got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error("MEP truncated or unreadable");
            got += size_t(r);
        }
    }
public:
    Reader(const std::string& path, const std::string& native, const std::string& codebook_hex) {
        fd_ = open(path.c_str(), O_RDONLY | O_NOFOLLOW);
        if (fd_ < 0) throw std::runtime_error("Cannot open MEP: " + path);
        try {
            Header h{}; read_at(&h, sizeof(h), 0);
            if (memcmp(h.magic, "MANTMEP1", 8) || h.version != 1 || h.layout != 0 ||
                h.count == 0 || h.count > 15360 || h.index_bytes != h.count * sizeof(Record))
                throw std::runtime_error("Unsupported or invalid MEP header (runtime requires native layout)");
            Digest expected_codebook{};
            if (codebook_hex.size() != 64) throw std::runtime_error("Invalid built codebook identity");
            for (size_t i = 0; i < 32; ++i)
                expected_codebook[i] = static_cast<unsigned char>(std::stoul(codebook_hex.substr(i*2, 2), nullptr, 16));
            if (h.codebook != expected_codebook) throw std::runtime_error("MEP codebook identity mismatch");
            std::ifstream in(native); std::string line, canonical;
            std::array<std::array<uint64_t, 8>, 40> layers{}; int next = 0;
            while (std::getline(in, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream s(line); std::array<uint64_t, 8> row{};
                for (auto& v : row) if (!(s >> v)) throw std::runtime_error("Invalid source expert geometry");
                if (next >= 40 || row[0] != uint64_t(next)) throw std::runtime_error("Invalid source layer order");
                layers[next++] = row;
                for (size_t i = 0; i < row.size(); ++i) canonical += (i ? " " : "") + std::to_string(row[i]);
                canonical += '\n';
            }
            const auto slash = native.find_last_of('/');
            std::ifstream provenance(native.substr(0, slash + 1) + "sources.sha256", std::ios::binary);
            if (!provenance) throw std::runtime_error("MEP source content manifest is missing");
            canonical.append(std::istreambuf_iterator<char>(provenance), std::istreambuf_iterator<char>());
            if (next != 40 || hash(canonical.data(), canonical.size()) != h.source)
                throw std::runtime_error("MEP source content or geometry identity mismatch");
            std::vector<Record> index(h.count); read_at(index.data(), h.index_bytes, sizeof(h));
            if (hash(index.data(), h.index_bytes) != h.index) throw std::runtime_error("MEP index checksum mismatch");
            struct stat before{}, stamp_stat{};
            if (fstat(fd_, &before) || !S_ISREG(before.st_mode) || before.st_nlink != 1)
                throw std::runtime_error("MEP must be an independent regular file");
            const std::string expected_stamp = verification_stamp(before, h), stamp_path = path + ".verified";
            std::string stamp;
            if (lstat(stamp_path.c_str(), &stamp_stat) == 0 && S_ISREG(stamp_stat.st_mode) && stamp_stat.st_nlink == 1 && stamp_stat.st_size < 512) {
                std::ifstream proof(stamp_path); std::getline(proof, stamp);
            }
            const bool verified_locally = stamp == expected_stamp;
            records_.resize(15360); uint64_t end = align(sizeof(h) + h.index_bytes);
            std::vector<unsigned char> payload;
            for (const auto& r : index) {
                if (r.layer >= 40 || r.expert >= 384 || records_[r.layer*384 + r.expert].bytes ||
                    r.gu != layers[r.layer][1] || r.down != layers[r.layer][2] || r.bytes != layers[r.layer][4] ||
                    !block_bytes(r.gu) || !block_bytes(r.down) || r.offset != end ||
                    r.bytes != uint64_t(5120)*2304/256*(2*block_bytes(r.gu)+block_bytes(r.down)))
                    throw std::runtime_error("Invalid MEP record geometry or extent");
                if (!verified_locally) {
                    payload.resize(r.bytes); read_at(payload.data(), payload.size(), r.offset);
                    if (hash(payload.data(), payload.size()) != r.checksum) throw std::runtime_error("MEP payload checksum mismatch");
                }
                records_[r.layer*384 + r.expert] = r; end += align(r.bytes);
            }
            struct stat st{};
            if (fstat(fd_, &st) || verification_stamp(st, h) != expected_stamp || uint64_t(st.st_size) != end)
                throw std::runtime_error("MEP file length mismatch");
            direct_ = open(path.c_str(), O_RDONLY | O_DIRECT | O_NOFOLLOW);
        } catch (...) { close(fd_); fd_ = -1; throw; }
    }
    ~Reader() { if (direct_ >= 0) close(direct_); if (fd_ >= 0) close(fd_); }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    bool read_expert(int layer, int expert, void* dst) const {
        if (layer < 0 || layer >= 40 || expert < 0 || expert >= 384)
            throw std::runtime_error("MEP invalid expert");
        const auto& r = records_[size_t(layer)*384 + expert];
        if (!r.bytes) return false;
        if (direct_ < 0 || !shard_io::read_direct(direct_, -1, r.offset, r.bytes, static_cast<uint8_t*>(dst)))
            read_at(dst, r.bytes, r.offset);
        return true;
    }
    bool read_part(int layer, int expert, int role, void* dst, size_t start, size_t count) const {
        if (layer < 0 || layer >= 40 || expert < 0 || expert >= 384 || role < 0 || role > 2)
            throw std::runtime_error("MEP invalid expert or role");
        const auto& r = records_.at(size_t(layer)*384 + expert);
        if (!r.bytes) return false;
        const size_t gu = size_t(5120)*2304/256*block_bytes(r.gu);
        const size_t len = role == 2 ? r.bytes - 2*gu : gu;
        if (role < 0 || role > 2 || start > len || count > len-start) throw std::runtime_error("MEP read outside record");
        const uint64_t offset = r.offset + role*gu + start;
        if (!count) return true;
        if (direct_ < 0 || !shard_io::read_direct(direct_, -1, offset, count, static_cast<uint8_t*>(dst)))
            read_at(dst, count, offset);
        return true;
    }
};
}
