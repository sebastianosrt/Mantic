// src/program/image_rows.hpp - a request's pictures, as the rows that stand in for its image positions.
//
// DeepSeek V4.1 reads a picture as one block of rows in its prompt, [start] ([cell] x columns [newline]) x rows
// [end], made by the vision encoder (src/vision/mantic_vision.cpp).  The server gives every position of a block a
// NEGATIVE id derived from the picture's bytes and the row's index (serve/vision.py), so that everything that
// compares prompts by their ids - the sessions, checkpoints and parked conversations of main.cpp - tells two
// pictures apart without knowing about pictures.  The GEN line names the blocks' files (key img=, in prompt order),
// and the k-th negative id of the prompt is row k of the files taken in that order.
//
// A file: int32 {'MVR1', rows, n_embd, 0}, then rows x n_embd float32.  Only the pictures the request actually
// reads - a position at or after the part of the prompt a kept conversation spares - are opened (load()): a chat's
// next turn sends every earlier picture again and usually reads none of them.  They are MAPPED, not read into the
// engine's memory: a picture's rows are up to 20 MB, an agent's conversation carries hundreds of screenshots, and
// mapped file pages are page cache the kernel reclaims, never memory the engine could run out of.
//
// Host-only; tests/image_rows_test.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mantic::program {

class ImageRows {
public:
    static constexpr int32_t kMagic = 0x3152564D;   // "MVR1", little-endian
    // pictures a request (serve/vision.py MAX_IMAGES): a sanity bound only - a block is at least 184 rows, so a
    // 1M-token context holds at most 5,698; the context is what limits a conversation's pictures
    static constexpr size_t kMaxFiles = 8192;
    static constexpr int64_t kMaxRows = 1024;        // rows a picture (DeepSeek V4.1's block bound)

    ImageRows() = default;
    ImageRows(const ImageRows&) = delete;
    ImageRows& operator=(const ImageRows&) = delete;
    ~ImageRows() { clear(); }

    /// The GEN line's files: their headers are read and checked against the model's width, nothing else.
    bool open(const std::vector<std::string>& files, int n_embd, std::string& err) {
        clear();
        if (files.empty() || files.size() > kMaxFiles) {
            err = "a request names 1 to " + std::to_string(kMaxFiles) + " image files";
            return false;
        }
        n_embd_ = n_embd;
        for (const std::string& path : files) {
            File f;
            f.path = path;
            f.first = total_;
            if (!header(path, f.rows, err)) {
                clear();
                return false;
            }
            total_ += f.rows;
            files_.push_back(std::move(f));
        }
        return true;
    }

    bool empty() const { return files_.empty(); }
    int64_t rows() const { return total_; }

    /// The prompt's image positions: its negative ids, one for every row of the files, and the prompt does not
    /// end inside a picture (its last token goes through the token path, which reads no image row).
    bool bind(const std::vector<int32_t>& prompt, std::string& err) {
        pos_.clear();
        for (size_t p = 0; p < prompt.size(); ++p)
            if (prompt[p] < 0) pos_.push_back((int64_t) p);
        if ((int64_t) pos_.size() != total_) {
            err = "the prompt has " + std::to_string(pos_.size()) + " image positions and its image files " +
                  std::to_string(total_) + " rows";
            pos_.clear();
            return false;
        }
        if (!prompt.empty() && prompt.back() < 0) {
            err = "the prompt cannot end in an image";
            pos_.clear();
            return false;
        }
        return true;
    }

    /// The rows of every picture that has a position at or after `from` (mapped read-only).
    bool load(int64_t from, std::string& err) {
        for (File& f : files_) {
            if (f.rows == 0 || pos_.empty() || pos_[(size_t) (f.first + f.rows - 1)] < from || f.map != nullptr)
                continue;
            const size_t bytes = 16 + (size_t) f.rows * (size_t) n_embd_ * sizeof(float);
            const int fd = ::open(f.path.c_str(), O_RDONLY | O_CLOEXEC);
            struct stat st {};
            void* map = MAP_FAILED;
            if (fd >= 0 && ::fstat(fd, &st) == 0 && (size_t) st.st_size == bytes)
                map = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
            if (fd >= 0) ::close(fd);   // (the mapping keeps the file, even once the server deletes it)
            if (map == MAP_FAILED) {
                err = "cannot read the image rows of " + f.path;
                return false;
            }
            f.map = map;
            f.bytes = bytes;
        }
        return true;
    }

    /// The row at an absolute prompt position (n_embd floats); nullptr when the position holds no image row or
    /// its picture was not loaded.  Safe from several threads once load() has returned.
    const float* row(int64_t position) const {
        const auto at = std::lower_bound(pos_.begin(), pos_.end(), position);
        if (at == pos_.end() || *at != position) return nullptr;
        const int64_t k = at - pos_.begin();
        // the file that holds row k: the last one whose first row is at or before it
        const auto f = std::upper_bound(files_.begin(), files_.end(), k,
                                        [](int64_t value, const File& file) { return value < file.first; }) - 1;
        if (f->map == nullptr) return nullptr;
        return (const float*) ((const char*) f->map + 16) + (size_t) (k - f->first) * (size_t) n_embd_;
    }

private:
    struct File {
        std::string path;
        int64_t rows = 0;
        int64_t first = 0;          // its first row's index among all the files' rows
        void* map = nullptr;        // the file, mapped (null: not loaded); its rows start 16 bytes in
        size_t bytes = 0;
    };

    void clear() {
        for (File& f : files_)
            if (f.map != nullptr) ::munmap(f.map, f.bytes);
        files_.clear();
        pos_.clear();
        total_ = 0;
    }

    bool header(const std::string& path, int64_t& rows, std::string& err) const {
        FILE* in = std::fopen(path.c_str(), "rb");
        if (in == nullptr) {
            err = "cannot open the image file " + path;
            return false;
        }
        int32_t h[4] = {0, 0, 0, 0};
        const bool read = std::fread(h, sizeof h, 1, in) == 1;
        const bool sized = std::fseek(in, 0, SEEK_END) == 0;
        const long size = sized ? std::ftell(in) : -1;
        std::fclose(in);
        if (!read || h[0] != kMagic) {
            err = path + " is not an image rows file";
            return false;
        }
        if (h[1] < 1 || h[1] > kMaxRows || h[2] != n_embd_) {
            err = path + ": " + std::to_string(h[1]) + " rows of " + std::to_string(h[2]) + " values (1 to " +
                  std::to_string(kMaxRows) + " rows of " + std::to_string(n_embd_) + " are read)";
            return false;
        }
        if (size != 16 + (long) h[1] * h[2] * (long) sizeof(float)) {
            err = path + " is cut short or too long";
            return false;
        }
        rows = h[1];
        return true;
    }

    std::vector<File> files_;
    std::vector<int64_t> pos_;   // the image positions, ascending: row k of all the files is at pos_[k]
    int n_embd_ = 0;
    int64_t total_ = 0;
};

}  // namespace mantic::program
