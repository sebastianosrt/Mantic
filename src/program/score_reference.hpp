#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace mantic::program {

// Compact rows contain distinct best-first IDs followed by their log probabilities.
// Keep the visitation tags between rows to avoid clearing a vocabulary-sized array.
struct TopKReference {
    std::vector<int32_t> ids;
    std::vector<float> logp;
    std::vector<size_t> seen;

    TopKReference(size_t k, size_t vocab) : ids(k), logp(k), seen(k ? vocab : 0) {}

    bool read(std::FILE* file, size_t row) {
        const size_t k = ids.size();
        if (row == 0 || !k || k > seen.size() || std::fread(ids.data(), sizeof(int32_t), k, file) != k ||
            std::fread(logp.data(), sizeof(float), k, file) != k) return false;
        double mass = 0;
        for (size_t j = 0; j < k; ++j) {
            const int32_t id = ids[j];
            if (id < 0 || (size_t) id >= seen.size() || seen[id] == row || !std::isfinite(logp[j]) ||
                logp[j] > 0 || (j && logp[j] > logp[j - 1])) return false;
            seen[id] = row;
            mass += std::exp((double) logp[j]);
        }
        return mass <= 1.00001;
    }
};

inline bool reference_complete(std::FILE* file, size_t compared, size_t scored) {
    return compared == scored && std::fgetc(file) == EOF && !std::ferror(file);
}

}  // namespace mantic::program
