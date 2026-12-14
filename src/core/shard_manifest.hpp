#pragma once
#include <fstream>
#include <set>
#include <string>
#include <vector>
#include <sys/stat.h>

namespace mantic::core {
inline bool read_shard_manifest(const std::string& file, std::vector<std::string>& aliases,
                                std::vector<std::string>& paths, std::string& err) {
    std::ifstream in(file);
    std::string line;
    if (!std::getline(in, line) || line != "MANTIC_SHARDS_V1") {
        err = "pack: invalid shard manifest version";
        return false;
    }
    std::set<std::string> seen;
    aliases.clear(); paths.clear();
    while (std::getline(in, line)) {
        const auto tab = line.find('\t');
        if (tab == std::string::npos || line.find('\t', tab + 1) != std::string::npos) {
            err = "pack: invalid shard manifest row"; return false;
        }
        const std::string alias = line.substr(0, tab), path = line.substr(tab + 1);
        struct stat st{};
        if (alias.empty() || alias.find_first_of("/ \r\v\f") != std::string::npos || !seen.insert(alias).second ||
            path.empty() || path[0] != '/' || path.find('\r') != std::string::npos ||
            lstat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_nlink != 1) {
            err = "pack: invalid alias or non-regular shard: " + line; return false;
        }
        aliases.push_back(alias); paths.push_back(path);
    }
    if (aliases.empty()) { err = "pack: empty shard manifest"; return false; }
    return true;
}
}
