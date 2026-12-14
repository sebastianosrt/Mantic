#pragma once

#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace mantic::prefill {

struct ExecutorCalibrationRow {
    int gu = 0, down = 0, rows = 0;
    double row_ms = 0, expert_ms = 0, input_bytes_ms = 0, output_bytes_ms = 0;
};

// The launcher validates binary/library/model/device/driver identities and emits
// this bounded native table. No table is accepted without the matching identity
// token supplied by that launcher. Direct launches without it stay uncalibrated.
inline bool read_executor_calibration(const char* path, const char* identity,
                                     std::vector<ExecutorCalibrationRow>& rows, std::string& reason) {
    rows.clear();
    const auto hex_id = [](const std::string& id) {
        if (id.size() != 64) return false;
        for (char c : id) if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        return true;
    };
    if (!path || !*path) { reason = "not_configured"; return false; }
    if (!identity || !hex_id(identity)) { reason = "missing_identity"; return false; }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() < 0 || in.tellg() > 32768) { reason = "unreadable_or_oversized"; return false; }
    in.seekg(0);
    std::string line, version, actual, extra;
    if (!std::getline(in, line)) { reason = "missing_header"; return false; }
    std::istringstream header(line);
    if (!(header >> version >> actual) || (header >> extra) || version != "MANTIC_PREFILL_CALIBRATION_V1" ||
        actual != identity) { reason = "identity_or_version_mismatch"; return false; }
    std::vector<ExecutorCalibrationRow> parsed;
    std::set<std::pair<int, int>> seen;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        ExecutorCalibrationRow r;
        std::istringstream record(line);
        if (!(record >> r.gu >> r.down >> r.rows >> r.row_ms >> r.expert_ms >> r.input_bytes_ms >> r.output_bytes_ms) ||
            (record >> extra) || parsed.size() >= 64 || r.gu < 0 || r.gu > 255 || r.down < 0 || r.down > 255 ||
            r.rows < 256 || r.rows > 16384 || !std::isfinite(r.row_ms) || r.row_ms <= 0 ||
            !std::isfinite(r.expert_ms) || r.expert_ms < 0 || !std::isfinite(r.input_bytes_ms) || r.input_bytes_ms <= 0 ||
            !std::isfinite(r.output_bytes_ms) || r.output_bytes_ms <= 0 || !seen.insert({r.gu, r.down}).second) {
            reason = "invalid_or_duplicate_record"; return false;
        }
        parsed.push_back(r);
    }
    if (in.bad() || parsed.empty()) { reason = "empty_or_failed_read"; return false; }
    rows = std::move(parsed);
    reason = "accepted";
    return true;
}

// Rates are bytes/ms, independent of the expert format and blob size. Only
// completed contiguous RAM H2D spans feed this estimate; disk waits and D2D do not.
struct ExecutorTransferCost {
    double bytes_ms = 0;
    unsigned samples = 0;
    void observe(size_t bytes, double ms) {
        if (!bytes || !std::isfinite(ms) || ms <= 0) return;
        const double rate = double(bytes) / ms;
        if (!std::isfinite(rate) || rate < 1024 || rate > double(1ull << 30)) return;
        bytes_ms = samples ? .8 * bytes_ms + .2 * rate : rate;
        ++samples;
    }
    double rate(double fallback) const { return samples ? bytes_ms : fallback; }
};

} // namespace mantic::prefill
