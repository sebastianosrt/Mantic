#include "hipblaslt_tuning.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>

using mantic::prefill::hipblaslt::InputType;
using mantic::prefill::hipblaslt::TuningTable;

int main() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("abyss-lt-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(dir);
    const auto path = dir / "tuning.txt";
    int failures = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) { std::cerr << "FAIL: " << why << '\n'; ++failures; }
    };
    const auto write = [&](const std::string& text) { std::ofstream(path) << text; };
    const std::string v2 = "MANTIC_HIPBLASLT_TUNING_V2 gfx1151 100202\n";
    std::string err;
    {
        write(v2 + "bf16 48 2560 96 4096 17 \"measured_solution\"\n"
                   "f16 512 2560 512 4096 23 \"name with spaces and \\\"quotes\\\"\"\n");
        TuningTable table;
        check(table.load(path.string(), "gfx1151", 100202, err), "V2 loads");
        const auto* row = table.closest(InputType::bf16, 48, 2560, 96, 37);
        check(row && row->solution_id == 17 && row->matches_solution("measured_solution"),
              "nearest bucket retains the measured identity");
        check(row && !row->matches_solution("different_solution") && !row->matches_solution(""),
              "same valid ID with another or missing name must fall back");
        row = table.closest(InputType::f16, 512, 2560, 512, 4096);
        check(row && row->matches_solution("name with spaces and \"quotes\""), "quoted names round trip");
        check(table.closest(InputType::bf16, 48, 2560, 48, 37) == nullptr, "stride remains part of the key");
    }
    {
        write("MANTIC_HIPBLASLT_TUNING_V1 gfx1151 100202\nbf16 48 2560 96 4096 17\n");
        TuningTable table;
        check(table.load(path.string(), "gfx1151", 100202, err), "legacy table still loads");
        const auto* row = table.closest(InputType::bf16, 48, 2560, 96, 4096);
        check(row && row->solution_name.empty() && row->matches_solution("legacy_runtime"),
              "legacy behavior preserved");
    }
    for (const std::string& suffix : {"", " \"\"", " \"unterminated", " \"name\" extra"}) {
        write(v2 + "bf16 48 2560 96 4096 17" + suffix + "\n");
        TuningTable table;
        check(!table.load(path.string(), "gfx1151", 100202, err), "malformed V2 name rejected");
    }
    for (const auto& identity : {std::pair{"gfx1100", 100202}, std::pair{"gfx1151", 100500}}) {
        write(v2 + "bf16 48 2560 96 4096 17 \"measured_solution\"\n");
        TuningTable table;
        check(!table.load(path.string(), identity.first, identity.second, err), "foreign runtime rejected");
    }
    std::filesystem::remove_all(dir);
    std::cout << "hipblaslt tuning identity: " << (failures ? "FAIL" : "PASS") << '\n';
    return failures ? 1 : 0;
}
