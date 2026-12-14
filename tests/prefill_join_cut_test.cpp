#include "prefill/join_cut.hpp"
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace mantic::prefill;

using Interval = std::pair<int, int>;
static std::vector<Interval> old_mixer_intervals(int total, int cut, int batch) {
    std::vector<Interval> out;
    for (int begin : {0, cut}) {
        const int end = begin == 0 ? cut : total;
        for (int row = begin; row < end; row += batch)
            out.emplace_back(row, std::min(batch, end - row));
    }
    return out;
}

static void check_mixer_geometry(int64_t start, int total, int cut, int batch) {
    const auto expected = old_mixer_intervals(total, cut, batch);
    for (int layer = 0; layer <= 20; ++layer) {
        std::vector<Interval> actual;
        const int prefix = join_cut_mixer_prefix(cut, layer, 20);
        for (int row = 0; row < total;) {
            const int count = join_cut_mixer_rows(total, row, batch, prefix);
            assert(count > 0);
            actual.emplace_back(row, count);
            row += count;
        }
        assert(actual == expected);
        assert(start + actual.back().first + actual.back().second == start + total);
        // A scalar reference for ratio-2 publication verifies that odd cuts
        // keep the even predecessor across calls. This checks the interval
        // contract only; it does not simulate CUDA block ordering.
        int64_t pending = start & 1 ? start - 1 : -1;
        int pairs = 0;
        for (const auto& [row, count] : actual) {
            for (int offset = 0; offset < count; ++offset) {
                const int64_t position = start + row + offset;
                if ((position & 1) == 0) pending = position;
                else {
                    assert(pending == position - 1);
                    ++pairs;
                    pending = -1;
                }
            }
        }
        assert(pairs == (start + total) / 2 - start / 2);
        assert(pending == ((start + total) & 1 ? start + total - 1 : -1));
    }
}

static void check_dense_geometry(int total, int cut, bool dropped) {
    const int prefix = join_cut_active_prefix(total, cut, dropped);
    std::vector<Interval> actual;
    for (int row = 0; row < total;) {
        const int count = join_cut_mixer_rows(total, row, total, prefix);
        assert(count > 0);
        actual.emplace_back(row, count);
        row += count;
    }
    const std::vector<Interval> expected = prefix ? std::vector<Interval>{{0, cut}, {cut, total - cut}}
                                                 : std::vector<Interval>{{0, total}};
    assert(actual == expected);
    // Exercise distinct input/output leading dimensions and guards. Splitting
    // GEMM columns must shift X by row*ldx and Y by row*ldy, not by output width,
    // hidden width, or segment-local row. Integer products isolate layout from
    // cuBLAS arithmetic, which still needs the GPU seam comparison.
    constexpr int K = 3, N = 5, ldx = 5, ldy = 7, guard = 11;
    constexpr int64_t untouched = -987654321;
    std::vector<int64_t> x(size_t(total) * ldx, 0);
    std::vector<int64_t> y(size_t(total) * ldy + 2 * guard, untouched), reference = y;
    for (int row = 0; row < total; ++row)
        for (int k = 0; k < K; ++k) x[size_t(row) * ldx + k] = (row % 101) * 7 + k - 13;
    for (int row = 0; row < total; ++row)
        for (int n = 0; n < N; ++n) {
            int64_t sum = 0;
            for (int k = 0; k < K; ++k) sum += x[size_t(row) * ldx + k] * (3 * n + k - 5);
            reference[guard + size_t(row) * ldy + n] = sum;
        }
    for (int r0 = 0; r0 < N; r0 += 2) { // weight slices, including a one-column tail
        const int outputs = std::min(2, N - r0);
        for (const auto& [start, count] : actual) {
            const int64_t* input = x.data() + size_t(start) * ldx;
            int64_t* output = y.data() + guard + size_t(start) * ldy + r0;
            for (int row = 0; row < count; ++row)
                for (int n = 0; n < outputs; ++n) {
                    int64_t sum = 0;
                    for (int k = 0; k < K; ++k) sum += input[size_t(row) * ldx + k] * (3 * (r0 + n) + k - 5);
                    output[size_t(row) * ldy + n] = sum;
                }
        }
    }
    assert(y == reference); // includes output padding and both canaries
    for (size_t width : {size_t(24), size_t(384), size_t(5120), size_t(20480)}) {
        size_t next = 0;
        for (const auto& [start, count] : actual) {
            assert(size_t(start) * width == next);
            next += size_t(count) * width;
        }
        assert(next == size_t(total) * width);
    }
}

using ExpertPiece = std::array<int, 3>; // segment, first expert row, count
static std::vector<ExpertPiece> expert_pieces(int total, int prefix, int batch, bool reverse) {
    std::vector<ExpertPiece> result;
    assert(join_expert_pieces(total, prefix, batch, reverse,
                             [&](int segment, int first, int rows) { result.push_back({segment, first, rows}); }));
    return result;
}

static void check_expert_geometry(int total, int prefix, int gu_batch, int down_batch) {
    // The reference is two independent legacy calls, with separate relative
    // piece grids. Down consumes the tail call first for shared-buffer safety.
    std::vector<ExpertPiece> gu_expected, down_expected;
    for (int segment : {0, 1}) {
        const int begin = segment ? prefix : 0, end = segment ? total : prefix;
        for (int first = begin; first < end; first += gu_batch)
            gu_expected.push_back({segment, first, std::min(gu_batch, end - first)});
    }
    for (int segment : {1, 0}) {
        const int begin = segment ? prefix : 0, end = segment ? total : prefix;
        std::vector<ExpertPiece> independent;
        for (int first = begin; first < end; first += down_batch)
            independent.push_back({segment, first, std::min(down_batch, end - first)});
        down_expected.insert(down_expected.end(), independent.rbegin(), independent.rend());
    }
    const auto gu = expert_pieces(total, prefix, gu_batch, false);
    const auto down = expert_pieces(total, prefix, down_batch, true);
    assert(gu == gu_expected && down == down_expected);
    for (const auto& pieces : {gu, down}) {
        std::vector<int> visits(size_t(total), 0);
        for (const auto& piece : pieces) {
            assert(piece[1] >= 0 && piece[2] > 0 && piece[1] + piece[2] <= total);
            assert(piece[0] == 0 ? piece[1] + piece[2] <= prefix : piece[1] >= prefix);
            for (int row = piece[1]; row < piece[1] + piece[2]; ++row) ++visits[size_t(row)];
        }
        for (int n : visits) assert(n == 1);
    }

    // Packed GU rows (2*FF) expand into E-wide outputs in the same window.
    // Model each GPU gather as a complete temporary capture before the GEMM
    // writes. Distinct values expose overwrite of not-yet-consumed H rows.
    constexpr int FF = 4, E = 10, guard = 13;
    constexpr int64_t canary = -987654321;
    std::vector<int64_t> original(size_t(total) * 2 * FF);
    for (int row = 0; row < total; ++row)
        for (int k = 0; k < 2 * FF; ++k) original[size_t(row) * 2 * FF + k] = (row + 1) * 101 + k * 17;
    std::vector<int64_t> expected(size_t(total) * E + 2 * guard, canary);
    for (int row = 0; row < total; ++row)
        for (int column = 0; column < E; ++column) {
            int64_t value = 0;
            for (int k = 0; k < FF; ++k) value += original[size_t(row) * 2 * FF + k] * (column + 3 * k + 1);
            expected[guard + size_t(row) * E + column] = value;
        }
    const auto simulate = [&](const std::vector<ExpertPiece>& pieces) {
        std::vector<int64_t> buffer(expected.size(), canary);
        // Use the production GU piece iterator to cover its packed destination
        // without widening the row stride at the logical segment boundary.
        for (const auto& part : gu)
            for (int row = part[1]; row < part[1] + part[2]; ++row)
                std::copy_n(original.data() + size_t(row) * 2 * FF, 2 * FF,
                            buffer.data() + guard + size_t(row) * 2 * FF);
        for (const auto& part : pieces) {
            std::vector<int64_t> gathered(size_t(part[2]) * FF);
            for (int row = 0; row < part[2]; ++row)
                for (int k = 0; k < FF; ++k) {
                    const size_t source = size_t(part[1] + row) * 2 * FF + k;
                    const int64_t value = buffer[guard + source];
                    if (value != original[source]) return false; // an earlier down GEMM clobbered this input
                    gathered[size_t(row) * FF + k] = value;
                }
            for (int row = 0; row < part[2]; ++row)
                for (int column = 0; column < E; ++column) {
                    int64_t value = 0;
                    for (int k = 0; k < FF; ++k) value += gathered[size_t(row) * FF + k] * (column + 3 * k + 1);
                    buffer[guard + size_t(part[1] + row) * E + column] = value;
                }
        }
        return buffer == expected; // output values and both allocation canaries
    };
    assert(simulate(down));
    if (total == 1032 && prefix == 513 && down_batch == 127) {
        auto unsafe = down;
        std::stable_partition(unsafe.begin(), unsafe.end(), [](const auto& piece) { return piece[0] == 0; });
        assert(!simulate(unsafe)); // negative control: prefix-first destroys the unread tail GU
    }
}

static void check_expert_spans() {
    const int counts[] = {-3, 0, 5, -2}; // claimed resident/host/staged signs do not change row ownership
    const int prefixes[] = {2, 0, 1, 2};
    const int bases[] = {5, 999, 0, 8}; // unused expert's stale base is deliberately invalid
    std::vector<JoinExpertSpan> spans;
    assert(join_expert_spans(counts, prefixes, bases, 4, 10, spans) && spans.size() == 3);
    for (int expert : {0, 2, 3}) {
        const auto* span = join_expert_span(spans, bases[expert], std::abs(counts[expert]));
        assert(span && span->expert == expert && span->prefix == prefixes[expert]);
    }
    assert(!join_expert_span(spans, 1, 4)); // an interior row is not an expert start
    assert(!join_expert_span(spans, 5, 2)); // mismatched run shape cannot silently bypass segmentation
    int wrong_prefixes[] = {2, 0, 1, 3};
    assert(!join_expert_spans(counts, wrong_prefixes, bases, 4, 10, spans));
    int wrong_bases[] = {4, 999, 0, 8};
    assert(!join_expert_spans(counts, prefixes, wrong_bases, 4, 10, spans)); // overlap/gap
    wrong_prefixes[1] = 1; wrong_prefixes[3] = 2;
    assert(!join_expert_spans(counts, wrong_prefixes, bases, 4, 10, spans)); // unused expert cannot own prefix rows
    const int extreme[] = {std::numeric_limits<int>::min()};
    assert(!join_expert_spans(extreme, prefixes, bases, 1, 10, spans));
}

static void check_stable_expert_slices() {
    constexpr int tokens = 13, cut = 5, K = 2, experts = 4;
    std::array<int, tokens * K> ids{}, ranks{}, prefix_ranks{}, row_tokens{};
    std::array<int, experts> counts{}, prefixes{}, bases{};
    for (int token = 0; token < tokens; ++token)
        for (int route = 0; route < K; ++route) {
            const int index = token * K + route, expert = (token * 3 + route) % experts;
            ids[index] = expert;
            ranks[index] = counts[expert]++;
        }
    prefix_ranks = ranks;
    for (int index = 0; index < cut * K; ++index) prefix_ranks[index] = prefixes[ids[index]]++;
    assert(prefix_ranks == ranks); // prefix recount cannot disturb any existing scatter rank
    int next = 0;
    for (int expert : {2, 0, 3, 1}) { bases[expert] = next; next += counts[expert]; }
    for (int index = 0; index < tokens * K; ++index) row_tokens[bases[ids[index]] + ranks[index]] = index / K;
    std::vector<JoinExpertSpan> spans;
    assert(join_expert_spans(counts.data(), prefixes.data(), bases.data(), experts, tokens * K, spans));
    for (const auto& span : spans)
        for (int row = 0; row < span.rows; ++row)
            assert((row_tokens[span.first + row] < cut) == (row < span.prefix));
    const auto original = row_tokens;
    // Whole expert1 is last/host-owned. Its host-input compaction may rewrite
    // that slice, but CUDA gathers and their prefix boundary remain intact.
    for (int row = bases[1]; row < tokens * K; ++row) row_tokens[row] = row - bases[1];
    for (const auto& span : spans) if (span.expert != 1)
        for (int row = 0; row < span.rows; ++row) assert(row_tokens[span.first + row] == original[span.first + row]);
}

int main() {
    const auto small = join_cut_plan(4095,1427,32768,true);
    assert(small && small.start==0 && small.prefix_rows==1427 && small.total_rows==4095);
    const auto full = join_cut_plan(32767,30099,32768,true);
    assert(full && full.start==0 && full.prefix_rows==30099 && full.total_rows==32767);
    const auto large = join_cut_plan(130559,127891,32768,true);
    assert(large && large.start==98304 && large.prefix_rows==29587 && large.total_rows==32255);
    assert(!join_cut_plan(32767,30099,32768,false)); // disabled or checkpoint resume
    assert(!join_cut_plan(40000,32768,32768,true)); // canonical chunk stays intact
    assert(!join_cut_plan(34000,31332,32768,true)); // combined rows do not fit
    assert(!join_cut_plan(4095,0,32768,true));
    // Every required lower-layer row appears once; the cut layer publishes
    // every KV row, queries only the tail; later layers receive only that tail.
    for (const auto plan : {small, full, large}) {
        const int tail=plan.total_rows-plan.prefix_rows;
        for (int layer=0;layer<40;++layer) {
            const int active=layer<=20?plan.total_rows:tail;
            const int prefix=join_cut_mixer_prefix(plan.prefix_rows,layer,20);
            const int query_prefix=layer==20?plan.prefix_rows:0;
            std::vector<int> visits(size_t(active),0);
            int query=0;
            for(int row=0;row<active;) {
                const int n=join_cut_mixer_rows(active,row,2048,prefix);
                assert(n>0 && row+n<=active);
                assert(!(row<prefix && row+n>prefix));
                for(int r=row;r<row+n;++r) {++visits[size_t(r)];query+=r>=query_prefix;}
                row+=n;
            }
            for(int v:visits)assert(v==1);
            assert(query==(layer==20?tail:active));
        }
    }
    // Production odd/even cuts, cached absolute positions, and a final partial
    // chunk near 130K preserve the original two independent mixer grids.
    for (int batch : {1, 2, 7, 16, 127, 256, 1024, 2048}) {
        check_mixer_geometry(0, 19875, 17207, batch);
        check_mixer_geometry(0, 21412, 18744, batch);
        check_mixer_geometry(21412, 11415, 8747, batch);
        check_mixer_geometry(98304, 32255, 29587, batch);
        check_mixer_geometry(19875, 2668, 1291, batch);
    }
    assert(join_cut_mixer_prefix(17207,0,20)==17207);
    assert(join_cut_mixer_prefix(17207,19,20)==17207);
    assert(join_cut_mixer_prefix(17207,20,20)==17207);
    assert(join_cut_mixer_prefix(17207,21,20)==0);
    assert(join_cut_mixer_prefix(0,0,20)==0); // disabled JOIN has its original grid
    assert(join_cut_mixer_prefix(17207,-1,20)==0);
    // Preserve the legacy two-chunk FFN geometry when the last prefix plus
    // tail exceeds capacity, including both sides of every canonical seam.
    for (int capacity : {4096, 8192, 32768}) {
        for (int64_t total : {int64_t(capacity) - 1, int64_t(capacity), int64_t(capacity) + 1,
                              int64_t(capacity) + 2667, int64_t(capacity) + 2668,
                              int64_t(4) * capacity - 1, int64_t(4) * capacity + 1}) {
            const int64_t cut = total - 2668;
            const auto plan = join_cut_plan(total, cut, capacity, true);
            assert(trim_tail_for_join(true, true, cut, bool(plan)) == bool(plan));
            assert(trim_tail_for_join(true, false, cut, false)); // explicit TRIM-only
            assert(!trim_tail_for_join(false, true, cut, bool(plan)));
        }
    }
    assert(trim_tail_for_join(true, true, 0, false)); // short cached suffix
    for (int64_t total : {4095, 32767, 130559, 261623})
        assert(trim_tail_for_join(true, true, total - 2668,
                                 bool(join_cut_plan(total, total - 2668, 32768, true))));
    for (int64_t total : {32827, 34117})
        assert(!trim_tail_for_join(true, true, total - 2668,
                                  bool(join_cut_plan(total, total - 2668, 32768, true))));
    for (int row=0;row<19875;row+=1024)
        assert(join_cut_mixer_rows(19875,row,1024,0)==std::min(1024,19875-row));
    const auto production = old_mixer_intervals(19875,17207,1024);
    assert(production.size()==20);
    assert((production[16]==Interval{16384,823}));
    assert((production[17]==Interval{17207,1024}));
    assert((production[19]==Interval{19255,620}));
    const auto shared = old_mixer_intervals(19875,17207,256);
    assert(shared.size()==79);
    assert((shared[67]==Interval{17152,55}));
    assert((shared[68]==Interval{17207,256}));
    assert((shared.back()==Interval{19767,108}));
    check_dense_geometry(19875,17207,false);
    check_dense_geometry(21412,18744,false);
    check_dense_geometry(11415,8747,false);
    check_dense_geometry(32255,29587,false);
    check_dense_geometry(4095,0,false); // no JOIN: unchanged full-column call
    check_dense_geometry(2668,17207,true); // source layer dropped original prefix
    check_dense_geometry(2000,1291,true); // valid-looking old cut must still be disabled
    assert(join_cut_active_prefix(100,100,false)==0);
    assert(join_cut_active_prefix(100,-1,false)==0);
    check_expert_spans();
    check_stable_expert_slices();
    for (int total : {1, 2, 17, 511, 512, 513, 1032, 2049})
        for (int prefix : {0, 1, total / 2, total})
            for (int down_batch : {1, 127, 512, 6257})
                check_expert_geometry(total, prefix, 512, down_batch);
    check_expert_geometry(1032, 513, 512, 127); // unequal512 GU pieces and unsafe-order negative control
    check_expert_geometry(1032, 513, 7, 13); // scratch-limited piece shapes
    for (int prefix : {255, 256, 257, 511, 512, 513}) check_expert_geometry(1032, prefix, 512, 127);
    assert(!join_expert_pieces(10, -1, 512, false, [](int, int, int) {}));
    assert(!join_expert_pieces(10, 11, 512, true, [](int, int, int) {}));
    assert(!join_expert_pieces(10, 5, 0, true, [](int, int, int) {}));
    float f[64]{}; int i[32]{}; uint8_t b[128]{};
    float* fp=f; int* ip=i; uint8_t* bp=b; float* absent=nullptr; float* extra=f;
    try {
        ScopedRowPointers<3> scope;
        assert(scope.shift(fp,3,4) && fp==f+12);
        assert(scope.shift(ip,3,1) && ip==i+3);
        assert(scope.shift(bp,3,8) && bp==b+24);
        assert(scope.shift(absent,3,4));
        assert(scope.shift(fp,1,4) && fp==f+16); // repeated shifts retain the original base
        assert(!scope.shift(extra,1,4)); // bounded distinct restoration records
        throw std::runtime_error("injected cancellation");
    } catch (const std::runtime_error&) {}
    assert(fp==f && ip==i && bp==b && absent==nullptr);
    { ScopedRowPointers<1> scope; assert(!scope.shift(fp,SIZE_MAX,2)); }
    assert(fp==f);
    for (int initial : {1, 127, 128, 129, 255, 256, 1291, 1538, 2668, 32767}) {
        int active=initial, previous_discard=0;
        for (int layer=20;layer<40;++layer) {
            const int keep=tail_keep_rows(active,layer,40,128);
            const int discard=active-keep;
            assert(keep==std::min(initial,128+(39-layer)*127));
            assert(keep>=std::min(initial,128) && keep<=active);
            if(previous_discard>0) assert(discard>=std::min(previous_discard,127));
            previous_discard=discard; active=keep;
        }
        assert(active==std::min(initial,128));
    }
    assert(tail_keep_rows(1000,-1,40,128)==1000);
    assert(tail_keep_rows(1000,40,40,128)==1000);
    std::puts("PASS join-cut/tail: bounded merge, original mixer/shared grids, dense column views, expert piece shapes/in-place alias guards, layer intervals, pair continuity, cumulative restoration, retained windows");
}
