#include "prefill/join_cut.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

// Independent causal-state reference, not a model-arithmetic parity test. The
// untrimmed reference computes every row. The candidate uses the production
// interval helper, deliberately poisons absent local history, and must preserve
// the observable cache/feature state and subsequent token-path results.
namespace {
constexpr int kLayers = 40, kSource = 20, kWindow = 128, kRing = 138;
using Value = uint64_t;

Value mix(Value x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct Cell {
    int position = -1;
    Value value = 0;
};

struct State {
    std::array<std::array<Cell, kRing>, kLayers - kSource> raw{};
    std::vector<Value> source;
    std::array<std::vector<Value>, 3> features;
    int position = 0;
    size_t poisoned_reads = 0;
};

Value input(int token, int position) {
    return mix(Value(token) + Value(position) * 0x9e3779b97f4a7c15ULL);
}

Value key(Value x, int layer) { return mix(x ^ (Value(layer + 1) << 48)); }

Value history(State& state, int layer, int position) {
    const auto& cell = state.raw[size_t(layer - kSource)][size_t(position % kRing)];
    if (cell.position == position) return cell.value;
    ++state.poisoned_reads;
    return mix(0xfeedbadc0ffe0000ULL ^ Value(position) ^ (Value(layer) << 32));
}

void publish(State& state, int layer, int position, Value value) {
    state.raw[size_t(layer - kSource)][size_t(position % kRing)] = {position, value};
}

template<class ReadKey>
Value attention(const State& state, Value x, int layer, int position, ReadKey&& read) {
    Value sum = mix(x ^ Value(layer));
    for (int at = std::max(0, position - kWindow + 1); at <= position; ++at)
        sum += mix(read(at) ^ (Value(position - at) * 0x9e3779b97f4a7c15ULL));
    // Shared compressed source rows are causally visible at every later layer.
    // Far-back references detect loss of source rows when a prefix is trimmed.
    const size_t visible = size_t(position + 1);
    for (size_t j = 0; j < 3; ++j) {
        const size_t at = size_t(mix(Value(position) + Value(layer) * 17 + j)) % visible;
        sum ^= mix(state.source.at(at) + j);
    }
    return mix(sum);
}

Value ffn(Value x, Value a, int layer) { return mix(x + a + Value(layer) * 0x100000001b3ULL); }

void capture(State& state, int layer, const std::vector<Value>& rows) {
    if (layer < 36 || layer > 38) return;
    const size_t count = std::min(rows.size(), size_t(kWindow));
    state.features[size_t(layer - 36)].assign(rows.end() - count, rows.end());
}

std::vector<int> tokens(int count, int salt) {
    std::vector<int> result(size_t(count), 0);
    for (int i = 0; i < count; ++i) result[size_t(i)] = int(mix(Value(i + salt)) % 129280);
    return result;
}

void prefill(State& state, const std::vector<int>& ids, bool trim,
             bool skip_prefix = false, bool unsafe_shortcut = false) {
    const int begin = state.position, end = begin + int(ids.size());
    std::vector<Value> rows(ids.size());
    state.source.resize(std::max(state.source.size(), size_t(end)));
    for (size_t i = 0; i < ids.size(); ++i) {
        rows[i] = input(ids[i], begin + int(i));
        state.source[size_t(begin) + i] = key(rows[i], kSource);
    }
    int active_begin = begin;
    if (skip_prefix) {
        // Existing prompt skip publishes the whole layer-20 source cache and
        // its local keys, then starts the upper layers from the 2668-row tail.
        constexpr int keep = (kLayers - kSource) * (kWindow - 1) + kWindow;
        const int skip = std::max(0, int(rows.size()) - keep);
        for (int i = 0; i < skip; ++i) publish(state, kSource, begin + i, key(rows[size_t(i)], kSource));
        rows.erase(rows.begin(), rows.begin() + skip);
        active_begin += skip;
    }
    for (int layer = kSource; layer < kLayers; ++layer) {
        const int count = int(rows.size());
        std::vector<Value> keys(rows.size()), output(rows.size());
        for (int i = 0; i < count; ++i) keys[size_t(i)] = key(rows[size_t(i)], layer);
        for (int i = 0; i < count; ++i) {
            const int position = active_begin + i;
            const auto read = [&](int at) {
                return at >= active_begin ? keys[size_t(at - active_begin)] : history(state, layer, at);
            };
            output[size_t(i)] = ffn(rows[size_t(i)], attention(state, rows[size_t(i)], layer, position, read), layer);
        }
        for (int i = 0; i < count; ++i) publish(state, layer, active_begin + i, keys[size_t(i)]);
        int keep = trim ? mantic::prefill::tail_keep_rows(count, layer, kLayers, kWindow) : count;
        if (unsafe_shortcut && layer == 30) keep = std::max(1, keep - kWindow);
        const int drop = count - keep;
        output.erase(output.begin(), output.begin() + drop);
        active_begin += drop;
        assert(active_begin + int(output.size()) == end);
        capture(state, layer, output);
        rows = std::move(output);
    }
    state.position = end;
}

Value decode(State& state, int token) {
    const int position = state.position;
    Value x = input(token, position);
    state.source.resize(std::max(state.source.size(), size_t(position + 1)));
    state.source[size_t(position)] = key(x, kSource);
    for (int layer = kSource; layer < kLayers; ++layer) {
        const Value current = key(x, layer);
        const auto read = [&](int at) { return at == position ? current : history(state, layer, at); };
        const Value a = attention(state, x, layer, position, read);
        publish(state, layer, position, current);
        x = ffn(x, a, layer);
        if (layer >= 36 && layer <= 38) {
            auto& feature = state.features[size_t(layer - 36)];
            feature.push_back(x);
            if (feature.size() > kWindow) feature.erase(feature.begin());
        }
    }
    ++state.position;
    return x;
}

bool same_state(const State& reference, const State& candidate) {
    if (reference.position != candidate.position || reference.features != candidate.features) return false;
    if (!std::equal(reference.source.begin(), reference.source.begin() + reference.position,
                    candidate.source.begin())) return false;
    for (int layer = kSource; layer < kLayers; ++layer)
        for (int at = std::max(0, reference.position - kWindow); at < reference.position; ++at) {
            const auto& a = reference.raw[size_t(layer - kSource)][size_t(at % kRing)];
            const auto& b = candidate.raw[size_t(layer - kSource)][size_t(at % kRing)];
            if (a.position != at || b.position != at || a.value != b.value) return false;
        }
    return true;
}

void next_tokens(State& reference, State& candidate, int count) {
    for (int token : tokens(count, 912)) {
        assert(decode(reference, token) == decode(candidate, token));
        assert(same_state(reference, candidate));
    }
}
} // namespace

int main() {
    for (int count : {1, 31, 127, 128, 129, 254, 255, 256, 1290, 1537, 2667, 2668, 2669, 4095}) {
        State reference, candidate;
        const auto ids = tokens(count, 11);
        prefill(reference, ids, false);
        prefill(candidate, ids, true);
        assert(same_state(reference, candidate));
        next_tokens(reference, candidate, 12); // crosses the speculative slack and local ring boundaries
    }
    State reference, candidate;
    const auto seed = tokens(4095, 37);
    prefill(reference, seed, false);
    prefill(candidate, seed, true, true);
    assert(candidate.poisoned_reads > 0); // absent history was exercised, not silently supplied
    assert(same_state(reference, candidate));
    const State saved_reference = reference, saved_candidate = candidate;
    next_tokens(reference, candidate, 13);
    const auto future_reference = reference.source, future_candidate = candidate.source;
    for (int count : {127, 128, 129, 255, 256, 1290, 1537, 11415}) {
        // Exact conversation restore after decode: stale future positional
        // rows are overwritten by a different suffix and features are rebuilt.
        reference = saved_reference;
        candidate = saved_candidate;
        reference.source = future_reference; candidate.source = future_candidate;
        reference.features = {}; candidate.features = {};
        const auto suffix = tokens(count, count + 97);
        prefill(reference, suffix, false);
        prefill(candidate, suffix, true, count > 2668);
        assert(same_state(reference, candidate));
        next_tokens(reference, candidate, 7);
    }
    // Negative control: dropping an additional whole window must fail the
    // state comparison. This guards against a vacuous dependency model.
    reference = {}; candidate = {};
    prefill(reference, seed, false);
    prefill(candidate, seed, true, true, true);
    assert(!same_state(reference, candidate));
    std::puts("PASS tail-state: poisoned history, source KV, retained rings, DSpark features, restore, next decode");
}
