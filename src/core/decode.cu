// DS4.1 decode, routed experts and asynchronous tier ownership.
//
//   * every weight pointer is resolved once at load (no string lookups per layer per token);
//   * the router runs on the device and looks its experts up in a DEVICE table (layer x expert ->
//     VRAM slot pointer); an all-resident layer never waits for the host;
//   * every route is published to a host-mapped ring; a per-device SERVICE thread keeps the LFU
//     counts and, when a route has misses, reads the missing experts from the shards (pread into
//     pinned staging, in parallel), DMAs them into victim slots OF THAT LAYER on a copy stream and
//     answers through host-mapped memory - the device spins in a one-block wait kernel meanwhile.
//
// Victims come only from the requesting layer's own slot partition, so no kernel can be reading a
// slot while it is overwritten: the device is parked in that layer's wait kernel, the layer's
// resident experts are excluded, and every other layer's slots are untouched.
#include "fast_state.hpp"
#include "shard_io.hpp"
#include "mantic/knobs.hpp"
#include "mantic/model.hpp"
#include "kernels/cuda/attention_common.hpp"
#include "kernels/cuda/fast.hpp"
#include "kernels/cuda/iq_kernels.hpp"
#include "kernels/cpu/native_expert.hpp"

#include "ggml.h"

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <numeric>
#include <cctype>
#include <cerrno>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <mutex>
#include <thread>
#include <vector>
#include <bit>
#include <dirent.h>
#include <unistd.h>
#include <dlfcn.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>

namespace gf = mantic::kernels::fast;

// Keeps the GPU out of its idle P-state for ns nanoseconds.  A consumer card at P8 drops its PCIe link (Gen1 on an
// RTX 4070 Ti SUPER / 5070 Ti), and copies alone do not wake it, so a link timed at idle reads 3-8x slower than it
// runs during decode (Tesla cards keep the link up, so this never showed there).
static __global__ void link_wake(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
}

namespace mantic::core {

using fast::cpu_relax;
using fast::Workers;

// The NUMA nodes this machine has (sysfs "online" list), and the most of this process's CPUs on any one of them;
// {} / 0 when unknown or on a single node.
static std::vector<int> numa_nodes() {
    std::vector<int> nodes;
    std::string list;
    std::ifstream("/sys/devices/system/node/online") >> list;
    std::stringstream ss(list);
    std::string r;
    while (std::getline(ss, r, ',')) {
        const size_t d = r.find('-');
        const int a = std::atoi(r.c_str()), b = d == std::string::npos ? a : std::atoi(r.c_str() + d + 1);
        for (int n = a; n <= b && n < 256; ++n) nodes.push_back(n);
    }
    return nodes;
}

// this process's CPUs on each NUMA node (sysfs cpulist), node by node; {} when unknown or on a single node
static std::vector<std::vector<int>> numa_node_cpu_lists() {
    std::vector<std::vector<int>> out;
    const auto nodes = numa_nodes();
    if (nodes.size() < 2) return out;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return out;
    for (int n : nodes) {
        std::string list;
        std::ifstream("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist") >> list;
        std::stringstream ss(list);
        std::string r;
        std::vector<int> cpus;
        while (std::getline(ss, r, ',')) {
            const size_t d = r.find('-');
            const int a = std::atoi(r.c_str()), b = d == std::string::npos ? a : std::atoi(r.c_str() + d + 1);
            for (int c = a; c <= b && c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
        if (!cpus.empty()) out.push_back(std::move(cpus));
    }
    return out;
}

// this process's CPUs (its affinity mask) by NUMA node: {node, CPUs}, node by node - one group (node -1) without NUMA
static std::vector<std::pair<int, std::vector<int>>> cpu_groups() {
    std::vector<std::pair<int, std::vector<int>>> out;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return out;
    for (int n : numa_nodes()) {
        std::string list;
        std::ifstream("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist") >> list;
        std::stringstream ss(list);
        std::string r;
        std::vector<int> cpus;
        while (std::getline(ss, r, ',')) {
            const size_t d = r.find('-');
            const int a = std::atoi(r.c_str()), b = d == std::string::npos ? a : std::atoi(r.c_str() + d + 1);
            for (int c = a; c <= b && c < CPU_SETSIZE; ++c)
                if (CPU_ISSET(c, &set)) cpus.push_back(c);
        }
        if (!cpus.empty()) out.push_back({n, std::move(cpus)});
    }
    if (out.empty()) {
        std::vector<int> cpus;
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &set)) cpus.push_back(c);
        if (!cpus.empty()) out.push_back({-1, std::move(cpus)});
    }
    return out;
}

// a CPU's physical core (package, core id): its SMT siblings share it
static std::pair<int, int> cpu_core(int cpu) {
    int pkg = cpu, core = cpu;
    const std::string t = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
    std::ifstream(t + "physical_package_id") >> pkg;
    std::ifstream(t + "core_id") >> core;
    return {pkg, core};
}

// the NUMA node a GPU hangs off (sysfs, by its PCI address), -1 when unknown (a VM, or no NUMA)
static int gpu_numa_node(int dev) {
    int node = -1;
    char bus[32] = {0};
    if (cudaDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    std::string b(bus);
    for (char& ch : b) ch = (char) std::tolower((unsigned char) ch);
    std::ifstream("/sys/bus/pci/devices/" + b + "/numa_node") >> node;
    return node;
}

// Part `part` of a split across `n` GPUs (`gpu_node`: each part's GPU's NUMA node): the CPUs its pool runs on - no
// other part's, on any machine - with the node it is on (-1: none known) and how many of them to leave free.  Whole
// NUMA nodes while there are as many as parts: each part on its GPU's node when the GPUs hang off distinct nodes,
// else part i on node i.  With fewer nodes than parts (one socket), the parts on a node share it out in runs of whole
// physical cores (SMT siblings together).  The 4 CPUs a node keeps free (the main thread's event wait, the service
// and warm-up threads, as one GPU's pool leaves) are shared by its parts.  {} with nothing to give.
static std::vector<int> part_cpus(int part, int n, const std::vector<int>& gpu_node, int& node, int& spare) {
    const auto groups = cpu_groups();
    node = -1;
    spare = 4;
    if (groups.empty() || n < 1 || part < 0 || part >= n) return {};
    const int G = (int) groups.size();
    std::vector<int> grp((size_t) n);
    bool by_gpu = n <= G && (int) gpu_node.size() == n;
    std::vector<bool> taken((size_t) G, false);
    for (int i = 0; by_gpu && i < n; ++i) {
        int at = -1;
        for (int j = 0; j < G; ++j)
            if (groups[(size_t) j].first >= 0 && groups[(size_t) j].first == gpu_node[(size_t) i]) at = j;
        by_gpu = at >= 0 && !taken[(size_t) at];
        if (by_gpu) {
            taken[(size_t) at] = true;
            grp[(size_t) i] = at;
        }
    }
    if (!by_gpu)
        for (int i = 0; i < n; ++i) grp[(size_t) i] = i % G;
    int k = 0, slot = 0;   // the parts on this part's node, and this part's place among them
    for (int i = 0; i < n; ++i)
        if (grp[(size_t) i] == grp[(size_t) part]) {
            if (i == part) slot = k;
            ++k;
        }
    const auto& g = groups[(size_t) grp[(size_t) part]];
    node = g.first;
    spare = (4 + k - 1) / k;
    if (k == 1) return g.second;
    std::vector<std::pair<std::pair<int, int>, int>> by_core;
    for (int c : g.second) by_core.push_back({cpu_core(c), c});
    std::sort(by_core.begin(), by_core.end());
    std::vector<std::vector<int>> cores;
    for (size_t i = 0; i < by_core.size(); ++i) {
        if (i == 0 || by_core[i].first != by_core[i - 1].first) cores.emplace_back();
        cores.back().push_back(by_core[i].second);
    }
    std::vector<int> out;
    const size_t a = cores.size() * (size_t) slot / (size_t) k, b = cores.size() * (size_t) (slot + 1) / (size_t) k;
    for (size_t j = a; j < b; ++j) out.insert(out.end(), cores[j].begin(), cores[j].end());
    std::sort(out.begin(), out.end());
    return out;
}

static int numa_node_cpus() {
    int best = 0;
    for (const auto& c : numa_node_cpu_lists()) best = std::max(best, (int) c.size());
    return best;
}

// The RAM tier's pinned memory spread page by page over every NUMA node: mmap + mbind(MPOL_INTERLEAVE) (+ transparent
// huge pages), then cudaHostRegister - the pages are placed when the registration faults them in, so the policy
// holds.  cudaHostAlloc's pages come from the driver node by node whatever the thread's policy (a 112 GB tier: 57.6 GB
// on one node, 72.7 GB on the other, each expert on ONE of them), and the CPU lane reads every expert with all its
// threads through that node's memory controllers only (2-socket Xeon, Q3_K experts, 44 threads: 216 us an expert
// node-local, 152 us interleaved).  Mapped, so the device reads its host pointers as it does cudaHostAlloc's.
// nullptr: one node, MANTIC_NUMA=0, no host-pointer access for registered memory, or a failure.
// MANTIC_RAM_THP (default on, 0 = off): this path on ONE node too, with MADV_HUGEPAGE on as much of the tier as
// the free 2 MB blocks cover - 512x fewer pages for the APU driver to re-validate when its MMU notifier fires: the
// iGPU lane's stalls of 15-24 s (7 in 8 x 1K tokens, "svm_range_restore_work hogged CPU" in the kernel log) were
// gone with 47.5 of a 60 GB tier in huge pages, and the lane registered the tier in 255 ms instead of 390 (RTX 5090 +
// Radeon 8060S, DeepSeek V4.1, 2026-10-18).  The caller drops the shards' page cache first so the 2 MB blocks exist.
// Registered memory's pages cannot be swapped either way.
static bool ram_thp() {
    static const bool on = [] {
        const char* v = getenv("MANTIC_RAM_THP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

static void* numa_pinned(size_t bytes) {
    const char* v = getenv("MANTIC_NUMA");
    const auto nodes = numa_nodes();
    if ((v != nullptr && std::atoi(v) == 0) || (nodes.size() < 2 && !ram_thp())) return nullptr;
    int dev = 0, ok = 0;
    cudaGetDevice(&dev);
    if (cudaDeviceGetAttribute(&ok, cudaDevAttrCanUseHostPointerForRegisteredMem, dev) != cudaSuccess || !ok) {
        cudaGetLastError();
        return nullptr;
    }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    unsigned long mask[4] = {0, 0, 0, 0};
    for (int n : nodes) mask[n / 64] |= 1ul << (n % 64);
    // huge pages only while free 2 MB blocks cover the tier (/proc/buddyinfo, orders 9 and up): otherwise every 2 MB
    // fault of a MADV_HUGEPAGE region compacts memory on the spot (transparent_hugepage/defrag "madvise") and mostly
    // fails - a split's second card, pinning its tier after the first card's had taken most of the RAM and the page
    // cache the rest (0.28 GB left in 2 MB blocks), sat in the kernel for over 10 minutes at ~10 MB/s.  4 KB pages
    // reclaim the cache as they fault in (the CPU lane reads them 6-8% slower than huge ones)
    size_t huge_free = 0;
    bool huge_known = false;
    if (FILE* bf = std::fopen("/proc/buddyinfo", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, bf)) {
            const char* z = std::strstr(line, "zone");
            if (z == nullptr) continue;
            z += 4;
            while (*z == ' ') ++z;
            while (*z != ' ' && *z != '\0') ++z;   // the zone's name
            unsigned long long c[16] = {};
            int k = 0;
            char* end = nullptr;
            for (const char* q = z; k < 16; ++k, q = end) {
                c[k] = std::strtoull(q, &end, 10);
                if (end == q) break;
            }
            for (int o = 9; o < k; ++o) huge_free += (size_t) c[o] << (o + 12);
            huge_known = true;
        }
        std::fclose(bf);
    }
    // MANTIC_RAM_THP: huge pages for the part of the tier the free blocks cover (less 1 GB), 4 KB pages for the
    // rest - asking for the whole tier made the faults compact for the remainder, the memory pressure that caused sat
    // over systemd-oomd's limit (50% for 20 s) and the engine was killed (60 GB tier, 45-50 GB in free blocks, 2026-10-18)
    size_t thp_bytes = 0;
    if (!huge_known || huge_free >= bytes + ((size_t) 1 << 30)) thp_bytes = bytes;
    else if (ram_thp() && huge_free > ((size_t) 1 << 30))
        thp_bytes = std::min(bytes, (huge_free - ((size_t) 1 << 30)) & ~(((size_t) 2 << 20) - 1));
    if (thp_bytes > 0) madvise(p, thp_bytes, MADV_HUGEPAGE);
    // (the registration faults the pages in, one thread: faulting them from 16 threads first started ~40 s sooner but
    // left fewer huge pages - the CPU lane read its experts 6-8% slower, 2-socket Xeon 6152)
    if ((nodes.size() >= 2 &&
         syscall(SYS_mbind, p, bytes, 3 /* MPOL_INTERLEAVE */, mask, (unsigned long) (sizeof mask * 8), 0u) != 0) ||
        cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        cudaGetLastError();
        munmap(p, bytes);
        return nullptr;
    }
    if (ram_thp()) {   // what the faults gave: the process's huge pages before and after this tier
        long long huge_kb = 0;
        if (FILE* sm = std::fopen("/proc/self/smaps_rollup", "r")) {
            char line[256];
            while (std::fgets(line, sizeof line, sm))
                if (std::sscanf(line, "AnonHugePages: %lld kB", &huge_kb) == 1) break;
            std::fclose(sm);
        }
        std::fprintf(stderr, "glm fast: RAM tier %.1f GB registered from an mmap, MADV_HUGEPAGE on %.1f GB of it; the "
                             "process now holds %.1f GB in transparent huge pages (free 2 MB blocks before: %.1f GB)\n",
                     (double) bytes / 1073741824.0, (double) thp_bytes / 1073741824.0, (double) huge_kb / 1048576.0,
                     (double) huge_free / 1073741824.0);
    }
    return p;
}

// the machine's RAM: MemTotal (Linux; 0 when unknown)
static int64_t mem_total() {
    long long kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemTotal: %lld kB", &kb) == 1) break;
        std::fclose(f);
    }
    return (int64_t) kb * 1024;
}

// the RAM free now: MemAvailable (Windows: the smaller of the free RAM and the free commit, which pinning is charged to);
// 0 when unknown
static int64_t avail_ram_now() {
    long long kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
        std::fclose(f);
    }
    return (int64_t) kb * 1024;
}

static void numa_pinned_free(void* p, size_t bytes) {
    cudaHostUnregister(p);
    munmap(p, bytes);
}

namespace fast {
// the VRAM a discrete card keeps free beside the expert pool (MANTIC_RESERVE_MB): ~700 MB for the driver, the
// sampler and kernel launches' local memory; 1.5 GB on HIP, where the first prompt's hipBLASLt GEMMs load their code
// objects and take ~0.7 GB more (an R9700 at --max-context 131072 had 0.6 GB left: every prompt GEMM failed to load
// and fell back, an 8K prompt 1,300 s).  CUDA too from v1.3.82 on cards over 12 GB: an RTX 5090 running DeepSeek V4.1
// at --max-context 65536 ran out in the attention's and the DSpark drafter's MMQ buffers with 700 kept.  A card of
// 12 GB or less (or MANTIC_VRAM_GB of that) keeps ~700 MB: its pool is a few slots a layer (issue #23)
constexpr int kVramReserveMb = 1536;
inline int default_reserve_mb(size_t total_b) {
    const double cap = mantic::core::env_num("MANTIC_VRAM_GB", 0.0, 0.0, 65536.0) * 1073741824.0;
    const double card = cap > 0.0 && cap < (double) total_b ? cap : (double) total_b;
    return card > 12.5 * 1073741824.0 ? kVramReserveMb : 700;
}

// RAM left free beside the pinned expert tier (MANTIC_RAM_HEADROOM_GB): 6 GB with a discrete card, 16 on a
// unified-memory APU, whose pool is that RAM - the one place both tier sizings read it from (the AMD setup writes 16
// into its configs on purpose)
inline double ram_headroom_gb(bool unified) {
    return mantic::core::env_num("MANTIC_RAM_HEADROOM_GB", unified ? 16.0 : 6.0, 0.0, 4096.0);
}
// the VRAM kept free, from the build's default or MANTIC_RESERVE_MB (never negative: it was cast to size_t)
inline size_t vram_reserve_bytes(int default_mb) {
    return (size_t) mantic::core::env_num("MANTIC_RESERVE_MB", default_mb, 0.0, 1048576.0) << 20;
}
// MANTIC_POOL_GB / MANTIC_VRAM_GB as bytes, or 0 when unset
inline size_t env_gib(const char* name) {
    return (size_t) (mantic::core::env_num(name, 0.0, 0.0, 65536.0) * 1073741824.0);
}

// The 2nd SSD (MANTIC_MIRROR, see pack_shard_mmap), the O_DIRECT bounce buffers, the fallbacks and their counters
// live in shard_io.cpp (host-only, tested by tools/test_shard_io.py).

// [off, off + len) of a shard into dst: O_DIRECT through an aligned per-thread bounce buffer when the shard has a
// direct fd (no page cache), a buffered pread otherwise, the mapping as the last resort
bool read_slice(const Ds41Model::Shard& sh, uint64_t off, size_t len, uint8_t* dst) {
    namespace sio = mantic::core::shard_io;
    if (sh.fd_direct >= 0 && sio::read_direct(sh.fd_direct, sh.fd_mirror, off, len, dst)) return true;
    if (sio::read_buffered(sh.fd, sh.base, off, len, dst)) return true;
    // the views went after the load (pack_release_views) and the file could not be read: nothing to fall back to
    std::fprintf(stderr, "glm fast: an expert read of %s at %llu failed (%s) - MANTIC_KEEP_MAP=1 keeps the mapping "
                         "to fall back to\n", sh.path.c_str(), (unsigned long long) off, std::strerror(errno));
    // Wake every waiter with initialized storage. The caller permanently
    // invalidates this expert cache before the service publishes completion.
    std::memset(dst, 0, len);
    return false;
}

}  // namespace fast

using fast::read_slice;

// the route's slots the buffers hold: 8 as before (the same layout for every top-8-or-less model), the top-k above that
static_assert(gf::kMaxK == 16, "fast_ahead_route's declaration (model.hpp) spells kMaxK as 16");
static int k_slots(const Ds41Geometry& g) { return std::max(8, g.n_exp_used); }
// the CPU lane's split table covers f = 0..plan_f(g) RAM-tier experts a route (4 bits each in 64: at most 15)
static int plan_f(const Ds41Geometry& g) { return std::min(15, k_slots(g)); }

static float* fa_take(uint8_t*& at, size_t floats) {
    float* p = (float*) at;
    at += (floats * sizeof(float) + 255u) & ~(size_t) 255u;
    return p;
}
static void* fa_take_b(uint8_t*& at, size_t bytes) {
    void* p = at;
    at += (bytes + 255u) & ~(size_t) 255u;
    return p;
}

bool Ds41Model::fast_setup(std::string& err) {
    cudaSetDevice(dev_);
    auto* F = new FastState();
    fast_ = F;
    // Not on Windows: there an APU's GPU memory is a fixed carve-out (AMD's Variable Graphics Memory, or the BIOS)
    // that Windows does not count as RAM, so it is sized like a discrete card - the pool from what HIP reports free,
    // the RAM tier from the free RAM and commit (below)
    const Ds41Geometry& g = g_;
    F->timing = getenv("MANTIC_TIMING") != nullptr;
    F->prof_on = getenv("MANTIC_PROF") != nullptr;
    F->gap_on = getenv("MANTIC_GAP_PROF") != nullptr && std::atoi(getenv("MANTIC_GAP_PROF")) != 0;
    F->token_spin = getenv("MANTIC_TOKEN_SPIN") != nullptr && std::atoi(getenv("MANTIC_TOKEN_SPIN")) != 0;
    if (F->prof_on) F->pskip = (uint64_t) std::max(0, std::atoi(getenv("MANTIC_PROF")));
    if (const char* pn = getenv("MANTIC_PREFETCH_N")) F->max_pf = std::max(0, std::min(gf::kSpares - 1, std::atoi(pn)));
    if (const char* bp = getenv("MANTIC_BG_PACE_KB")) F->bg_pace = (size_t) std::max(0, std::atoi(bp)) << 10;
    else F->bg_pace = (size_t) 1024 << 10;   // (FastState::bg_drain)
    // RAM-resident mode (--glm-ram-resident / MANTIC_RAM_RESIDENT=1): the RAM tier's per-class cap grows by
    // ram_slack slots per MoE layer so it holds EVERY expert VRAM does not; nothing is ever dropped to disk and the
    // start fails when the tier cannot hold them all - the disk is the pack's home, never a read source at runtime
    F->ram_resident = getenv("MANTIC_RAM_RESIDENT") != nullptr && std::atoi(getenv("MANTIC_RAM_RESIDENT")) != 0;
    if (const char* rs = getenv("MANTIC_RAM_SLACK")) F->ram_slack = std::max(0, std::atoi(rs));
    else if (F->ram_resident) F->ram_slack = 16;
    if (cudaStreamCreateWithFlags(&F->cs, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&F->copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&F->ps, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&F->ev_hop, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&F->ev_pred, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&F->ev_pf, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&F->ev_pf_prev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&F->ev_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&F->ev_bgq, cudaEventDisableTiming) != cudaSuccess) {
        err = "glm fast: streams/events did not create";
        return false;
    }
    if (F->gap_on && (cudaEventCreate(&F->ev_gs) != cudaSuccess || cudaEventCreate(&F->ev_ge[0]) != cudaSuccess ||
                      cudaEventCreate(&F->ev_ge[1]) != cudaSuccess || cudaEventCreate(&F->ev_g0) != cudaSuccess)) {
        err = "glm fast: gap profile events did not create";
        return false;
    }
    // MANTIC_ABL=<file> (--uncensor <file>): the refusal-direction edit at run time (src/core/abl.cu)
    if (const char* ap = getenv("MANTIC_ABL"); ap != nullptr && ap[0]) {
        if (!abl_load(ap, err)) return false;
        // MANTIC_ABL_ON=0: loaded but switched off (what a request with abl=0 runs; the check that off = no file)
        if (const char* on = getenv("MANTIC_ABL_ON"); on != nullptr && on[0] == '0') abl_enable(false);
    }

    const int NL = g.n_layers + 1;   // every per-layer table: the trunk + the NextN block's slot
    F->L.assign((size_t) NL, FastState::Layer{});
    std::string missing;
    for (int il = l0_; il < lt_; ++il) {
        auto& Ly = F->L[(size_t) il];
        const std::string P = "blk." + std::to_string(il) + ".";
        const auto f32 = [&](const char* n) -> const float* {
            auto it = w_.find(P + n);
            if (it == w_.end()) { missing += P + n + " (f32) "; return nullptr; }
            return it->second;
        };
        const auto b16 = [&](const char* n) -> const uint16_t* {
            auto it = w16_.find(P + n);
            if (it == w16_.end()) { missing += P + n + " (bf16) "; return nullptr; }
            return it->second;
        };
        const auto q = [&](const char* n) -> WSlot {
            auto it = ws_map_.find(P + n);
            if (it == ws_map_.end() || it->second.type == 0 || !gf::mv_supported(it->second.type)) {
                missing += P + n + " (quant) ";
                return WSlot{};
            }
            return it->second;
        };
        Ly.recr = g.is_recr(il);
        Ly.moe = il >= g.dense_lead;
        {
            {
                Ly.hc_attn_fn = b16("hc_attn_fn.weight");
                Ly.hc_ffn_fn = b16("hc_ffn_fn.weight");
                Ly.hc_attn_scale = f32("hc_attn_scale.weight");
                Ly.hc_attn_base = f32("hc_attn_base.weight");
                Ly.hc_ffn_scale = f32("hc_ffn_scale.weight");
                Ly.hc_ffn_base = f32("hc_ffn_base.weight");
            }
            Ly.attn_norm = f32("attn_norm.weight");
            Ly.ffn_norm = f32("ffn_norm.weight");
            {
                // the attention mixer's weights: dsv4_bind (dsv4_fast_path.cu)
            }
        }
        // (!qwen35)
        if (Ly.moe) {
            if ((g.v41 || g.qwen35()) && w16_.find(P + "ffn_gate_inp.weight") == w16_.end()) {   // (F32 routers, served as F32)
                Ly.router = (const uint16_t*) f32("ffn_gate_inp.weight");
                Ly.router_type = gf::kTypeF32;
            } else {
                Ly.router = b16("ffn_gate_inp.weight");
            }
            if (!(g.dsv4() && il < g.hash_layers) && !g.qwen35()) Ly.router_bias = f32("exp_probs_b.bias");   // (hash layers, qwen35moe: none)
            Ly.sh_gate = q("ffn_gate_shexp.weight");
            Ly.sh_up = q("ffn_up_shexp.weight");
            Ly.sh_down = q("ffn_down_shexp.weight");
            const auto& nl = pack_layers_[(size_t) il];
            if (nl.layer < 0) {
                missing += P + "native experts ";
            } else {
                Ly.gu_type = nl.fmt.gu_type;
                Ly.d_type = nl.fmt.d_type;
                Ly.gu_bytes = (size_t) nl.fmt.gu_row * (size_t) g.n_ff_exp;
                Ly.dn_bytes = (size_t) nl.fmt.d_row * (size_t) g.n_embd;
                Ly.down_off = 2 * Ly.gu_bytes;
                Ly.blob = 2 * Ly.gu_bytes + Ly.dn_bytes;
                if (!gf::moe_supported(Ly.gu_type) || !gf::moe_supported(Ly.d_type) ||
                    gf::row_bytes(Ly.gu_type, g.n_embd) != nl.fmt.gu_row ||
                    gf::row_bytes(Ly.d_type, g.n_ff_exp) != nl.fmt.d_row)
                    missing += P + "expert types " + std::to_string(Ly.gu_type) + "/" + std::to_string(Ly.d_type) + " ";
            }
        } else {
            Ly.ffn_gate = q("ffn_gate.weight");
            Ly.ffn_up = q("ffn_up.weight");
            Ly.ffn_down = q("ffn_down.weight");
        }
    }
    if (!missing.empty()) {
        err = "glm fast: unresolved weights: " + missing.substr(0, 4000);
        return false;
    }
    if (g.v41 && (!dsv41_bind(err) || !dsv41_alloc(err) || !dsv41_image_bias(err))) return false;

    // ---- the activation arena
    const int64_t E = g.n_embd, DI = g.d_inner(), FF = g.n_ff_exp * g.n_shared;
    const int64_t max_pools = std::max<int64_t>(1, max_ctx_ / g.idx_kpool);
    const size_t q8 = 36;   // bytes per q8_1 block
    size_t need = 0;
    {
        // generous upper bound, carved below
        need = (size_t) (4 * E + 64 + 32 * 36 + 128 + 6 * DI + 4 * 128 + 2 * DI + 2 * g.q_lora + 2 * g.kv_lora +
                         4 * g.idx_key + 64 + (int64_t) g.n_head * g.qk_nope + (int64_t) g.idx_heads * g.idx_key +
                         max_pools + g.n_sel_max() + 2 * g.n_expert + 2 * FF + 2 * g.n_ff_dense + 2 * E + 64) *
                   sizeof(float);
        need += (size_t) (E + DI + g.q_lora + (int64_t) g.n_head * g.v_head + FF + (int64_t) k_slots(g) * g.n_ff_exp + g.n_ff_dense + E) /
                32 * q8;
        need += 64 * 256 + (size_t) (2 * NL * g.n_expert + NL * gf::kSpares) * sizeof(unsigned long long) +
                8 * 16 + 6 * 256 + gf::kMaxEmbd * 4 + 4 * 256 + (size_t) g.n_expert * 4 + 256 + 4 * 256;
        need += (size_t) gf::kAhead * g.n_expert * sizeof(float) + 256 + (size_t) E * sizeof(float) + 256;
    }
    if (cudaMalloc(&F->arena, need) != cudaSuccess) {
        err = "glm fast: the activation arena did not allocate";
        return false;
    }
    cudaMemset(F->arena, 0, need);
    F->arena_bytes = need;
    uint8_t* at = (uint8_t*) F->arena;
    F->x = fa_take(at, E);
    F->mixer = fa_take(at, E);
    F->ffn = fa_take(at, E);
    F->pre = fa_take(at, 8);
    F->post = fa_take(at, 8);
    F->post_defer = fa_take(at, 8);
    F->comb = fa_take(at, 16);
    F->part = fa_take(at, (size_t) (4 * E / 512) * 36 + 64);   // 25 partials per block + 10 Gram + a spare row
    F->counter = (unsigned int*) fa_take_b(at, 64);
    F->xq = fa_take_b(at, (size_t) E / 32 * q8);
    for (int i = 0; i < 3; ++i) F->proj[i] = fa_take(at, DI);
    for (int i = 0; i < 3; ++i) F->conv[i] = fa_take(at, DI);
    F->fa = fa_take(at, g.kda_head_dim);
    F->ga = fa_take(at, g.kda_head_dim);
    F->beta = fa_take(at, g.n_head);
    F->g1 = fa_take(at, DI);
    F->g2 = fa_take(at, DI);
    F->gated_q = fa_take_b(at, (size_t) DI / 32 * q8);
    F->qr_raw = fa_take(at, g.q_lora);
    F->qr = fa_take(at, g.q_lora);
    F->qr_q = fa_take_b(at, (size_t) g.q_lora / 32 * q8);
    F->kv_raw = fa_take(at, g.kv_lora);
    F->ik_raw = fa_take(at, g.idx_key);
    F->ig_raw = fa_take(at, g.idx_key);
    F->iw = fa_take(at, g.idx_heads);
    F->q = fa_take(at, (size_t) g.n_head * g.qk_nope);
    F->iq = fa_take(at, (size_t) g.idx_heads * g.idx_key);
    F->score = fa_take(at, (size_t) max_pools);
    F->cells = (int*) fa_take(at, (size_t) g.n_sel_max());
    F->attn_q = fa_take_b(at, (size_t) g.n_head * g.v_head / 32 * q8);
    F->rlog = fa_take(at, g.n_expert);
    F->plog = fa_take(at, g.n_expert);
    F->alog = fa_take(at, (size_t) gf::kAhead * g.n_expert);
    F->sh_out = fa_take(at, E);
    F->sh_g = fa_take(at, FF);
    F->sh_u = fa_take(at, FF);
    F->sh_hq = fa_take_b(at, (size_t) FF / 32 * q8);
    F->hq = fa_take_b(at, (size_t) k_slots(g) * g.n_ff_exp / 32 * q8);
    F->dg = fa_take(at, g.n_ff_dense);
    F->du = fa_take(at, g.n_ff_dense);
    F->dhq = fa_take_b(at, (size_t) g.n_ff_dense / 32 * q8);
    F->head_x = fa_take(at, E);
    F->head_xq = fa_take_b(at, (size_t) E / 32 * q8);
    F->emb = fa_take(at, E);
    F->tok = (int*) fa_take_b(at, 64);
    F->n_keys = NL * g.n_expert;
    F->tab = (unsigned long long*) fa_take_b(
        at, (size_t) (2 * F->n_keys + NL * gf::kSpares) * sizeof(unsigned long long));
    F->md.tab = F->tab;
    F->md.n_keys = F->n_keys;
    F->md.scratch = (unsigned long long*) fa_take_b(at, k_slots(g) * sizeof(unsigned long long));
    F->md.fetch_src = (unsigned long long*) fa_take_b(at, k_slots(g) * sizeof(unsigned long long));
    for (int b2 = 0; b2 < 2; ++b2) {
        F->pf_buf[b2] = (unsigned long long*) fa_take_b(at, 16 * sizeof(unsigned long long));
        F->pf_n_buf[b2] = (int*) fa_take_b(at, 64);
    }
    F->md.plan_ptr = (unsigned long long*) fa_take_b(at, k_slots(g) * sizeof(unsigned long long));
    F->md.plan_w = fa_take(at, k_slots(g));
    F->md.plan_id = (int*) fa_take(at, k_slots(g));
    F->md.seq = (unsigned int*) fa_take_b(at, 64);
    F->md.wait_seq = (unsigned int*) fa_take_b(at, 64);
    F->md.cpu_part = fa_take(at, E);
    F->md.cpu_flag = (int*) fa_take_b(at, 64);
    if ((size_t) (at - (uint8_t*) F->arena) > need) {
        err = "glm fast: the activation arena overflowed its estimate";
        return false;
    }

    // ---- host-mapped routing ring + response, pinned staging for the embedding / hop / token
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, sizeof(gf::MoeRequest) * gf::kRingSize + sizeof(int), cudaHostAllocMapped) != cudaSuccess) {
        err = "glm fast: the routing ring did not allocate";
        return false;
    }
    std::memset(hp, 0, sizeof(gf::MoeRequest) * gf::kRingSize + sizeof(int));
    F->ring_h = (gf::MoeRequest*) hp;
    void* dp = nullptr;
    cudaHostGetDevicePointer(&dp, hp, 0);
    F->md.ring = dp;
    F->route_error_h = (volatile int*) (F->ring_h + gf::kRingSize);
    F->md.route_error = (volatile int*) ((gf::MoeRequest*) dp + gf::kRingSize);
    if (cudaMalloc((void**) &F->md.route_error_d, 64) != cudaSuccess ||
        cudaMemset(F->md.route_error_d, 0, 64) != cudaSuccess) {
        err = "glm fast: the route error flag did not allocate";
        return false;
    }
    if (cudaHostAlloc(&hp, gf::kCpuAnswers * sizeof(gf::MoeResponse), cudaHostAllocMapped) != cudaSuccess) {
        err = "glm fast: the routing response did not allocate";
        return false;
    }
    std::memset(hp, 0, gf::kCpuAnswers * sizeof(gf::MoeResponse));
    F->resp_h = (gf::MoeResponse*) hp;
    cudaHostGetDevicePointer(&dp, hp, 0);
    F->md.resp = dp;
    if (cudaHostAlloc((void**) &F->emb_h, (size_t) E * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &F->hop_h, (size_t) g.hc * E * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &F->tok_h, 64, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &F->tok_in_h, 64 * sizeof(int), cudaHostAllocMapped) != cudaSuccess) {
        err = "glm fast: pinned staging did not allocate";
        return false;
    }
    F->zero_copy = getenv("MANTIC_ZERO_COPY") == nullptr || std::atoi(getenv("MANTIC_ZERO_COPY")) != 0;
    if (cudaHostGetDevicePointer((void**) &F->tok_hd, F->tok_h, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &F->tok_in_d, F->tok_in_h, 0) != cudaSuccess) {
        err = "glm fast: host-mapped token buffers have no device address";
        return false;
    }
    std::memset(F->tok_h, 0, 64);
    std::memset(F->tok_in_h, 0, 64 * sizeof(int));
    // the pinned copy of token_embd (Q8_0 / Q5_K - the other types keep the host dequantizer and its copy)
    if (F->zero_copy && pack_emb_src_ != nullptr && gf::embed_rows_q_supported(pack_emb_type_, (int) g.n_embd)) {
        const size_t bytes = (size_t) g.n_vocab * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd);
        if (cudaHostAlloc((void**) &F->emb_tab_h, bytes, cudaHostAllocMapped) == cudaSuccess) {
            if (cudaHostGetDevicePointer((void**) &F->emb_tab_d, F->emb_tab_h, 0) == cudaSuccess) {
                std::memcpy(F->emb_tab_h, pack_emb_src_, bytes);
            } else {
                cudaFreeHost(F->emb_tab_h);
                F->emb_tab_h = nullptr;
            }
        } else {
            cudaGetLastError();
            F->emb_tab_h = nullptr;
        }
        if (F->emb_tab_h == nullptr)
            std::fprintf(stderr, "glm fast: token_embd (%.0f MB) did not pin: the embedding row goes through a copy\n",
                         (double) bytes / 1048576.0);
        else
            std::fprintf(stderr, "glm fast: CUDA%d zero-copy token boundary: token_embd pinned (%.0f MB), the table "
                                 "edits and the token are read and written host-mapped\n", dev_, (double) bytes / 1048576.0);
    }
    // the NextN drafter reads its token's embedding on the device: a table the GPU cannot read (IQ3_S, IQ4_XS, ...;
    // or MANTIC_ZERO_COPY=0) gets a Q8_0 copy for the drafter only - the trunk keeps its exact host row
    // (qwen4exp's draft layer, MANTIC_Q4X_MTP, the same)

    // ---- the expert pool: per-layer partitions (equal quota per layer within its size class)
    size_t blob_max = 0;
    int n_moe = 0;
    for (int il = l0_; il < lt_; ++il)
        if (F->L[(size_t) il].moe) {
            blob_max = std::max(blob_max, F->L[(size_t) il].blob);
            ++n_moe;
        }
    F->lp.assign((size_t) NL, FastState::LayerPool{});
    F->slot_of.assign((size_t) NL * g.n_expert, -1);
    if (n_moe > 0) {
        // the scratch slots: a fetched expert that found no spare lands here (one per routed entry)
        const size_t sstride = (blob_max + 255u) & ~(size_t) 255u;
        if (cudaMalloc(&F->scratch, (size_t) k_slots(g) * sstride) != cudaSuccess) {
            err = "glm fast: the scratch slots did not allocate";
            return false;
        }
        {
            std::vector<unsigned long long> sp((size_t) k_slots(g));
            for (int i = 0; i < k_slots(g); ++i) sp[(size_t) i] = (unsigned long long) (F->scratch + (size_t) i * sstride);
            cudaMemcpy(F->md.scratch, sp.data(), sp.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice);
        }
        // the batched prompt path: its sizes (it borrows the pool's tail, see below); qwen35moe has none yet (its
        // prompts go through the token path)
        if (!prefill_setup(err)) return false;
        // DSpark (MANTIC_DS4_DSPARK): the drafter's weights and expert cache before the pool takes what is left
        if (!dspark_load(err)) return false;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        {
            const double G = 1073741824.0, used = (double) (total_b - free_b);
            const double known = (double) (w_arena_bytes_ + state_bytes_ + sc_bytes_ + F->arena_bytes + 8 * sstride);
            std::fprintf(stderr, "glm fast: CUDA%d VRAM before the expert pool: %.2f of %.2f GB in use - dense weights %.2f, "
                                 "state/KV (%lld ctx) %.2f, activations %.2f, other (context, MTP, scratch, prompt path) "
                                 "%.2f\n", dev_, used / G, (double) total_b / G, (double) w_arena_bytes_ / G,
                         (long long) max_ctx_, (double) state_bytes_ / G,
                         (double) (sc_bytes_ + F->arena_bytes + 8 * sstride) / G, (used - known) / G);
        }
        // headroom: the context's own growth is already allocated (state arena); see default_reserve_mb
        const size_t reserve = fast::vram_reserve_bytes(F->unified_memory ? 1024 : fast::default_reserve_mb(total_b));
        size_t avail = fast::expert_pool_budget(false, free_b, 0, reserve, 0, 0);
        // (the conversations' reserved rows, where the free memory above does not show them yet: dsv41_alloc)
        avail = avail > pool_reserve_unseen_ ? avail - pool_reserve_unseen_ : 0;
        if (getenv("MANTIC_POOL_GB")) avail = std::min(avail, fast::env_gib("MANTIC_POOL_GB"));
        // MANTIC_VRAM_GB=<n>: behave like a card with n GB - the cap counts everything this process already
        // holds on the device (context, dense weights, state, arenas), so the pool gets what such a card would have
        if (getenv("MANTIC_VRAM_GB")) {
            const size_t cap = fast::env_gib("MANTIC_VRAM_GB");
            const size_t used = total_b - free_b;
            const size_t room = cap > used + reserve ? cap - used - reserve : 0;
            std::fprintf(stderr, "glm fast: CUDA%d VRAM cap %.1f GB: %.2f GB already in use, %.2f GB left for experts\n",
                         dev_, (double) cap / 1073741824.0, (double) used / 1073741824.0, (double) room / 1073741824.0);
            avail = std::min(avail, room);
        }
        // a layer's slot stride: MMQ-addressable (fast::expert_stride), so the prompt path multiplies the pool
        // partition in place
        const auto slot_stride = [&](int il) {
            const auto& Ly = F->L[(size_t) il];
            return fast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type);
        };
        // every layer gets the same number of slots: avail / sum(blob over layers)
        size_t blob_sum = 0;
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) blob_sum += F->L[(size_t) il].blob;
        int per = (int) std::min<size_t>((size_t) g.n_expert, avail / std::max<size_t>(1, blob_sum));
        // keep a whole number of 256-byte-aligned blobs
        while (per > 0) {
            size_t tot = 0;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe) tot += (size_t) per * slot_stride(il);
            if (tot <= avail) break;
            --per;
        }
        size_t stride_sum = 0;
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) stride_sum += slot_stride(il);
        // THE FLOOR (issue #23): a route's experts need not all fit.  A miss lands in a spare slot or, with none free,
        // in its own scratch slot (one a routed entry: fast.cu's route), and the CPU lane computes its share from
        // RAM - so the pool may run below top-k: the spares and one resident at least.  An 8 GB RTX A2000 ran
        // GLM-5.3-Flash Maya-S-v2 with 6 slots of a route's 8, KL 0 against itself.  Such a pool misses most of a
        // route and refills its spares every token - a lighter dense pack is the better fix (docs/SMALL-VRAM.md), and
        // the refusal says how much is short.  MANTIC_POOL_FLOOR=<slots> moves the floor (1..)
        static const int pool_floor = [] {
            const char* v = getenv("MANTIC_POOL_FLOOR");
            return v != nullptr ? std::max(1, std::atoi(v)) : gf::kSpares + 1;
        }();
        const auto short_mb = [&](int slots) {   // MB of VRAM short of `slots` a layer
            const size_t need = (size_t) slots * stride_sum;
            return (unsigned long long) ((need > avail ? need - avail : 0) + 1048575) >> 20;
        };
        if (per < pool_floor) {
            char buf[640];
            std::snprintf(buf, sizeof buf,
                          "glm fast: not enough VRAM for the expert pool: %d slots per layer, %d at least (%llu MB short; "
                          "a whole route's %d slots: %llu MB short) - a smaller --max-context, --kv q4_0 or a lighter "
                          "dense pack (tools/requant_dense.py IQ4_XS, docs/SMALL-VRAM.md) frees it",
                          per, pool_floor, short_mb(pool_floor), g.n_exp_used, short_mb(g.n_exp_used));
            err = buf;
            return false;
        }
        if (per < g.n_exp_used)
            std::fprintf(stderr, "glm fast: CUDA%d the expert pool holds %d slots a layer, below a route's %d: the rest "
                                 "of every route runs from the scratch slots and the CPU lane (%llu MB more VRAM would "
                                 "hold a route; docs/SMALL-VRAM.md)\n", dev_, per, g.n_exp_used, short_mb(g.n_exp_used));
        // THE TAIL: every slot a layer has above what it keeps from a prompt (prefill_keep: a route, the spares and
        // 2), laid out by rows as one region after the main segments.  The prompt path borrows it from its START -
        // its buffers while a prompt runs, expert slots the rest of the time - and the conversations' attention-cache
        // rows take its memory from its END as they grow and give it back when they leave (cache.cu: elastic_sync).
        // So nothing was allocated for conversations before the pool: it has all the VRAM there is until they exist.
        int k_extra = 0;
        const auto tail_slots = [&](size_t bytes) {
            return (int) ((bytes + stride_sum - 1) / std::max<size_t>(1, stride_sum));
        };
        prefill_fit_pool(per);
        const int keep = prefill_keep();   // (prefill_setup: a route, the spares and 2 - or the small keep, #23)
        if (pf_ != nullptr) {
            int k_lend = tail_slots(prefill_borrow_bytes());
            // (the prestage buffer is the part that can shrink: to what the pool can lend, else none)
            const int k_max = per - keep;
            if (k_lend > k_max && k_max > 0) k_lend = tail_slots(prefill_trim_prestage((size_t) k_max * stride_sum));
            // (a prompt runs alone - no decode beside it, unlike the vision encoder's lending below - so its main
            // slots need little more than one route's experts and the spares)
            if (per - k_lend < keep) {
                std::fprintf(stderr, "glm prefill: CUDA%d the pool (%d slots/layer) cannot lend %zu MB - token by token\n",
                             dev_, per, prefill_borrow_bytes() >> 20);
                prefill_destroy();
            }
        }
        k_extra = std::max(0, per - prefill_keep());
        {
            // ... and it backs one conversation of max_ctx at least: a pool too small for that with the keep gives
            // the rows from its main slots, down to the floor
            const int k_ctx = tail_rows_min(stride_sum);
            if (k_extra < k_ctx) k_extra = std::min(k_ctx, per - pool_floor);
            if (k_extra < k_ctx) {
                char buf[400];
                std::snprintf(buf, sizeof buf,
                              "glm fast: not enough VRAM for the expert pool and one conversation of %lld tokens: %d slots "
                              "per layer, %d of them for its rows and %d at least beside them (%llu MB short) - a smaller "
                              "--max-context or a lighter dense pack (docs/SMALL-VRAM.md) frees it",
                              (long long) max_ctx_, per, k_ctx, pool_floor, short_mb(k_ctx + pool_floor));
                err = buf;
                return false;
            }
        }
        // the slots PER LAYER: uniform, or - with the pack's expert_counts.txt (tools/expert_prior.py) - by routing
        // share: every layer gets a floor, then each further slot goes to the layer whose next-most-routed expert serves
        // the largest share of its lookups (early layers spread their routing wide and gain the most).
        // MANTIC_UNIFORM_SLOTS=1 keeps the uniform split (A/B).
        std::vector<int> nsl((size_t) NL, 0);
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) nsl[(size_t) il] = per;
        // When the APU can hold every expert, keep exactly that many slots in each
        // layer rather than spending the capped budget on uneven partitions/spares.
        if (getenv("MANTIC_UNIFORM_SLOTS") == nullptr && !(F->unified_memory && per == g.n_expert)) {
            std::vector<std::vector<double>> share((size_t) NL);
            std::ifstream cf(expert_counts_path(pack_dir_));
            std::string line;
            while (std::getline(cf, line)) {
                std::istringstream ss(line);
                int il = -1;
                ss >> il;
                if (il < l0_ || il >= lt_ || !F->L[(size_t) il].moe) continue;
                std::vector<double> c;
                double v = 0, tot_c = 0;
                while (ss >> v) {
                    c.push_back(v);
                    tot_c += v;
                }
                if (tot_c <= 0) continue;
                std::sort(c.rbegin(), c.rend());
                for (double& x : c) x /= tot_c;
                share[(size_t) il] = std::move(c);
            }
            // a layer the counts do not cover (the NextN block) takes the mean profile of the others
            {
                std::vector<double> mean;
                int nm = 0;
                for (int il = l0_; il < lt_; ++il) {
                    const auto& sh = share[(size_t) il];
                    if (sh.empty()) continue;
                    if (mean.size() < sh.size()) mean.resize(sh.size(), 0.0);
                    for (size_t j = 0; j < sh.size(); ++j) mean[j] += sh[j];
                    ++nm;
                }
                if (nm > 0) {
                    for (double& x : mean) x /= nm;
                    for (int il = l0_; il < lt_; ++il)
                        if (F->L[(size_t) il].moe && share[(size_t) il].empty()) share[(size_t) il] = mean;
                }
            }
            bool all = true;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe && share[(size_t) il].empty()) all = false;
            if (all) {
                const int cap = g.n_expert + gf::kSpares;
                // the floor: a route's experts, the spares and the lendable tail, +16 when the budget has room for
                // it (a 24 GB card running the whole model has ~30 slots a layer: the +16 floor alone overran it)
                // (a pool below the floor - issue #23 - gives every layer what it has: per)
                const int need = g.n_exp_used + gf::kSpares + k_extra;
                const int fl = std::min({cap, per, std::max(need, std::min(per, need + 16))});
                size_t used = 0;
                for (int il = l0_; il < lt_; ++il)
                    if (F->L[(size_t) il].moe) {
                        nsl[(size_t) il] = fl;
                        used += (size_t) fl * slot_stride(il);
                    }
                // the value of layer l's next slot: the routing share of its next expert (spares past the 288th serve none)
                const auto gain = [&](int il) {
                    const auto& sh = share[(size_t) il];
                    const int j = nsl[(size_t) il] - gf::kSpares;
                    return (j >= 0 && j < (int) sh.size()) ? sh[(size_t) j] : 0.0;
                };
                for (;;) {
                    int best = -1;
                    double bg = -1.0;
                    for (int il = l0_; il < lt_; ++il) {
                        if (!F->L[(size_t) il].moe || nsl[(size_t) il] >= cap) continue;
                        if (used + slot_stride(il) > avail) continue;
                        const double gv = gain(il);
                        if (gv > bg) {
                            bg = gv;
                            best = il;
                        }
                    }
                    if (best < 0) break;
                    ++nsl[(size_t) best];
                    used += slot_stride(best);
                }
            }
        }
        size_t tot = 0, xtot = 0;
        int nmin = INT32_MAX, nmax = 0;
        for (int il = l0_; il < lt_; ++il)
            if (F->L[(size_t) il].moe) {
                tot += (size_t) nsl[(size_t) il] * slot_stride(il);
                xtot += (size_t) k_extra * slot_stride(il);
                nmin = std::min(nmin, nsl[(size_t) il]);
                nmax = std::max(nmax, nsl[(size_t) il]);
            }
        // the main slots in one allocation - or, where the driver caps a single allocation below them (Windows gives
        // a 160 GiB APU carve-out in blocks of at most ~96 GiB), in several, each holding whole layers: a layer's
        // slots are addressed from its own base (P.base), never across layers
        std::vector<uint8_t*> segs;
        std::vector<int> seg_of((size_t) NL, 0);
        const size_t main_bytes = tot - xtot;
        if (uint8_t* one = nullptr; cudaMalloc(&one, main_bytes) == cudaSuccess) {
            segs.push_back(one);
        } else {
            cudaGetLastError();
            size_t layer_max = 0;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe)
                    layer_max = std::max(layer_max, (size_t) (nsl[(size_t) il] - k_extra) * slot_stride(il));
            for (size_t cap = main_bytes / 2; segs.empty() && cap >= layer_max && layer_max > 0; cap /= 2) {
                std::vector<size_t> sizes(1, 0);
                for (int il = l0_; il < lt_; ++il) {
                    if (!F->L[(size_t) il].moe) continue;
                    const size_t lb = (size_t) (nsl[(size_t) il] - k_extra) * slot_stride(il);
                    if (sizes.back() > 0 && sizes.back() + lb > cap) sizes.push_back(0);
                    sizes.back() += lb;
                    seg_of[(size_t) il] = (int) sizes.size() - 1;
                }
                for (size_t sz : sizes) {
                    uint8_t* p = nullptr;
                    if (cudaMalloc(&p, sz) != cudaSuccess) {
                        cudaGetLastError();
                        for (uint8_t* q : segs) cudaFree(q);
                        segs.clear();
                        break;
                    }
                    segs.push_back(p);
                }
            }
            if (!segs.empty())
                std::fprintf(stderr, "glm fast: CUDA%d one allocation of %.2f GB did not allocate: the expert pool is in "
                                     "%zu\n", dev_, (double) main_bytes / 1073741824.0, segs.size());
        }
        // the tail: on the device memory map where the model has one (its granules change places with the
        // conversations' rows), else plain memory
        if (!segs.empty() && xtot > 0) {
            std::string why;
            if (vmap_) F->xpool = tail_setup(stride_sum, k_extra, why);
            else if (cudaMalloc(&F->xpool, xtot) != cudaSuccess) cudaGetLastError();
            if (F->xpool == nullptr) {
                for (uint8_t* q : segs) cudaFree(q);
                segs.clear();
                if (!why.empty()) std::fprintf(stderr, "%s\n", why.c_str());
            }
        }
        if (segs.empty()) {
            err = "glm fast: the expert pool (" + std::to_string(tot >> 20) + " MB) did not allocate";
            return false;
        }
        F->pool = segs[0];
        F->pool_more.assign(segs.begin() + 1, segs.end());
        F->pool_bytes = tot;
        F->xpool_bytes = xtot;
        uint8_t* b = F->pool;
        int cur_seg = 0;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            auto& P = F->lp[(size_t) il];
            const int nl = nsl[(size_t) il];
            if (seg_of[(size_t) il] != cur_seg) b = segs[(size_t) (cur_seg = seg_of[(size_t) il])];
            P.stride = slot_stride(il);
            P.n = nl;
            P.n_main = nl - k_extra;
            P.base = b;
            P.key.assign((size_t) nl, -1);
            P.tick.assign((size_t) nl, 0);
            P.st.assign((size_t) nl, FastState::kFree);
            b += (size_t) P.n_main * P.stride;
            F->pool_slots += nl;
        }
        // (the tail by rows: slot j of every layer side by side, a layer's slot at the same offset in each row)
        uint8_t* xregion = F->xpool;
        {
            size_t xoff = 0;
            for (int il = l0_; il < lt_; ++il) {
                if (!F->L[(size_t) il].moe) continue;
                auto& P = F->lp[(size_t) il];
                P.xbase = xregion != nullptr ? xregion + xoff : nullptr;
                P.xstride = stride_sum;
                xoff += P.stride;
            }
        }
        if (pf_ != nullptr && !prefill_bind(xregion, xtot, err)) return false;
        // what the conversations may hold of it: all but the rows a 4,096-token prompt chunk needs
        if (!tail_budget(prefill_floor_rows(4096), err)) return false;
        prefill_fit_now(true);
        F->cnt.assign((size_t) NL * g.n_expert, 0);
        F->usage.assign((size_t) NL * g.n_expert, 0);
        F->pred_of.assign((size_t) NL, std::array<int, 8>{-1, -1, -1, -1, -1, -1, -1, -1});
        std::fprintf(stderr, "glm fast: CUDA%d layers [%d,%d) expert pool %.2f GB, %d-%d slots/layer (%lld total)\n",
                     dev_, l0_, l1_, (double) tot / 1073741824.0, nmin, nmax, (long long) F->pool_slots);
        if (const char* dv = getenv("MANTIC_DEFER"); dv != nullptr && std::atoi(dv) != 0 && !F->abl_full) {
            // (a layer split: each part defers within its own layers - its last layer waits for its own part, as
            // the trunk's last layer does, and the next part's first layer has nothing to add)
            F->defer = true;
            std::fprintf(stderr, "glm fast: CUDA%d expert deferral on (MANTIC_DEFER): the CPU lane's part of a layer joins "
                                 "the residual one layer late%s\n", dev_,
                         n_parts_ > 1 ? " (a split: each part's last layer waits for its own)" : "");
        }
        if (getenv("MANTIC_TIMING") != nullptr) {
            std::string sl;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe) sl += std::to_string(il) + ":" + std::to_string(nsl[(size_t) il]) + " ";
            std::fprintf(stderr, "glm fast: CUDA%d slots per layer %s\n", dev_, sl.c_str());
        }

        // the model's clean page cache goes first (once): the experts are read with O_DIRECT, so it never serves the
        // engine, and on a 2-socket host it fills one node - MPOL_INTERLEAVE then falls back instead of reclaiming
        // (49 GB of the GGUF cached on node 1 left a 100 GB tier 78% on node 0: the CPU lane read one node's
        // controllers, ~60 instead of ~92 GB/s).  Pages some process still maps stay.  MANTIC_DROP_CACHE=0 keeps it.
#ifdef __linux__   // (numa_nodes() is empty elsewhere; posix_fadvise is POSIX)
        {
            static bool dropped = false;
            const char* dc = getenv("MANTIC_DROP_CACHE");
            if (!dropped && (dc == nullptr || std::atoi(dc) != 0) && numa_nodes().size() >= 2) {
                dropped = true;
                for (const Shard& sh : pack_shards_)
                    if (sh.fd >= 0) posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
            }
        }
#endif
        // ---- the RAM tier: one pinned arena per blob size class, slots in proportion to the class's
        //      share of this half's expert bytes NOT already held by the VRAM pool
        F->layer_rc.assign((size_t) NL, -1);
        F->ram_of.assign((size_t) NL * g.n_expert, -1);
        F->left.assign((size_t) NL * g.n_expert, 0);
        std::vector<size_t> cls_stride;
        std::vector<double> cls_weight;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            const size_t st = (F->L[(size_t) il].blob + 4095u) & ~(size_t) 4095u;
            int c = -1;
            for (size_t k = 0; k < cls_stride.size(); ++k)
                if (cls_stride[k] == st) c = (int) k;
            if (c < 0) {
                c = (int) cls_stride.size();
                cls_stride.push_back(st);
                cls_weight.push_back(0.0);
            }
            F->layer_rc[(size_t) il] = c;
            // (the experts its main slots cannot hold: the pool's lendable tail counts as not held - a prompt
            // borrows it, and the experts there go to RAM meanwhile, prefill_lend)
            cls_weight[(size_t) c] +=
                (double) std::max(2, g.n_expert - F->lp[(size_t) il].n_main + gf::kSpares + 2 + F->ram_slack) * (double) st;
        }
        double wsum = 0;
        for (double w : cls_weight) wsum += w;
        int64_t budget = ram_budget_;
        const bool staging_only = fast::minimal_ram_tier(F->unified_memory, nmin >= g.n_expert,
                                                           ram_budget_ >= 0 || getenv("MANTIC_RAM_GB") != nullptr);
        if (staging_only) {
            // Decode misses and pool-tail lending still need landing slots. Keep
            // only the existing per-class floor; do not duplicate the expert cache.
            budget = 0;
            std::fprintf(stderr, "glm fast: HIP%d all experts fit in the GPU pool; RAM tier is staging only\n", dev_);
        }
        // the whole machine's budget is measured ONCE (the first half's pinning would shrink what the second
        // half sees): MemAvailable minus headroom for the OS, the server and the page cache the disk reads go
        // through; MANTIC_RAM_GB pins it.  Each half takes its share of the MoE layers still unserved,
        // and whatever a half cannot use (its experts already fit) passes on to the next half.
        // The later parts' prompt path pins after this measurement (their token rows and landing ring, and the rows a
        // middle part hands on), and that came out of the headroom: one part's staging fits in it (two GPUs: 2x V100,
        // as v1.0.30), three parts' did not and froze a Linux desktop (#77).  What a third part on adds is set aside
        // here (estimated from this part's own sizes), and each later part measures again and leaves at least half
        // the headroom free.
        static int64_t total = -1, remaining = -1;
        static int remaining_layers = 0;
        const auto pinned_pf = prefill_pinned();
        const int later = n_parts_ - 1 - part_;   // the parts that start after this one
        const int64_t unseen_pf = (int64_t) std::max(0, later - 1) * (int64_t) pinned_pf.staging +
                                  (int64_t) std::max(0, later - 1) * (int64_t) pinned_pf.hop;
        const double head_gb = fast::ram_headroom_gb(F->unified_memory);
        const int64_t head_b = (int64_t) (head_gb * 1073741824.0);
        // the disk staging pinned after the tier (one set of max(8, k) experts per in-flight route, below)
        const int64_t stage_b = (int64_t) std::max(8, g.n_exp_used) * gf::kCpuAnswers *
                                (int64_t) ((blob_max + 255u) & ~(size_t) 255u);
        const bool fixed_ram = getenv("MANTIC_RAM_GB") != nullptr;
        if (budget < 0) {
            if (total < 0) {
                if (const char* rg = getenv("MANTIC_RAM_GB")) {
                    total = (int64_t) (std::atof(rg) * 1073741824.0);
                } else {
                    int64_t avail_kb = 0;
                    if (FILE* mf = std::fopen("/proc/meminfo", "r")) {
                        char line[256];
                        while (std::fgets(line, sizeof line, mf))
                            if (std::sscanf(line, "MemAvailable: %lld kB", (long long*) &avail_kb) == 1) break;
                        std::fclose(mf);
                    }
                    total = std::max<int64_t>(0, avail_kb * 1024 - head_b - unseen_pf - stage_b);
                    // and at most 73% of the RAM (MANTIC_RAM_FRAC; Linux, a discrete card): MemAvailable less
                    // 6 GB pinned 82 of 94 GB for DeepSeek V4.1 (its experts outgrow the RAM) and the disk staging
                    // then did not allocate; on that box 67-68 GB pinned ran for days and 73.9 GB thrashed (an 8K
                    // prompt 301 s instead of 11) - the page cache the Engram tables and the shards go through
                    // needs the room
                    // (a value of 1.0 or more would lift the cap - the thrash case itself: a discrete card's is held
                    // to 0.95; a unified-memory APU has no cap unless one is set)
                    const double frac = mantic::core::env_num("MANTIC_RAM_FRAC", F->unified_memory ? 1.0 : 0.73,
                                                              0.05, F->unified_memory ? 1.0 : 0.95);
                    if (const int64_t mt = mem_total(); mt > 0 && frac < 1.0)
                        total = std::min<int64_t>(total, std::max<int64_t>(0, (int64_t) ((double) mt * frac) - stage_b));
                }
                remaining = total;
                remaining_layers = g.n_layers - g.dense_lead + (getenv("MANTIC_NO_MTP") ? 0 : g.nextn);
            }
            // the last half takes everything left (one device: the NextN block, counted above, is not loaded)
            budget = l1_ >= g.n_layers ? remaining
                                       : std::min<int64_t>(remaining, (int64_t) ((double) remaining * (double) n_moe /
                                                                                 (double) std::max(1, remaining_layers)));
            // a later part: no more than is free now, less what is still to come and half the headroom
            if (part_ > 0 && !fixed_ram) {
                const int64_t now = avail_ram_now();
                if (now > 0) budget = std::min<int64_t>(budget, std::max<int64_t>(0, now - head_b / 2 - unseen_pf));
            }
        }
        // DSpark's VRAM came out of the expert pool, and the tier would pin those experts instead: on a 94 GB machine
        // 73.9 GB pinned instead of 67.4 left 13 GB free, an 8K prompt took 301 s instead of 11 and the decode ran at
        // 1.6 tok/s (the same without the drafter and a pool as small).  The tier keeps its size without the drafter;
        // the coldest experts come from the disk (0.01 reads a token in the decode)
        if (dsp_ != nullptr && !fixed_ram && budget > 0) {
            const int64_t keep = std::max<int64_t>(0, (int64_t) wsum - (int64_t) dspark_vram_bytes());
            if (budget > keep) {
                std::fprintf(stderr, "glm fast: CUDA%d RAM tier without the %.2f GB the DSpark drafter took from the pool "
                                     "(those experts read from the disk)\n", dev_,
                             (double) dspark_vram_bytes() / 1073741824.0);
                budget = keep;
            }
        }
        F->rc.assign(cls_stride.size(), FastState::RamClass{});
        for (size_t c = 0; c < cls_stride.size() && wsum > 0; ++c) {
            auto& R = F->rc[c];
            R.stride = cls_stride[c];
            int64_t n = (int64_t) ((double) budget * cls_weight[c] / wsum / (double) R.stride);
            n = std::max<int64_t>(n, 16);   // a floor so a miss always has somewhere to land
            // never more than the experts of the class that the VRAM pool does not hold, plus the free slots
            // fast_boundary keeps per class for disk reads and reads ahead.  When the pool holds every expert (a big
            // card: 288 of 288 slots a layer, or a split across many GPUs) that is a few spares' worth - below the floor
            // for a class of one layer (the NextN block), which then never allocated and stopped the start ("did not
            // allocate")
            const int64_t cap = std::max<int64_t>(1, (int64_t) (cls_weight[c] / (double) R.stride)) + 16;
            n = std::min<int64_t>(n, cap);
            const int64_t least = std::min<int64_t>(16, cap);   // the floor, or the whole cap when that is smaller
            void* p = nullptr;
            if (ram_thp()) {   // the shards' page cache (the experts are read O_DIRECT; Engram has its row cache) ->
                for (auto& sh : pack_shards_)   // free 2 MB blocks for the tier's huge pages
                    if (sh.fd >= 0) posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            while (n >= least) {
                if ((p = numa_pinned((size_t) n * R.stride)) != nullptr) {   // (over every socket: numa_pinned)
                    R.registered = true;
                    break;
                }
                if (cudaHostAlloc(&p, (size_t) n * R.stride, cudaHostAllocPortable) == cudaSuccess) break;
                cudaGetLastError();
                p = nullptr;
                n = (n > least && n * 7 / 8 < least) ? least : n * 7 / 8;
            }
            if (p == nullptr) {
                err = "glm fast: the pinned RAM tier did not allocate";
                return false;
            }
            // (an APU whose pool holds every expert keeps a staging-only tier: no expert is outside VRAM to hold)
            if (F->ram_resident && !staging_only && n < cap) {
                err = "glm fast: --glm-ram-resident: the RAM tier cannot hold every non-VRAM expert (class " +
                      std::to_string(c) + ": " + std::to_string(n) + " of " + std::to_string(cap) +
                      " slots pinned; raise MANTIC_RAM_GB, its headroom, or lower --max-context)";
                return false;
            }
            R.base = (uint8_t*) p;
            R.n = (int) n;
            R.key.assign((size_t) n, -1);
            R.st.assign((size_t) n, FastState::kRFree);
            R.tick.assign((size_t) n, 0);
            F->ram_bytes += (size_t) n * R.stride;
        }
        if (!staging_only && ram_budget_ < 0 && remaining >= 0) {
            remaining = std::max<int64_t>(0, remaining - (int64_t) F->ram_bytes);
            remaining_layers -= n_moe;
        }
        // pinned memory cannot be swapped out: say so when what is left free is short of the headroom
        if (!staging_only && !fixed_ram && ram_budget_ < 0) {
            const int64_t left = avail_ram_now();
            if (left > 0 && left - unseen_pf < head_b / 2)
                std::fprintf(stderr, "glm fast: WARNING - CUDA%d: %.1f GB of RAM free after its RAM tier, and the prompt "
                                     "path still pins up to %.1f GB: if the system swaps or stalls, set "
                                     "MANTIC_RAM_GB lower\n", dev_, (double) left / 1073741824.0,
                             (double) unseen_pf / 1073741824.0);
        }
        int64_t ram_slots = 0;
        for (auto& R : F->rc) ram_slots += R.n;
        std::fprintf(stderr, "glm fast: CUDA%d RAM tier %.2f GB pinned, %lld slots\n", dev_,
                     (double) F->ram_bytes / 1073741824.0, (long long) ram_slots);
        if (F->ram_resident)
            std::fprintf(stderr, "glm fast: CUDA%d RAM-resident mode: every non-VRAM expert gets a slot (+%d slack/layer); disk evictions are OFF\n",
                         dev_, F->ram_slack);
        // the prompt path's lend cap (Strata's, from the share of the expert bytes held pinned), now that it is known
        if (pf_ != nullptr) {
            double held = (double) F->ram_bytes, all = 0;
            for (int il = l0_; il < lt_; ++il)
                if (F->L[(size_t) il].moe) {
                    const auto& P = F->lp[(size_t) il];
                    all += (double) g.n_expert * (double) P.stride;
                    held += (double) std::min(g.n_expert, P.n) * (double) P.stride;
                }
            prefill_settle(all > 0 ? std::min(1.0, held / all) : 1.0);
            prefill_fit_now(true);   // (the chunk the whole tail lends is settled: the measure of what follows)
        }
        for (int ub = 0; ub < 2; ++ub)
            if (cudaHostAlloc((void**) &F->upd_key_h[ub], FastState::kMaxUpd * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostAlloc((void**) &F->upd_val_h[ub], FastState::kMaxUpd * sizeof(unsigned long long),
                              cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &F->upd_key_hd[ub], F->upd_key_h[ub], 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &F->upd_val_hd[ub], F->upd_val_h[ub], 0) != cudaSuccess ||
                cudaMalloc((void**) &F->upd_key_d[ub], FastState::kMaxUpd * sizeof(int)) != cudaSuccess ||
                cudaMalloc((void**) &F->upd_val_d[ub], FastState::kMaxUpd * sizeof(unsigned long long)) != cudaSuccess ||
                cudaEventCreateWithFlags(&F->upd_ev[ub], cudaEventDisableTiming) != cudaSuccess) {
                err = "glm fast: the table update buffers did not allocate";
                return false;
            }
        F->upd_at.assign((size_t) (2 * F->n_keys + NL * gf::kSpares), 0);
        F->upd_gen.assign(F->upd_at.size(), 0u);
        // disk reads: three slices per expert in parallel; pinned staging for when the RAM tier has no free slot
        F->workers.reset(new Workers(8));
        // (fast_warm streams 8 at a time; the service's disk misses take a set of 8 per in-flight route, by its seq
        // modulo kCpuAnswers - a verify window has several routes of a layer answered before the device reads them)
        F->stage.assign((size_t) std::max(8, g.n_exp_used) * gf::kCpuAnswers, nullptr);
        for (auto& sbuf : F->stage)
            if (cudaHostAlloc((void**) &sbuf, sstride, cudaHostAllocPortable) != cudaSuccess) {
                err = "glm fast: pinned disk staging did not allocate";
                return false;
            }
        // LOOKAHEAD: the predictions per layer, a load state per RAM slot, and the reader threads
        if (const char* ah = getenv("MANTIC_AHEAD")) F->n_ahead = std::max(0, std::min(gf::kAhead, std::atoi(ah)));
        if (g.n_expert > 512) F->n_ahead = 0;
        const char* ahr = getenv("MANTIC_AHEAD_READ");
        F->ahead_read = F->n_ahead > 0 && (ahr == nullptr || std::atoi(ahr) != 0);
        const char* dl = getenv("MANTIC_DISK_LANE");
        F->disk_lane = dl != nullptr && std::atoi(dl) != 0;
        const char* da = getenv("MANTIC_DISK_ADAPT");
        F->disk_adapt = F->disk_lane && da != nullptr && std::atoi(da) != 0;
        const char* sf = getenv("MANTIC_STREAM_FETCH");
        F->stream_fetch = sf == nullptr || std::atoi(sf) != 0;
        // at most 10: a streamed expert's ready word has a bit per part and chunk (3 x 10 = 30 of 32; 16 set bits
        // past 31 - the device copied chunks that had not landed, and the routes read garbage)
        const char* rc = getenv("MANTIC_READ_CHUNKS");
        F->read_chunks = std::max(1, std::min(10, rc ? std::atoi(rc) : 8));
        std::array<std::array<short, gf::kMaxK>, gf::kAhead> none;
        for (auto& r : none) r.fill(-1);
        F->ah_pred.assign((size_t) NL, none);
        for (auto& R : F->rc) {
            F->rload.emplace_back(new std::atomic<uint64_t>[(size_t) R.n]);
            for (int s = 0; s < R.n; ++s) F->rload.back()[(size_t) s].store(0);
        }
        {   // the RAM fill (fast_boundary step 4b): off unless MANTIC_RAM_FILL asks for it
            const char* rf = getenv("MANTIC_RAM_FILL");
            F->ram_fill = rf != nullptr ? std::max(0, std::atoi(rf)) : 0;
            const char* rm = getenv("MANTIC_RAM_FILL_MARGIN");
            F->ram_fill_margin = (uint32_t) (rm != nullptr ? std::max(0, std::atoi(rm)) : 4);
            if (F->ram_resident) F->ram_fill = 0;
            if (F->ram_fill > 0)
                std::fprintf(stderr, "glm fast: CUDA%d RAM fill: up to %d of the most routed disk-only experts a token "
                                     "read into the RAM tier (MANTIC_RAM_FILL)\n", dev_, F->ram_fill);
        }
        if (F->ahead_read || F->ram_fill > 0)
            for (int i = 0; i < 2; ++i) F->ah_th.emplace_back([this] { fast_ahead_reader(); });
        const char* wv = getenv("MANTIC_WARM");
        // (the setup's zeroing and uploads ran on the legacy stream: done before the warm-up's kernels on the
        //  non-blocking streams read them)
        cudaStreamSynchronize(0);
        if ((wv == nullptr || std::atoi(wv) != 0) && !fast_warm(err)) return false;
        // RAM-resident mode is all-or-nothing: after the warm, every expert must be in VRAM or the RAM tier -
        // one that fits neither would be read from disk at runtime (MANTIC_WARM=0 fills on demand: no check)
        if (F->ram_resident && (wv == nullptr || std::atoi(wv) != 0)) {
            int uncovered = 0, total = 0;
            for (int il = l0_; il < lt_; ++il) {
                if (!F->L[(size_t) il].moe) continue;
                total += g.n_expert;
                for (int e = 0; e < g.n_expert; ++e) {
                    const size_t key = (size_t) il * g.n_expert + e;
                    uncovered += F->slot_of[key] < 0 && F->ram_of[key] < 0;
                }
            }
            if (uncovered > 0) {
                err = "glm fast: --glm-ram-resident: " + std::to_string(uncovered) +
                      " experts fit neither tier after the warm - raise MANTIC_RAM_GB or lower --max-context";
                return false;
            }
            std::fprintf(stderr, "glm fast: CUDA%d RAM-resident verified: all %d experts are in VRAM or pinned RAM\n",
                         dev_, total);
        }
        if (!fast_cpu_lane_setup(err)) return false;
        F->svc = std::thread([this] { fast_service(); });
        fast::pin_thread(F->svc.native_handle(), F->cpu_pin);   // (the CPU lane's last worker: on its pool's node)
    }
    // Lazily allocate the opt-in tier after Prefill, so it cannot change the primary pool or prompt buffers.
    if (const char* helper = getenv("MANTIC_EXPERT_HELPER"); helper && std::strcmp(helper, "0") != 0) {
        char* end = nullptr;
        const long device = std::strtol(helper, &end, 10);
        const char* cap = getenv("MANTIC_EXPERT_HELPER_GIB");
        char* cap_end = nullptr;
        const double gib = cap ? std::strtod(cap, &cap_end) : 13.0;
        const char* reason = nullptr;
        if (end == helper || *end || device < 0 || device > INT_MAX ||
            (cap && (cap_end == cap || *cap_end)) || !std::isfinite(gib) || gib < 0.25 || gib > 128)
            reason = "invalid device or VRAM budget";
        else if (!g.v41 || n_parts_ != 1 || l0_ != 0 || l1_ != g.n_layers)
            reason = "requires an unsplit DeepSeek V4.1 native pack";
        else if (!F->cpu_pool || !F->cpu_plan || F->igpu_experts)
            reason = "requires the CPU lane without an iGPU lane";
        if (reason) std::fprintf(stderr, "expert helper disabled: %s; using the existing lane\n", reason);
        else {
            // MANTIC_EXPERT_HELPER_SAME_GPU=1 (debug): the helper on this GPU - checks its answers on one GPU
            const char* same = getenv("MANTIC_EXPERT_HELPER_SAME_GPU");
            const int hd = same && std::strcmp(same, "0") != 0 ? dev_ : (int) device;
            F->expert_helper = std::make_unique<ExpertHelper>(hd, (size_t) (gib * 1073741824.0));
        }
    }
    return true;
}

// MANTIC_EXPERT_HELPER_PROMOTE=N (#24): a helper-owned expert routed N times (the aged route count) may still be
// promoted into VRAM, one a route into a free spare, so the VRAM tier keeps adapting during decode; 0 (default) = never
unsigned int expert_helper_promote() {
    static const unsigned int v = [] {
        const char* e = getenv("MANTIC_EXPERT_HELPER_PROMOTE");
        const int n = e ? std::atoi(e) : 0;
        return n > 0 ? (unsigned int) n : 0u;
    }();
    return v;
}

// MANTIC_EXPERT_HELPER_RESYNC=N (#24): after a helper decode, up to N of the hottest RAM-held experts are promoted
// into VRAM between requests (default 0 = off)
int expert_helper_resync_budget() {
    static const int v = [] {
        const char* e = getenv("MANTIC_EXPERT_HELPER_RESYNC");
        return e ? std::max(0, std::atoi(e)) : 0;
    }();
    return v;
}

void Ds41Model::expert_helper_decode_begin(bool speculative) {
    auto* F = fast_;
    if (!F || !F->expert_helper || F->expert_helper->failed) return;
    auto& H = *F->expert_helper;
    H.active = false;
    F->resync_due = false;   // (a resync not run before this decode is dropped)
    // speculative decoding (DSpark / NextN): the verify windows' columns go to the helper too (lane_flush, #24)
    (void) speculative;
    if (getenv("MANTIC_KDA_GRAPH") && std::atoi(getenv("MANTIC_KDA_GRAPH")) != 0) {
        std::fprintf(stderr, "expert helper inactive: layer graphs; using the CPU lane\n");
        return;
    }
    std::string err;
    if (!H.opened && !H.open(dev_, g_.n_embd, g_.n_ff_exp, g_.n_layers, g_.n_expert, err)) {
        H.disable();
        std::fprintf(stderr, "%s; using the CPU lane\n", err.c_str());
        F->expert_helper.reset(); // No primary route has read its ownership table yet.
        return;
    }
    // Keep the RAM sources stable until every helper upload completes.
    if (!fast_boundary(err)) {
        H.disable();
        std::fprintf(stderr, "expert helper disabled: %s; using the CPU lane\n", err.c_str());
        return;
    }
    std::lock_guard<std::mutex> lock(F->mu);
    std::vector<std::vector<int>> ranked((size_t) g_.n_layers);
    std::vector<size_t> blobs((size_t) g_.n_layers, 0);
    for (int il = 0; il < g_.n_layers; ++il) {
        const auto& layer = F->L[(size_t) il];
        if (!layer.moe || F->cpu_fmt[(size_t) il].n_ff <= 0 ||
            !gf::moe_supported(layer.gu_type) || !gf::moe_supported(layer.d_type)) continue;
        blobs[(size_t) il] = layer.blob;
        const int cls = F->layer_rc[(size_t) il];
        if (cls < 0) continue;
        const auto& ram = F->rc[(size_t) cls];
        for (int e = 0; e < g_.n_expert; ++e) {
            const int key = il * g_.n_expert + e, slot = F->ram_of[(size_t) key];
            if (F->slot_of[(size_t) key] < 0 && slot >= 0 && ram.st[(size_t) slot] == FastState::kRHold)
                ranked[(size_t) il].push_back(key);
        }
        auto& rank = ranked[(size_t) il];
        std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) {
            return F->usage[(size_t) a] != F->usage[(size_t) b] ?
                F->usage[(size_t) a] > F->usage[(size_t) b] : a < b;
        });
    }
    const auto source = [&](int key) -> const uint8_t* {
        const int il = key / g_.n_expert, slot = F->ram_of[(size_t) key], cls = F->layer_rc[(size_t) il];
        if (slot < 0 || cls < 0) return nullptr;
        const auto& ram = F->rc[(size_t) cls];
        return ram.st[(size_t) slot] == FastState::kRHold ? ram.base + (size_t) slot * ram.stride : nullptr;
    };
    if (!H.prepare(ranked, blobs, source, err)) {
        H.disable(); // Retires any queued upload before the RAM tier may change again.
        std::fprintf(stderr, "%s; using the CPU lane\n", err.c_str());
        F->expert_helper.reset();
        return;
    }
    H.report("prepared");
}

void Ds41Model::expert_helper_decode_end() {
    auto* F = fast_;
    if (!F || !F->expert_helper) return;
    auto& H = *F->expert_helper;
    if (!H.active && !H.failed) return;
    // Drain published routes before changing ownership or freeing a failed helper's buffers.
    std::string err;
    const bool drained = fast_boundary(err);
    H.active = false;
    if (H.failed) H.disable();
    const bool ok = drained && !H.failed;
    if (drained) {
        H.report("request_end");
        if (H.failed) F->expert_helper.reset();
    }
    if (ok && expert_helper_resync_budget() > 0) F->resync_due = true;   // (run after DONE: expert_helper_resync)
}

void Ds41Model::expert_helper_resync(const std::function<bool()>& pending) {
    auto* F = fast_;
    if (!F || !F->resync_due) return;
    F->resync_due = false;
    // up to N promotions now, between requests (after DONE) (boundaries alternate between
    // refilling the spares and filling them with the hottest RAM-held experts), instead of during decode
    const int budget = expert_helper_resync_budget();
    std::string err;
    {
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t n0 = F->resync_n;
        F->resync_left = budget;
        // a round fills the spares the previous one's demotions freed (step 2 needs their copies landed); two rounds in
        // a row with nothing promoted: every layer is in step.  A round is ~kSpares promotions a layer (a few ms): the
        // next request arriving stops it between rounds, so the resync only ever uses the idle time between requests
        int idle = 0;
        bool cut = false;
        for (int round = 0; round < 4096 && F->resync_left > 0 && idle < 2; ++round) {
            if (pending && pending()) {
                cut = true;
                break;
            }
            const uint64_t before = F->resync_n;
            if (!fast::cuda_ok(cudaStreamSynchronize(F->copy), "glm resync landing", err) || !fast_boundary(err)) {
                std::fprintf(stderr, "expert helper resync stopped: %s\n", err.c_str());
                break;
            }
            idle = F->resync_n == before ? idle + 1 : 0;
        }
        F->resync_left = 0;
        if (!fast_boundary(err)) std::fprintf(stderr, "expert helper resync: %s\n", err.c_str());   // (refill the spares)
        std::fprintf(stderr, "expert helper resync: %llu promotions in %.1f ms%s\n", (unsigned long long) (F->resync_n - n0),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                     cut ? " (stopped: the next request)" : "");
    }
}

// ---------------------------------------------------------------- the CPU lane
// ne RAM-tier experts of layer il (blob[i]: [gate | up | down] as in the tiers) on the CPU pool: out = sum_i w[i] *
// expert_i(x), in i order.  Gate/up rows then down rows, each split in row chunks across the pool and the caller.
// ---- the iGPU LANE (MANTIC_IGPU, default auto): libmantic_igpu.so (beside the executable, or MANTIC_IGPU_LIB) opened on
//      the first HIP device - an APU's integrated GPU - and the RAM tier registered with it, so the lane's calls read
//      the pinned slots in place (Ryzen AI Max+ 395: ~240 GB/s against the CPU threads' ~75).  Any failure: the CPU lane.
void Ds41Model::fast_igpu_setup() {
    FastState* F = fast_;
    // unset: on when the library and a HIP device are there (and the calibration finds it faster than the CPU); 0 off;
    // 1 on even when slower.  Asked for (set) and unavailable: the reason is printed; auto and unavailable: silent
    const char* on = getenv("MANTIC_IGPU");
    // (a layer split's parts each open it: the library is one lane for the process - opened once, every part's RAM
    // tier registered with it, one call at a time)
    if ((on != nullptr && std::atoi(on) == 0) || F->igpu_lib != nullptr) return;
    const bool asked = on != nullptr;
    std::string path;
    if (const char* lp = getenv("MANTIC_IGPU_LIB")) {
        path = lp;
    } else {
        char b[4096];
        const ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
        if (n > 0) {
            b[n] = 0;
            path = b;
            path = path.substr(0, path.rfind('/') + 1);
        }
        path += "libmantic_igpu.so";
    }
    if (!asked && access(path.c_str(), R_OK) != 0) return;   // not built here
    // HIP reads CUDA_VISIBLE_DEVICES too when HIP_VISIBLE_DEVICES is unset: the server's "1" (the second NVIDIA card)
    // or "1,0" (a split) hid the iGPU, HIP's device 0.  MANTIC_IGPU_DEVICE: another HIP device (default 0).
    // A HIP engine's runtime is the lane's, up already: the server lists the iGPU after the engine's GPU(s) and the
    // lane takes the integrated one
    if (getenv("HIP_VISIBLE_DEVICES") == nullptr && getenv("ROCR_VISIBLE_DEVICES") == nullptr) {
        const char* d = getenv("MANTIC_IGPU_DEVICE");
        setenv("HIP_VISIBLE_DEVICES", d != nullptr && d[0] ? d : "0", 0);
    }
    void* lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    const auto fail = [&](const std::string& why) {
        std::fprintf(stderr, "glm fast: CUDA%d iGPU lane off (%s) - the CPU lane computes\n", dev_, why.c_str());
        if (lib != nullptr) dlclose(lib);
        // the lane's failed call left its error as the thread's last one: the next launch_check counted it, and the
        // count is never reset - every request then ended "kernel launch(es) failed" (ROCm 7.2.1, issue #11)
        (void) cudaGetLastError();
    };
    if (lib == nullptr) return fail(std::string("dlopen ") + path + ": " + dlerror());
    auto ver = (mantic_igpu_version_fn) dlsym(lib, "mantic_igpu_version");
    auto op = (mantic_igpu_open_fn) dlsym(lib, "mantic_igpu_open");
    auto rg = (mantic_igpu_register_fn) dlsym(lib, "mantic_igpu_register");
    auto ex = (mantic_igpu_experts_fn) dlsym(lib, "mantic_igpu_experts");
    // (optional) the same with x's q8_1 from the request: the lane skips its quantize; MANTIC_IGPU_XQ=0: never
    static const bool xq_on = [] { const char* v = getenv("MANTIC_IGPU_XQ"); return v == nullptr || std::atoi(v) != 0; }();
    auto exq = xq_on ? (mantic_igpu_experts_q_fn) dlsym(lib, "mantic_igpu_experts_q") : nullptr;
    // (optional) the two halves: a route's lane experts start before its disk reads; MANTIC_IGPU_EARLY=0: never
    static const bool early_on = [] { const char* v = getenv("MANTIC_IGPU_EARLY"); return v == nullptr || std::atoi(v) != 0; }();
    auto exs = early_on ? (mantic_igpu_experts_start_fn) dlsym(lib, "mantic_igpu_experts_start") : nullptr;
    auto exf = early_on ? (mantic_igpu_experts_finish_fn) dlsym(lib, "mantic_igpu_experts_finish") : nullptr;
    // (optional) a verify window's columns in one call (MANTIC_IGPU_COLS=0: a call a column, as before).  The
    // window's columns are queued for it like the CPU lane's multi call (the service thread, lane_flush)
    static const bool cols_on = [] { const char* v = getenv("MANTIC_IGPU_COLS"); return v == nullptr || std::atoi(v) != 0; }();
    auto exc = cols_on ? (mantic_igpu_experts_cols_fn) dlsym(lib, "mantic_igpu_experts_cols") : nullptr;
    if (ver == nullptr || op == nullptr || rg == nullptr || ex == nullptr || ver() != MANTIC_IGPU_API)
        return fail("interface mismatch: rebuild libmantic_igpu.so");
    char e[256] = {0};
    if (op(g_.n_embd, g_.n_ff_exp, e, (int) sizeof e) != 0) return fail(e);
    const auto t0 = std::chrono::steady_clock::now();
    // Registered in pieces of whole experts, ~MANTIC_IGPU_CHUNK_MB (256) each: the kernel driver keeps a host
    // range in step with the CPU's page tables (it does not pin it), and any change to one of its pages - the kernel
    // compacting memory around it, for one - stops the iGPU's queues until the WHOLE range is faulted in again: with
    // one 69 GB range a decode token waited 10+ s about once a request on a fragmented host (the kernel log:
    // "svm_range_restore_work / amdgpu_amdkfd_restore_userptr_worker hogged CPU"), and registering it took 0.4-13 s
    // against ~0.4-1.3 s in 283 pieces.  0: one range a RAM class, as before.
    static const size_t chunk_mb = [] {
        const char* v = getenv("MANTIC_IGPU_CHUNK_MB");
        return v != nullptr ? (size_t) std::max(0, std::atoi(v)) : (size_t) 256;
    }();
    size_t bytes = 0, pieces = 0;
    for (const auto& R : F->rc) {
        if (R.base == nullptr || R.n <= 0) continue;
        const size_t per = chunk_mb == 0 ? (size_t) R.n : std::max<size_t>(1, (chunk_mb << 20) / R.stride);
        for (size_t s0 = 0; s0 < (size_t) R.n; s0 += per) {
            const size_t ns = std::min(per, (size_t) R.n - s0);
            if (rg(R.base + s0 * R.stride, ns * R.stride, e, (int) sizeof e) != 0) {
                if (auto cl = (mantic_igpu_close_fn) dlsym(lib, "mantic_igpu_close")) cl();
                return fail(e);
            }
            ++pieces;
        }
        bytes += (size_t) R.n * R.stride;
    }
    // the request ring (x) too: the lane then reads it in place (the answer slots: in fast_cpu_lane_setup)
    if (rg(F->ring_h, sizeof(gf::MoeRequest) * gf::kRingSize, e, (int) sizeof e) != 0)
        std::fprintf(stderr, "glm fast: CUDA%d iGPU lane: the ring did not register (%s) - x copied instead\n", dev_, e);
    F->igpu_lib = lib;
    F->igpu_experts = ex;
    F->igpu_experts_q = exq;
    F->igpu_cols = exc;
    F->igpu_start = exs != nullptr && exf != nullptr ? exs : nullptr;
    F->igpu_finish = exs != nullptr && exf != nullptr ? exf : nullptr;
    F->igpu_poke = (mantic_igpu_poke_fn) dlsym(lib, "mantic_igpu_poke");
    // MANTIC_IGPU_POKE=0 (investigation): no keep-alive kernel between routes
    if (const char* pk = getenv("MANTIC_IGPU_POKE"))
        if (std::atoi(pk) == 0) F->igpu_poke = nullptr;
    F->igpu_rows = (mantic_igpu_rows_fn) dlsym(lib, "mantic_igpu_rows");
    F->igpu_rows_reserve = (mantic_igpu_rows_reserve_fn) dlsym(lib, "mantic_igpu_rows_reserve");
    const char* rows_async = getenv("MANTIC_PREFILL_IGPU_ASYNC");
    auto rs = (mantic_igpu_rows_start_fn) dlsym(lib, "mantic_igpu_rows_start");
    auto rf = (mantic_igpu_rows_finish_fn) dlsym(lib, "mantic_igpu_rows_finish");
    if (rs && rf) {
        F->igpu_rows_finish = rf;
        if (rows_async == nullptr || std::atoi(rows_async) != 0) {
            F->igpu_rows_start = rs;
            F->igpu_rows_start_wait = (mantic_igpu_rows_start_wait_fn) dlsym(lib, "mantic_igpu_rows_start_wait");
        }
    }
    F->igpu_reg = rg;
    F->igpu_unreg = (mantic_igpu_unregister_fn) dlsym(lib, "mantic_igpu_unregister");
    if (F->igpu_unreg == nullptr) F->igpu_rows = nullptr;
    std::fprintf(stderr, "glm fast: CUDA%d iGPU lane on (%s): the RAM tier's %.2f GB registered (%zu pieces) in %.0f ms\n",
                 dev_, path.c_str(), (double) bytes / 1073741824.0, pieces,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Ds41Model::fast_cpu_experts(int il, int ne, const uint8_t* const* blob, const float* w, const float* x, float* out,
                                 const void* xq) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const auto& nf = F->cpu_fmt[(size_t) il];
    namespace kc = mantic::kernels::cpu;
    const int n_ff = g.n_ff_exp, n_embd = g.n_embd;

    // A failed or unsupported iGPU call falls back to the CPU threads below.
    if (F->igpu_experts != nullptr) {
        const auto ti = std::chrono::steady_clock::now();
        const int rc = xq != nullptr && F->igpu_experts_q != nullptr
                           ? F->igpu_experts_q(Ly.gu_type, Ly.d_type, n_embd, n_ff, Ly.down_off, g.swiglu_exp, ne,
                                               (const void* const*) blob, w, xq, out)
                           : F->igpu_experts(Ly.gu_type, Ly.d_type, n_embd, n_ff, Ly.down_off, g.swiglu_exp, ne,
                                            (const void* const*) blob, w, x, out);
        // a call is ~0.1-0.3 ms; one that waits for the kernel driver to fault a registered range in again (the stall
        // MANTIC_IGPU_CHUNK_MB bounds) says so, at most once a second
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti).count();
        if (ms > 500.0) {
            static std::atomic<int64_t> last{0};
            const int64_t now_s = std::chrono::duration_cast<std::chrono::seconds>(ti.time_since_epoch()).count();
            if (last.exchange(now_s) != now_s)
                std::fprintf(stderr, "glm fast: CUDA%d iGPU lane: a call took %.0f ms (the kernel driver re-validating "
                                     "registered RAM?)\n", dev_, ms);
        }
        if (rc == 0) {
            F->igpu_calls.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (rc < 0) {
            std::fprintf(stderr, "glm fast: CUDA%d iGPU lane failed - the CPU lane takes over\n", dev_);
            F->igpu_experts = nullptr;
        }
        F->igpu_falls.fetch_add(1, std::memory_order_relaxed);
    }
    // one job per pool thread: a contiguous run of the call's rows, the experts' gate/up rows end to end (then the
    // down rows likewise), the weighted sum after.  Each thread streams its share in one piece - 2-socket Xeon, 5
    // Q3_K experts from DRAM, 40 threads: 0.154 ms an expert vs 0.201 with 32/64-row jobs claimed in turn (the short
    // streams held the memory system to ~55 of the ~92 GB/s one socket reads; a pure read of the same jobs did too).
    // The run is cut in contiguous pieces claimed in turn, about 48 in all (MANTIC_CPU_SPLIT=<pieces a thread>
    // overrides): with few threads a thread the disk readers or the service thread delay no longer holds up the whole
    // call, with many each still streams its share in one piece.  1x V100, 6-core i5, Maya-S decode: one piece a thread
    // 14.3 tok/s (the lane 34 ms a token), 2: 15.7, 4: 16.8, 8: 17.1 (21 ms; v1.0.11's 64-row jobs 16.8); the 2-socket
    // Xeon above, 40 threads: one piece each
    static const int kSplit = [] {
        const char* v = getenv("MANTIC_CPU_SPLIT");
        return v ? std::max(1, std::min(64, std::atoi(v))) : 0;
    }();

    const int threads = F->cpu_pool->active();
    const int T = threads * (kSplit > 0 ? kSplit : std::max(1, std::min(8, 48 / std::max(1, threads))));
    kc::native_quant_act(nf, x, F->cpu_act.data());
    const int gu_tot = ne * n_ff;
    F->cpu_pool->run(T, [&](int job) {
        const void* a[1] = {F->cpu_act.data()};
        const int q1 = (int) ((int64_t) gu_tot * (job + 1) / T);
        for (int q = (int) ((int64_t) gu_tot * job / T); q < q1;) {
            const int i = q / n_ff, r0 = q % n_ff, r1 = std::min(n_ff, r0 + (q1 - q));
            float* o[1] = {F->cpu_ff.data() + (size_t) i * n_ff};
            kc::native_gu_rows_split(nf, blob[i], blob[i] + Ly.gu_bytes, a, 1, o, r0, r1, g.swiglu_exp);
            q += r1 - r0;
        }
    });
    for (int i = 0; i < ne; ++i)
        kc::native_quant_h(nf, F->cpu_ff.data() + (size_t) i * n_ff, F->cpu_hq.data() + (size_t) i * kc::kNativeHBytes);
    const int dn_tot = ne * n_embd;
    F->cpu_pool->run(T, [&](int job) {
        const int q1 = (int) ((int64_t) dn_tot * (job + 1) / T);
        for (int q = (int) ((int64_t) dn_tot * job / T); q < q1;) {
            const int i = q / n_embd, r0 = q % n_embd, r1 = std::min(n_embd, r0 + (q1 - q));
            const void* h[1] = {F->cpu_hq.data() + (size_t) i * kc::kNativeHBytes};
            float* o[1] = {F->cpu_dn.data() + (size_t) i * n_embd};
            kc::native_down_rows_split(nf, blob[i] + Ly.down_off, h, 1, o, r0, r1);
            q += r1 - r0;
        }
    });
    for (int r = 0; r < n_embd; ++r) {
        float m = 0.0f;
        for (int i = 0; i < ne; ++i) m += w[i] * F->cpu_dn[(size_t) i * n_embd + r];
        out[r] = m;
    }
    // MANTIC_CPU_LANE_VERIFY=1 (debug, slow): the same experts in double precision from ggml's dequantised rows;
    // the relative L2 distance of the lane's sum, accumulated and printed every 16 calls
    static const bool verify = getenv("MANTIC_CPU_LANE_VERIFY") != nullptr;
    if (verify) {
        static double e2 = 0, n2 = 0, worst = 0;
        static int calls = 0;
        const ggml_type_traits* tg = ggml_get_type_traits((ggml_type) Ly.gu_type);
        const ggml_type_traits* td = ggml_get_type_traits((ggml_type) Ly.d_type);
        std::vector<float> row((size_t) std::max(n_embd, n_ff));
        std::vector<double> hr((size_t) n_ff), ref((size_t) n_embd, 0.0);
        const double lim = g.swiglu_exp;
        for (int i = 0; i < ne; ++i) {
            for (int r = 0; r < n_ff; ++r) {
                double gs = 0.0, us = 0.0;
                tg->to_float(blob[i] + (size_t) r * nf.gu_row, row.data(), n_embd);
                for (int c = 0; c < n_embd; ++c) gs += (double) row[(size_t) c] * x[c];
                tg->to_float(blob[i] + Ly.gu_bytes + (size_t) r * nf.gu_row, row.data(), n_embd);
                for (int c = 0; c < n_embd; ++c) us += (double) row[(size_t) c] * x[c];
                gs = std::min(gs, lim);
                us = std::min(std::max(us, -lim), lim);
                hr[(size_t) r] = gs / (1.0 + std::exp(-gs)) * us;
            }
            for (int r = 0; r < n_embd; ++r) {
                double s = 0.0;
                td->to_float(blob[i] + Ly.down_off + (size_t) r * nf.d_row, row.data(), n_ff);
                for (int j = 0; j < n_ff; ++j) s += (double) row[(size_t) j] * hr[(size_t) j];
                ref[(size_t) r] += w[i] * s;
            }
        }
        double a = 0, b = 0;
        for (int r = 0; r < n_embd; ++r) {
            a += (out[r] - ref[(size_t) r]) * (out[r] - ref[(size_t) r]);
            b += ref[(size_t) r] * ref[(size_t) r];
        }
        e2 += a;
        n2 += b;
        worst = std::max(worst, std::sqrt(a / std::max(b, 1e-30)));
        if (++calls % 16 == 0)
            std::fprintf(stderr, "cpu lane verify (%d calls, layer %d): relative L2 error %.5f, worst call %.5f\n", calls, il,
                         std::sqrt(e2 / n2), worst);
    }
}

// A batched verify window's columns of a layer on the CPU threads at once (the service thread queues them,
// MoeRequest::win_more): the union of the columns' experts, each through the multi-token rows for the columns that
// route it - its weights read from RAM once - then every column's weighted sum in its own order.  Each (expert,
// column) product is the one-column call's bit for bit (the multi-token rows are ggml's dot per token, like the
// one-token rows), and so is each sum.  The iGPU lane uses one call per column
void Ds41Model::fast_cpu_experts_multi(int il, int n, const int* ne, const uint8_t* const* blob, const float* w,
                                       const float* const* x, float* const* out, const void* const* xq) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const int n_ff = g.n_ff_exp, n_embd = g.n_embd;
    // MANTIC_CPU_MULTI_CHECK=1 (debug, slow): every column through the one-column call too, compared bit for bit
    static const bool check = getenv("MANTIC_CPU_MULTI_CHECK") != nullptr;
    const auto check_cols = [&](const char* who) {
        static std::vector<float> ref;
        ref.resize((size_t) n_embd);
        static uint64_t cols = 0, bad = 0;
        for (int t = 0; t < n; ++t) {
            fast_cpu_experts(il, ne[t], blob + gf::kMaxK * t, w + gf::kMaxK * t, x[t], ref.data(), xq ? xq[t] : nullptr);
            ++cols;
            if (std::memcmp(ref.data(), out[t], (size_t) n_embd * sizeof(float)) != 0) ++bad;
        }
        if (cols % 512 < (uint64_t) n)
            std::fprintf(stderr, "%s multi check: %llu columns, %llu differ from the one-column call\n", who,
                         (unsigned long long) cols, (unsigned long long) bad);
    };
    // the iGPU lane's columns call (mantic_igpu_experts_cols): the window's columns in one call; 1 (busy, a blob it
    // cannot see, ...): a call a column below; < 0: the lane is gone, the CPU takes over as fast_cpu_experts does
    if (n >= 2 && F->igpu_experts != nullptr && F->igpu_cols != nullptr && n <= kVerifyMax) {
        const int rc = F->igpu_cols(Ly.gu_type, Ly.d_type, n_embd, n_ff, Ly.down_off, g.swiglu_exp, n, ne,
                                    (const void* const*) blob, w, x, xq, out);
        if (rc == 0) {
            F->igpu_calls.fetch_add((uint64_t) n, std::memory_order_relaxed);
            F->igpu_cols_calls.fetch_add(1, std::memory_order_relaxed);
            F->igpu_cols_cols.fetch_add((uint64_t) n, std::memory_order_relaxed);
            if (check) check_cols("igpu");
            return;
        }
        if (rc < 0) {
            std::fprintf(stderr, "glm fast: CUDA%d iGPU lane failed (columns call) - the CPU lane takes over\n", dev_);
            F->igpu_experts = nullptr;
        }
        F->igpu_cols_falls.fetch_add(1, std::memory_order_relaxed);
    }
    if (n <= 1 || F->igpu_experts != nullptr) {
        for (int t = 0; t < n; ++t)
            fast_cpu_experts(il, ne[t], blob + gf::kMaxK * t, w + gf::kMaxK * t, x[t], out[t], xq ? xq[t] : nullptr);
        return;
    }
    namespace kc = mantic::kernels::cpu;
    const auto& nf = F->cpu_fmt[(size_t) il];
    constexpr int kCols = kVerifyMax, kPairs = gf::kMaxK * kVerifyMax;   // (a column's entries at stride kMaxK)
    // the union: expert u's blob, its columns, the (expert, column) pair each of them is; pair p's buffers at p
    int nu = 0, np = 0;
    const uint8_t* ub[kPairs];
    int ucnt[kPairs], ucol[kPairs][kCols], upair[kPairs][kCols], pair_of[kCols][gf::kMaxK];
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < ne[t]; ++i) {
            const uint8_t* b = blob[gf::kMaxK * t + i];
            int u = 0;
            while (u < nu && ub[u] != b) ++u;
            if (u == nu) {
                ub[nu] = b;
                ucnt[nu++] = 0;
            }
            ucol[u][ucnt[u]] = t;
            upair[u][ucnt[u]++] = np;
            pair_of[t][i] = np++;
        }
    if (F->cpu_act_m.size() < (size_t) kCols * kc::kNativeActBytes) {
        F->cpu_act_m.resize((size_t) kCols * kc::kNativeActBytes);
        F->cpu_hq_m.resize((size_t) kPairs * kc::kNativeHBytes);
        F->cpu_ff_m.resize((size_t) kPairs * n_ff);
        F->cpu_dn_m.resize((size_t) kPairs * n_embd);
    }
    uint8_t* act = F->cpu_act_m.data();
    for (int t = 0; t < n; ++t) kc::native_quant_act(nf, x[t], act + (size_t) t * kc::kNativeActBytes);
    static const int kSplit = [] {
        const char* v = getenv("MANTIC_CPU_SPLIT");
        return v ? std::max(1, std::min(64, std::atoi(v))) : 0;
    }();
    const int threads = F->cpu_pool->active();
    const int T = threads * (kSplit > 0 ? kSplit : std::max(1, std::min(8, 48 / std::max(1, threads))));
    // gate/up: the union's rows end to end, a contiguous run a job (as fast_cpu_experts), every column of an expert
    const int gu_tot = nu * n_ff;
    F->cpu_pool->run(T, [&](int job) {
        const int q1 = (int) ((int64_t) gu_tot * (job + 1) / T);
        for (int q = (int) ((int64_t) gu_tot * job / T); q < q1;) {
            const int u = q / n_ff, r0 = q % n_ff, r1 = std::min(n_ff, r0 + (q1 - q));
            const void* a[kCols];
            float* o[kCols];
            for (int k = 0; k < ucnt[u]; ++k) {
                a[k] = act + (size_t) ucol[u][k] * kc::kNativeActBytes;
                o[k] = F->cpu_ff_m.data() + (size_t) upair[u][k] * n_ff;
            }
            kc::native_gu_rows_split(nf, ub[u], ub[u] + Ly.gu_bytes, a, ucnt[u], o, r0, r1, g.swiglu_exp);
            q += r1 - r0;
        }
    });
    for (int p = 0; p < np; ++p)
        kc::native_quant_h(nf, F->cpu_ff_m.data() + (size_t) p * n_ff, F->cpu_hq_m.data() + (size_t) p * kc::kNativeHBytes);
    const int dn_tot = nu * n_embd;
    F->cpu_pool->run(T, [&](int job) {
        const int q1 = (int) ((int64_t) dn_tot * (job + 1) / T);
        for (int q = (int) ((int64_t) dn_tot * job / T); q < q1;) {
            const int u = q / n_embd, r0 = q % n_embd, r1 = std::min(n_embd, r0 + (q1 - q));
            const void* h[kCols];
            float* o[kCols];
            for (int k = 0; k < ucnt[u]; ++k) {
                h[k] = F->cpu_hq_m.data() + (size_t) upair[u][k] * kc::kNativeHBytes;
                o[k] = F->cpu_dn_m.data() + (size_t) upair[u][k] * n_embd;
            }
            kc::native_down_rows_split(nf, ub[u] + Ly.down_off, h, ucnt[u], o, r0, r1);
            q += r1 - r0;
        }
    });
    for (int t = 0; t < n; ++t)
        for (int r = 0; r < n_embd; ++r) {
            float m = 0.0f;
            for (int i = 0; i < ne[t]; ++i) m += w[gf::kMaxK * t + i] * F->cpu_dn_m[(size_t) pair_of[t][i] * n_embd + r];
            out[t][r] = m;
        }
    if (check) check_cols("cpu");
    F->cpu_multi_calls.fetch_add(1, std::memory_order_relaxed);
    F->cpu_multi_cols.fetch_add((uint64_t) n, std::memory_order_relaxed);
    F->cpu_multi_uses.fetch_add((uint64_t) np, std::memory_order_relaxed);
    F->cpu_multi_experts.fetch_add((uint64_t) nu, std::memory_order_relaxed);
}

// The CPU lane's pool a split's parts share (fast_cpu_lane_setup): made by the first part, found by the later ones -
// one model a process; a reload, or another count, makes a new one.
static std::shared_ptr<fast::Workers> shared_cpu_pool(int threads) {
    static std::mutex mu;
    static std::weak_ptr<fast::Workers> held;
    std::lock_guard<std::mutex> lk(mu);
    std::shared_ptr<fast::Workers> p = held.lock();
    if (p == nullptr || p->size() != threads) {
        p = std::make_shared<fast::Workers>(threads - 1, 20000);
        held = p;
    }
    return p;
}

// This process's physical cores (distinct package/core pairs among the CPUs it may run on); 0 when unknown.
static int physical_cores() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return 0;
    std::vector<std::pair<int, int>> seen;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set)) continue;
        const std::string b = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        int pk = -1, co = -1;
        std::ifstream(b + "physical_package_id") >> pk;
        std::ifstream(b + "core_id") >> co;
        if (co < 0) return 0;
        if (std::find(seen.begin(), seen.end(), std::make_pair(pk, co)) == seen.end()) seen.push_back({pk, co});
    }
    return (int) seen.size();
}

// The CPU LANE, on by default: one thread per physical core (split evenly across the parts of a layer split);
// MANTIC_CPU_LANE=<threads> sets the count, 0 turns it off; MANTIC_CPU_LANE<n>=<threads> sets one GPU's own
// (CUDA<n>: a slow link wants more threads than a fast one).  Measures this machine once - one expert on the CPU
// pool vs one over PCIe - and derives the split: of f RAM-tier experts in a route, the k the host computes so that
// the slower of the two lanes finishes first (MANTIC_CPU_PLAN=<digits for f = 0..8> overrides).  A CPU slower
// than the PCIe link at every f leaves the lane off.
bool Ds41Model::fast_cpu_lane_setup(std::string& err) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    const char* lv = getenv(("MANTIC_CPU_LANE" + std::to_string(dev_)).c_str());
    const bool own_count = lv != nullptr;   // this card's own count: a pool of its own
    if (lv == nullptr) lv = getenv("MANTIC_CPU_LANE");
    // a split of 3+ GPUs runs its parts one after another - a decode token visits the cards in turn, and the pipelined
    // speculative decode, which runs two at once, is a two-part one - so ONE pool serves every part, sized as one
    // GPU's (Strata: one expert pool for the process).  A pool per part, cores / parts each, left most of the CPU idle -
    // and as idle workers spin 20 ms after a batch, more threads a part would have spun against the card at work.
    // Maya-L on 9 GPUs, 88 vCPUs, fresh prompts (95.8% VRAM hits): 9 threads a card 0.74 ms a RAM-tier expert, 25.7
    // tok/s; one pool of 40 0.32 ms, 30.7 tok/s; an 8K prompt, whose chunks take the pool in turn, 1265 -> 1466 tok/s.
    // MANTIC_CPU_SHARED=0: a pool per part (A/B); 1: one pool for a two-GPU split too.
    const char* shv = getenv("MANTIC_CPU_SHARED");
    const bool shared = n_parts_ >= 2 && !own_count &&
                        (shv != nullptr && shv[0] != '\0' ? std::atoi(shv) != 0 : n_parts_ >= 3);
    int threads = 0;
    if (lv != nullptr) {
        threads = std::max(0, std::min(64, std::atoi(lv)));
    } else {
        int cores = physical_cores();
        if (cores <= 0) cores = (int) std::thread::hardware_concurrency() / 2;
        threads = cores;
        // cores without SMT siblings (Intel's Arrow Lake, E-core parts): a thread a core spins on EVERY CPU, and the
        // disk readers, the service and the main thread wait for a time slice - two thirds of them leave the rest free
        // (24-core Ultra 9 275HX, Windows, 33 GB RAM tier, the same 36.6 disk reads a token: 24 threads 2.1 tok/s and
        // a disk wait 16.8 ms, 20 3.5 tok/s, 16 3.8 tok/s and 8.1 ms, 12 3.8 tok/s; shard views released: 24 threads
        // 5.7 tok/s, 16 7.6)
        if (const int logical = (int) std::thread::hardware_concurrency(); logical > 0 && cores >= logical)
            threads = logical * 2 / 3;
        // one GPU: at most one NUMA node's worth, less 4 - a spinning pool on both sockets syncs across them, and the
        // CPUs left free keep the main thread's event wait, the service and warm-up threads off the spinning ones
        // (2-socket Xeon, 88 vCPUs, Q3_K experts: 88 threads 531 us an expert, 44 216 us, 44 with the RAM tier
        // interleaved 152 us - ~85 of the ~105 GB/s this host reads; a pool per socket, tried, did not add to that)
        if (n_parts_ == 1 || shared)
            if (const int node = numa_node_cpus(); node > 0 && threads > node - 4) threads = node - 4;
        if (shared)
            threads = std::min(threads, cores - (n_parts_ - 1));   // a core for each other part's service thread
        else
            threads /= std::max(1, n_parts_);   // a two-part split's parts can run at once: one pool each
        if (threads < 2) threads = 0;   // one core is the service thread's
    }
    // a split whose parts have a pool each (two GPUs, or MANTIC_CPU_SHARED=0): each part's pool on CPUs of its own
    // (part_cpus: whole NUMA nodes while there are enough, runs of whole cores of a shared one otherwise), at most those
    // CPUs less the part's share of the 4 a node keeps free, like one GPU's - the shared pool is one GPU's, unpinned.  Unpinned, the parts' pools (half the vCPUs each) shared the cores: a part works while the other's idle
    // workers spin, and the 2-socket Xeon's 3090 + 5060 Ti split took 0.28 ms an expert where one GPU's pool took 0.15
    // (and with MTP drafting both parts run at once).  The RAM tier stays interleaved (one socket reading only its own
    // memory: 54 GB/s, interleaved 77).  By default only on a host with two NUMA nodes or more, where it measured
    // faster; on one node the unpinned pools sharing every core were (two V100s, one 14-core Xeon: 25.8 tok/s against
    // 24.7 pinned).  MANTIC_CPU_PIN=1 / 0 pins / unpins a split's pools on any host.
    // MANTIC_CPU_PIN=<CPU list> ("0-15", "0,2,4-7"): the pool's workers on those CPUs, ONE GPU too, and no more
    // threads than the list has - the hybrid CPUs' P-cores (an i7-14700K's 16 P-core threads: 31.26 tok/s against
    // 30.41 unpinned, issue #4).  Only the workers: the GPU runtime's and the service thread stay free (the whole
    // process on the 8 physical P-cores collapsed to 4.97 tok/s).
    std::vector<int> pin_cpus;
    int pin_node = -1;
    const char* pin_env = getenv("MANTIC_CPU_PIN");
    std::vector<int> pin_list;
    if (pin_env != nullptr && (std::strchr(pin_env, '-') != nullptr || std::strchr(pin_env, ',') != nullptr ||
                               std::atoi(pin_env) > 1)) {
        for (const char* q = pin_env; *q;) {
            char* e = nullptr;
            const long a = std::strtol(q, &e, 10);
            if (e == q) break;
            long b = a;
            q = e;
            if (*q == '-') {
                b = std::strtol(q + 1, &e, 10);
                q = e;
            }
            for (long c = a; c <= b && c < 4096; ++c)
                if (c >= 0) pin_list.push_back((int) c);
            if (*q == ',') ++q;
            else if (*q) break;
        }
        std::sort(pin_list.begin(), pin_list.end());
        pin_list.erase(std::unique(pin_list.begin(), pin_list.end()), pin_list.end());
    }
    const bool pin = !pin_list.empty() ? false
                     : pin_env != nullptr && pin_env[0] ? std::atoi(pin_env) != 0 : numa_nodes().size() >= 2;
    if (!pin_list.empty() && !shared && threads > 0) {
        pin_cpus = pin_list;
        threads = std::min(threads, std::max(2, (int) pin_list.size()));
    }
    if (n_parts_ >= 2 && !shared && threads > 0 && pin) {
        std::vector<int> gpu_node;
        for (int d : split_devs_) gpu_node.push_back(gpu_numa_node(d));
        int spare = 4;
        pin_cpus = part_cpus(part_, n_parts_, gpu_node, pin_node, spare);
        // a thread a physical core, as unpinned - their SMT siblings are the CPUs left free (one CCD of a 5900X a
        // part: 10 threads on its 6 cores 10.88 tok/s, 6 threads 11.45, #77); no siblings: those CPUs less the spare
        if (!pin_cpus.empty() && lv == nullptr) {
            std::vector<std::pair<int, int>> pc;
            for (int c : pin_cpus) pc.push_back(cpu_core(c));
            std::sort(pc.begin(), pc.end());
            const int n_cores = (int) (std::unique(pc.begin(), pc.end()) - pc.begin());
            threads = n_cores < (int) pin_cpus.size() ? std::max(2, n_cores)
                                                      : std::max(2, (int) pin_cpus.size() - spare);
        }
    }
    if (threads <= 0 || g.n_embd > gf::kMaxEmbd || g.n_exp_used > gf::kMaxK) return true;
    namespace kc = mantic::kernels::cpu;
    F->cpu_fmt.assign(F->L.size(), kc::NativeFmt{});
    int il_cal = -1;
    for (int il = l0_; il < lt_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.moe)
            continue;

        std::string e2;
        kc::NativeFmt f;
        if (kc::native_fmt(Ly.gu_type, Ly.d_type, g.n_embd, g.n_ff_exp, f, e2) && f.h_bytes <= kc::kNativeHBytes)
            F->cpu_fmt[(size_t) il] = f;
        if (il_cal < 0 && F->cpu_fmt[(size_t) il].n_ff > 0) il_cal = il;
    }
    if (il_cal < 0) return true;
    fast_igpu_setup();
    prefill_executor_setup();
    if (const char* ck = getenv("MANTIC_CPU_LANE_CHECK"))   // the check's layer (below)
        if (std::atoi(ck) > 0 && std::atoi(ck) < (int) F->cpu_fmt.size() && F->cpu_fmt[(size_t) std::atoi(ck)].n_ff > 0)
            il_cal = std::atoi(ck);
    // a calibration blob: a RAM-tier expert of that layer (the warm-up filled the tier; a class holds every layer of
    // its blob size)
    const auto& R = F->rc[(size_t) F->layer_rc[(size_t) il_cal]];
    // (up to 4 of them: a route's RAM-tier experts come several to a call, and one alone leaves most of the pool idle -
    // timed alone, a 40-thread pool's expert took 0.26 ms where a decode's calls ran them at 0.16, and the split
    // sent the 8th of 8 over PCIe, 2.1 ms on the critical path)
    // Each call takes the next 4 of up to 64 (~480 MB of Maya-S24's 7.5 MB experts): a decode reads its RAM-tier
    // experts from DRAM, and 4 timed again and again stay in the CPU's L3 - a 7950X (64 MB L3) timed 0.097 ms an
    // expert where decode ran them at ~0.16 (DRAM-bound, 47 of its 57 GB/s), and the split kept 4 and 5 of a layer's
    // RAM-tier experts on the CPU: 25.1 / 25.3 tok/s against 26.9 / 27.5 with one of them over PCIe
    constexpr int kCalSets = 16;
    std::vector<const uint8_t*> cal_all;
    for (int s = 0; s < R.n && (int) cal_all.size() < 4 * kCalSets; ++s)
        if (R.st[(size_t) s] == FastState::kRHold && R.key[(size_t) s] / g.n_expert == il_cal)
            cal_all.push_back(R.base + (size_t) s * R.stride);
    if (cal_all.empty()) return true;   // nothing in RAM: the lane would never run
    const uint8_t* cal = cal_all[0];
    const int n_cal = (int) std::min<size_t>(4, cal_all.size());
    const int n_sets = (int) cal_all.size() / n_cal;   // (fewer than 64 held: the sets repeat sooner)
    auto cal_set = [&](int i) { return cal_all.data() + (size_t) (i % n_sets) * n_cal; };
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, gf::kCpuAnswers * sizeof(gf::CpuAnswer), cudaHostAllocMapped) != cudaSuccess ||
        cudaMalloc((void**) &F->cpu_seq_d, 64) != cudaSuccess) {
        err = "glm fast: the CPU lane's buffers did not allocate";
        return false;
    }
    std::memset(hp, 0, gf::kCpuAnswers * sizeof(gf::CpuAnswer));
    cudaMemset(F->cpu_seq_d, 0, 64);
    F->cpu_ans_h = (gf::CpuAnswer*) hp;
    if (F->igpu_reg != nullptr) {   // the iGPU lane writes its sums into these slots in place
        char e[256] = {0};
        if (F->igpu_reg(hp, gf::kCpuAnswers * sizeof(gf::CpuAnswer), e, (int) sizeof e) != 0)
            std::fprintf(stderr, "glm fast: CUDA%d iGPU lane: the answers did not register (%s) - copied instead\n", dev_, e);
    }
    void* dp = nullptr;
    cudaHostGetDevicePointer(&dp, hp, 0);
    F->cpu_act.assign(kc::kNativeActBytes, 0);
    F->cpu_hq.assign((size_t) k_slots(g) * kc::kNativeHBytes, 0);
    F->cpu_ff.assign((size_t) k_slots(g) * g.n_ff_exp, 0.0f);
    F->cpu_dn.assign((size_t) k_slots(g) * g.n_embd, 0.0f);

    if (shared) {
        F->cpu_pool = shared_cpu_pool(threads);
    } else {
        F->cpu_pool.reset(new fast::Workers(threads - 1, 20000, pin_cpus));
        F->cpu_node = pin_node;
        F->cpu_pin = pin_cpus;
    }
    // ---- calibration, each lane alone: the CPU after 100 ms of the same work (an idle CPU's clocks take tens of ms to
    //      ramp up - a decode keeps them up), then the MEDIAN of 48 runs.  The mean of 16 swung with a few slow runs
    //      (the warm-up's last copies, a preempted worker): a Ryzen AI Max+ 395 timed an expert anywhere from 0.092 to
    //      0.159 ms on one model, and the slow readings sent the 8th of 8 RAM-tier experts over PCIe Gen4 x4 - a
    //      decode ~10% slower until the next start
    std::vector<float> x((size_t) g.n_embd), out((size_t) g.n_embd);
    for (int i = 0; i < g.n_embd; ++i) x[(size_t) i] = 0.01f * (float) ((i * 37) % 101 - 50);
    const float w4[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    int set = 0;
    constexpr int kCalReps = 48;
    const bool cal_verbose = getenv("MANTIC_CPU_CAL_VERBOSE") != nullptr;
    double cal_max = 0.0;   // the last timing's slowest run, an expert's share
    const auto time_lane = [&](const char* who) {
        for (const auto tw = std::chrono::steady_clock::now();
             std::chrono::steady_clock::now() - tw < std::chrono::milliseconds(100);)
            fast_cpu_experts(il_cal, n_cal, cal_set(set++), w4, x.data(), out.data());
        std::vector<double> c_runs;
        c_runs.reserve(kCalReps);
        for (int rep = 0; rep < kCalReps; ++rep) {
            const uint8_t* const* cals = cal_set(set++);
            const auto t0 = std::chrono::steady_clock::now();
            fast_cpu_experts(il_cal, n_cal, cals, w4, x.data(), out.data());
            c_runs.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(c_runs.begin(), c_runs.end());
        const double mean = std::accumulate(c_runs.begin(), c_runs.end(), 0.0) / kCalReps / n_cal;
        const double med = 0.5 * (c_runs[kCalReps / 2 - 1] + c_runs[kCalReps / 2]) / n_cal;   // an expert's share
        cal_max = c_runs.back() / n_cal;
        if (cal_verbose)
            std::fprintf(stderr, "glm fast: CUDA%d %s lane calibration: an expert min %.3f / median %.3f / mean %.3f / "
                                 "max %.3f ms (%d runs of %d)\n", dev_, who, c_runs.front() / n_cal, med, mean,
                         c_runs.back() / n_cal, kCalReps, n_cal);
        return med;
    };
    // the CPU's own time (the prompt path stages experts to the CPU threads by it, whatever computes the decode's lane),
    // then the iGPU lane's: it keeps the decode's lane only when it is the faster (MANTIC_IGPU=1: always)
    const mantic_igpu_experts_fn igpu = F->igpu_experts;
    F->igpu_experts = nullptr;
    // (issue #24: another job on the CPU through the start-up - a build - timed an expert at 0.923 ms where the quiet
    //  box takes 0.155, and the decode's table gave the CPU 2 of 8 RAM-tier experts instead of 6 for the whole process.
    //  When the timing looks disturbed - other work runnable on a quarter of the CPUs, or the slowest run over 3x the
    //  median - it is taken again up to 3 times, 1 s apart, and the lowest median kept)
    const auto others_running = [] {
        FILE* fp = std::fopen("/proc/stat", "r");
        int n = -1;
        if (fp != nullptr) {
            char line[256];
            while (std::fgets(line, sizeof line, fp) != nullptr)
                if (std::sscanf(line, "procs_running %d", &n) == 1) break;
            std::fclose(fp);
        }
        // less this process's own running threads (the pool's workers spin 20 ms after a run, the tier warm-up's readers)
        int own = 0;
        if (DIR* d = opendir("/proc/self/task")) {
            while (const dirent* e = readdir(d)) {
                if (e->d_name[0] == '.') continue;
                char path[64], buf[512];
                std::snprintf(path, sizeof path, "/proc/self/task/%s/stat", e->d_name);
                if (FILE* ft = std::fopen(path, "r")) {
                    const size_t got = std::fread(buf, 1, sizeof buf - 1, ft);
                    std::fclose(ft);
                    buf[got] = 0;
                    const char* rp = std::strrchr(buf, ')');   // "pid (comm) S ..."
                    if (rp != nullptr && rp[1] == ' ' && rp[2] == 'R') ++own;
                }
            }
            closedir(d);
        }
        return std::max(0, n - std::max(1, own));
    };
    const int n_hw = std::max(1, (int) std::thread::hardware_concurrency());
    double cpu_ms = time_lane("CPU");
    {
        const char* rv = getenv("MANTIC_CPU_CAL_RETRY");
        const int retries = rv != nullptr ? std::max(0, std::atoi(rv)) : 3;
        int busy = others_running();
        double spread = cal_max / std::max(1e-9, cpu_ms);
        for (int r = 0; r < retries && (busy * 4 >= n_hw || spread > 3.0); ++r) {
            const double first = cpu_ms;
            std::this_thread::sleep_for(std::chrono::seconds(1));
            const double again = time_lane("CPU");
            cpu_ms = std::min(cpu_ms, again);
            std::fprintf(stderr, "glm fast: CUDA%d CPU lane calibration disturbed (%d other tasks running on %d CPUs, "
                                 "slowest run %.1fx the median): timed again, %.3f -> %.3f ms an expert\n", dev_, busy,
                         n_hw, spread, first, cpu_ms);
            busy = others_running();
            spread = cal_max / std::max(1e-9, again);
        }
        if (busy * 4 >= n_hw)
            std::fprintf(stderr, "glm fast: CUDA%d CPU lane: the CPU is still busy (%d other tasks running) - the decode's "
                                 "CPU / PCIe split may be off for this process (MANTIC_CPU_PLAN sets it by hand)\n",
                         dev_, busy);
    }
    double c_ms = cpu_ms;
    if (igpu != nullptr) {
        F->igpu_experts = igpu;
        // A kernel-driver stall (see fast_cpu_experts) while the lane is timed sends its calls to the CPU threads past
        // the 20 ms deadline, and the median then times the CPU: v1.3.13, a call held 11 s right after the start ->
        // "an expert 0.129 ms vs 0.124 on the CPU" and the whole session decoded on the CPU lane, ~45 tok/s against
        // ~75.  A timing counts only when every call ran on the iGPU and none took 500 ms; otherwise wait until the
        // lane takes 16 calls in a row again and time it again, up to MANTIC_IGPU_CAL_WAIT_S (60) in all.  No clean
        // timing by then: the iGPU keeps the lane (each stalled call goes to the CPU threads anyway)
        static const double wait_s = [] {
            const char* v = getenv("MANTIC_IGPU_CAL_WAIT_S");
            return v != nullptr ? std::max(0.0, std::atof(v)) : 60.0;
        }();
        const auto tw0 = std::chrono::steady_clock::now();
        const auto waited = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        };
        double ig_ms = 0.0;
        bool clean = false;
        for (;;) {
            const uint64_t f0 = F->igpu_falls.load();
            ig_ms = time_lane("iGPU");
            const uint64_t falls = F->igpu_falls.load() - f0;
            clean = falls == 0 && cal_max * n_cal < 500.0;
            if (clean || F->igpu_experts == nullptr || waited() >= wait_s) break;
            std::fprintf(stderr, "glm fast: CUDA%d iGPU lane: the timing hit a stall (%llu calls went to the CPU, the "
                                 "slowest %.0f ms) - timing it again once it takes calls\n",
                         dev_, (unsigned long long) falls, cal_max * n_cal);
            for (int run = 0; run < 16 && F->igpu_experts != nullptr && waited() < wait_s;) {
                const uint64_t c0 = F->igpu_calls.load();
                fast_cpu_experts(il_cal, n_cal, cal_set(set++), w4, x.data(), out.data());
                if (F->igpu_calls.load() > c0) {
                    ++run;
                } else {
                    run = 0;
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }
        }
        const char* on = getenv("MANTIC_IGPU");
        const bool failed = F->igpu_experts == nullptr;
        const bool keep = !failed && (!clean || ig_ms < cpu_ms || (on != nullptr && std::atoi(on) == 1));
        if (clean || failed)
            std::fprintf(stderr, "glm fast: CUDA%d iGPU lane: an expert %.3f ms vs %.3f on the CPU's %d threads -> %s\n",
                         dev_, ig_ms, cpu_ms, threads, keep ? "the iGPU computes the lane" : "the CPU (faster here)");
        else
            std::fprintf(stderr, "glm fast: CUDA%d iGPU lane: no clean timing in %.0f s (the kernel driver stalling it) "
                                 "- the iGPU computes the lane, a stalled call goes to the CPU's %d threads\n",
                         dev_, waited(), threads);
        if (keep && clean) c_ms = ig_ms;   // (not clean: the split below is planned on the CPU's time)
        else if (!keep) F->igpu_experts = nullptr;

    }
    const size_t blob = F->L[(size_t) il_cal].blob;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    double p_ms = 0.0;
    // the link is timed with the GPU awake (see link_wake): 400 ms for the clocks and the link to ramp up, then
    // 1.1 s of the kernel left for both measurements below
    cudaStream_t wake = nullptr;
    if (cudaStreamCreateWithFlags(&wake, cudaStreamNonBlocking) == cudaSuccess) {
        link_wake<<<1, 1, 0, wake>>>(1500ull * 1000000ull);
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
    }
    for (int rep = 0; rep < 24; ++rep) {
        cudaEventRecord(e0, F->cs);
        cudaMemcpyAsync(F->scratch, cal, blob, cudaMemcpyHostToDevice, F->cs);
        cudaEventRecord(e1, F->cs);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        if (rep >= 8) p_ms += ms;
    }
    p_ms /= 16.0;
    // ... and the decode's own PCIe path: moe_fetch's SMs reading the host-mapped blob (zero copy), not the copy engine.
    // On PCIe Gen4 x4 (Ryzen AI Max+ 395 + RTX 5090) it is slower than the DMA copy above, and a split planned on the
    // DMA time sent the 8th of 8 RAM-tier experts over PCIe where the CPU alone was ~10% faster a token
    std::vector<float> z_runs;
    for (int rep = 0; rep < 24; ++rep) {
        cudaEventRecord(e0, F->cs);
        gf::zero_copy(cal, F->scratch, blob, F->cs);
        cudaEventRecord(e1, F->cs);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        if (rep >= 8 && cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms > 0.0f) z_runs.push_back(ms);
    }
    double pz_ms = p_ms;
    if (!z_runs.empty()) {
        std::sort(z_runs.begin(), z_runs.end());
        pz_ms = z_runs[z_runs.size() / 2];
    }
    if (getenv("MANTIC_CPU_CAL_VERBOSE") != nullptr)
        std::fprintf(stderr, "glm fast: CUDA%d CPU lane calibration: an expert over PCIe %.3f ms by the copy engine, %.3f "
                             "ms the decode's way (SMs reading host memory)\n", dev_, p_ms, pz_ms);
    // ... and its streaming rate - copies back to back, the way the prompt path stages experts (a 3090 on PCIe 3.0 x8:
    // 2.09 ms for one copy, 1.57 a copy in a stream): the prompt's CPU / PCIe split plans with this one
    double ps_ms = p_ms;
    {
        cudaEventRecord(e0, F->cs);
        for (int rep = 0; rep < 8; ++rep) cudaMemcpyAsync(F->scratch, cal, blob, cudaMemcpyHostToDevice, F->cs);
        cudaEventRecord(e1, F->cs);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms > 0.0f) ps_ms = std::min(p_ms, (double) ms / 8.0);
    }
    if (wake != nullptr) {
        cudaStreamSynchronize(wake);
        cudaStreamDestroy(wake);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    F->cpu_c_ms = cpu_ms;   // (the prompt path splits its staged experts by them too: the CPU's own)
    F->cpu_p_ms = p_ms;
    F->cpu_ps_ms = ps_ms;
    // the split: k of f to the host minimises max(PCIe (f - k) p, lane overhead + k c); ties keep the PCIe lane.  p is
    // the decode's own PCIe path (zero copy, above), the slower of the two timings
    const double over_ms = 0.04;
    const double pd_ms = std::max(p_ms, pz_ms);
    unsigned long long plan = 0;
    std::string tab;
    const char* pv = getenv("MANTIC_CPU_PLAN");
    // MANTIC_PCIE_SHARE=<0..1> (setup's calibration): the share of a route's RAM-tier experts that go over PCIe
    const char* sv = getenv("MANTIC_PCIE_SHARE");
    const double share = sv != nullptr ? std::max(0.0, std::min(1.0, std::atof(sv))) : -1.0;
    for (int f = 0; f <= plan_f(g); ++f) {
        int k = 0;
        if (pv != nullptr) {
            k = f < (int) std::strlen(pv) ? std::max(0, std::min(f, pv[f] - '0')) : 0;
        } else if (share >= 0.0) {
            k = f - (int) std::lround(share * f);
        } else {
            double best = pd_ms * f;
            for (int kk = 1; kk <= f; ++kk) {
                const double t = std::max(pd_ms * (f - kk), over_ms + c_ms * kk);
                if (t < best - 1e-9) {
                    best = t;
                    k = kk;
                }
            }
        }
        plan |= (unsigned long long) k << (4 * f);
        tab += " " + std::to_string(k);
    }
    // (kept with MANTIC_PCIE_SHARE_LATE: a request can start with the lane idle and move to it later)
    if (plan == 0ull && getenv("MANTIC_PCIE_SHARE_LATE") == nullptr) {
        std::fprintf(stderr, "glm fast: CUDA%d CPU lane off: an expert %.3f ms on the CPU vs %.3f ms over PCIe\n", dev_,
                     c_ms, pd_ms);
        F->cpu_pool.reset();
        return true;
    }
    F->cpu_plan = plan;
    F->cpu_plan_start = plan;
    // MANTIC_PCIE_SHARE_LATE=<share>[:<steps>] (issue #14): each request starts on the plan above and moves to this
    // share after <steps> token boundaries (default 256). A lower share copies fewer experts over PCIe, and so promotes
    // fewer into VRAM: set from the start it leaves the startup's pool in place (Ornith on a DDR4 desktop: share 0
    // from the start 21 tokens/s, the engine's own 24.7, share 0 once the own share had filled the pool 34.7)
    if (const char* lv = getenv("MANTIC_PCIE_SHARE_LATE")) {
        const double ls = std::max(0.0, std::min(1.0, std::atof(lv)));
        const char* colon = std::strchr(lv, ':');
        for (int f = 0; f <= plan_f(g); ++f) F->cpu_plan_late |= (unsigned long long) (f - (int) std::lround(ls * f)) << (4 * f);
        // <share>:settle[:<window>[:<gain>[:<drop>]]]: the switch follows the pool, not the request (#14: the warm
        // state the --deep sweep measures builds over several answers, and the per-request switch never reached it)
        if (colon != nullptr && std::strncmp(colon + 1, "settle", 6) == 0) {
            F->settle = true;
            const char* p = colon + 7;
            double v[3] = {(double) F->settle_win, F->settle_eps * 100.0, F->settle_drop * 100.0};
            for (int i = 0; i < 3 && *p == ':'; ++i) {
                v[i] = std::atof(p + 1);
                p = std::strchr(p + 1, ':');
                if (p == nullptr) break;
            }
            F->settle_win = std::max(16, (int) v[0]);
            F->settle_eps = std::max(0.0, v[1]) / 100.0;
            F->settle_drop = std::max(0.0, v[2]) / 100.0;
            std::fprintf(stderr, "glm fast: CUDA%d CPU lane: share %.2f once the VRAM hit rate settles (windows of %d "
                                 "token steps, gain < %.1f points; back when it falls %.1f points) "
                                 "(MANTIC_PCIE_SHARE_LATE)\n", dev_, ls, F->settle_win, F->settle_eps * 100.0,
                         F->settle_drop * 100.0);
        } else {
            F->late_after = colon != nullptr ? std::max(1, std::atoi(colon + 1)) : 256;
            F->late_done = false;
            std::fprintf(stderr, "glm fast: CUDA%d CPU lane: share %.2f after %d token steps of each request "
                                 "(MANTIC_PCIE_SHARE_LATE)\n", dev_, ls, F->late_after);
        }
    }
    // THE LEAN (issue #23): the split above hides the CPU lane behind the PCIe lane, and so keeps one expert of a route
    // on the link whenever the CPU's whole route would take longer than that one copy.  On a box whose CPU does an
    // expert much faster than the link, that one copy is dearer than it looks: both lanes read the same DRAM, and the
    // copy's zero-copy kernel sits on the compute stream before the layer's experts (an RTX A2000 8 GB on Gen4 x8,
    // Ryzen 9 7940HX: 0.055 ms on the CPU vs 0.282 over PCIe; the split kept 7 of 8 on the CPU at 16.8 tok/s, every
    // one of them 18.5 - and an H100 reported 0.099 vs 0.448 the same way).  When the CPU is MANTIC_LANE_LEAN (4)
    // times faster, every RAM-tier expert goes to the CPU - once the pool has settled (the ":settle" switch below,
    // issue #14: from the start, the lane's share alone would never refill the pool after a prompt), and back when
    // the hit rate falls.  0 keeps the split; MANTIC_PCIE_SHARE / _LATE / CPU_PLAN set by hand win.  A card
    // whose split already sends every RAM-tier expert to the CPU (a Gen4 x4 / OCuLink link) is as before.
    static const double lean = [] {
        const char* v = getenv("MANTIC_LANE_LEAN");
        return v != nullptr ? std::max(0.0, std::atof(v)) : 4.0;
    }();
    if (lean > 0.0 && pv == nullptr && sv == nullptr && getenv("MANTIC_PCIE_SHARE_LATE") == nullptr &&
        c_ms * lean <= pd_ms) {
        unsigned long long all_cpu = 0ull;
        for (int f = 0; f <= plan_f(g); ++f) all_cpu |= (unsigned long long) f << (4 * f);
        if (plan != all_cpu) {
            F->cpu_plan_late = all_cpu;
            F->settle = true;
            std::fprintf(stderr, "glm fast: CUDA%d CPU lane: the CPU does an expert %.1fx faster than the link - every "
                                 "RAM-tier expert goes to the CPU once the pool settles (windows of %d token steps), the "
                                 "split below until then and when the VRAM hits fall (MANTIC_LANE_LEAN=0 keeps the "
                                 "split)\n", dev_, pd_ms / std::max(1e-6, c_ms), F->settle_win);
        }
    }
    F->md.cpu_seq = F->cpu_seq_d;
    F->md.cpu_ans = dp;
    // the route counts that pick the coldest RAM-tier experts for the host, seeded with the tiers' LFU counts
    // (MANTIC_CPU_COLD=0: the last ones in route order instead)
    const char* cv = getenv("MANTIC_CPU_COLD");
    if ((cv == nullptr || std::atoi(cv) != 0) && F->cnt.size() == (size_t) F->n_keys) {
        if (cudaMalloc((void**) &F->dcnt_d, (size_t) F->n_keys * sizeof(unsigned int)) != cudaSuccess) {
            err = "glm fast: the CPU lane's route counts did not allocate";
            return false;
        }
        cudaMemcpy(F->dcnt_d, F->cnt.data(), (size_t) F->n_keys * sizeof(unsigned int), cudaMemcpyHostToDevice);
        F->md.dcnt = F->dcnt_d;
    }
    std::fprintf(stderr, "glm fast: CUDA%d CPU lane: %d threads%s, an expert %.3f ms on the CPU vs %.3f ms over PCIe -> "
                         "of 0..8 RAM-tier experts the CPU takes%s\n", dev_, threads,
                 shared ? " (one pool, shared by the split's GPUs)"
                 : pin_cpus.empty() ? ""
                 : (" on " + std::to_string(pin_cpus.size()) + " CPUs of its own" +
                    (pin_node >= 0 ? " (NUMA node " + std::to_string(pin_node) + ")" : std::string())).c_str(),
                 c_ms, pd_ms, tab.c_str());
    // MANTIC_CPU_LANE_CHECK=1: the calibration expert on one normalised input three ways - the device's decode
    // kernels, the CPU lane, and a double-precision reference from ggml's dequantised rows - and their distances
    if (getenv("MANTIC_CPU_LANE_CHECK") != nullptr) {
        const int E = g.n_embd, FFE = g.n_ff_exp;
        const auto& Ly = F->L[(size_t) il_cal];
        const auto& nf = F->cpu_fmt[(size_t) il_cal];
        float *dh = nullptr, *dw = nullptr, *dx = nullptr, *dout = nullptr;
        void *dxq = nullptr, *dhq = nullptr;
        cudaMalloc(&dh, (size_t) E * 4);
        cudaMalloc(&dw, (size_t) E * 4);
        cudaMalloc(&dx, (size_t) E * 4);
        cudaMalloc(&dout, (size_t) E * 4);
        cudaMalloc(&dxq, (size_t) E / 32 * 36);
        cudaMalloc(&dhq, (size_t) 8 * FFE / 32 * 36);
        std::vector<float> h((size_t) E), ones((size_t) E, 1.0f), xc((size_t) E), og((size_t) E), oc((size_t) E);
        for (int i = 0; i < E; ++i) h[(size_t) i] = std::sin(0.71f * i) + ((i % 97) == 0 ? 6.0f : 0.0f);
        cudaMemcpy(dh, h.data(), (size_t) E * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, ones.data(), (size_t) E * 4, cudaMemcpyHostToDevice);
        gf::rms_q8(dh, nullptr, dw, g.norm_eps, E, dx, dxq, F->cs);
        cudaMemcpyAsync(F->scratch, cal, blob, cudaMemcpyHostToDevice, F->cs);
        const unsigned long long sp = (unsigned long long) F->scratch;
        const float one = 1.0f;
        cudaMemcpyAsync(F->md.plan_ptr, &sp, 8, cudaMemcpyHostToDevice, F->cs);
        cudaMemcpyAsync(F->md.plan_w, &one, 4, cudaMemcpyHostToDevice, F->cs);
        cudaMemsetAsync(F->md.cpu_flag, 0, 4, F->cs);
        gf::moe_gate_up(Ly.gu_type, F->md, 1, E, FFE, g.swiglu_exp, dxq, dhq, nullptr, 0, nullptr, 0, nullptr, F->cs);
        gf::moe_down(Ly.d_type, F->md, 1, E, FFE, Ly.down_off, dhq, nullptr, dout, F->cs);
        cudaMemcpyAsync(xc.data(), dx, (size_t) E * 4, cudaMemcpyDeviceToHost, F->cs);
        cudaMemcpyAsync(og.data(), dout, (size_t) E * 4, cudaMemcpyDeviceToHost, F->cs);
        cudaStreamSynchronize(F->cs);
        fast_cpu_experts(il_cal, 1, &cal, &one, xc.data(), oc.data());
        // the reference: rows dequantised by ggml, dots in double
        const ggml_type_traits* tg = ggml_get_type_traits((ggml_type) Ly.gu_type);
        const ggml_type_traits* td = ggml_get_type_traits((ggml_type) Ly.d_type);
        std::vector<float> row((size_t) std::max(E, FFE));
        std::vector<double> hr((size_t) FFE), orf((size_t) E);
        for (int r = 0; r < FFE; ++r) {
            double gs = 0.0, us = 0.0;
            tg->to_float(cal + (size_t) r * nf.gu_row, row.data(), E);
            for (int i = 0; i < E; ++i) gs += (double) row[(size_t) i] * xc[(size_t) i];
            tg->to_float(cal + Ly.gu_bytes + (size_t) r * nf.gu_row, row.data(), E);
            for (int i = 0; i < E; ++i) us += (double) row[(size_t) i] * xc[(size_t) i];
            const double lim = g.swiglu_exp;
            gs = std::min(gs, lim);
            us = std::min(std::max(us, -lim), lim);
            hr[(size_t) r] = gs / (1.0 + std::exp(-gs)) * us;
        }
        for (int r = 0; r < E; ++r) {
            double s = 0.0;
            td->to_float(cal + Ly.down_off + (size_t) r * nf.d_row, row.data(), FFE);
            for (int j = 0; j < FFE; ++j) s += (double) row[(size_t) j] * hr[(size_t) j];
            orf[(size_t) r] = s;
        }
        double nr = 0, eg = 0, ec = 0, egc = 0;
        for (int r = 0; r < E; ++r) {
            nr += orf[(size_t) r] * orf[(size_t) r];
            eg += (og[(size_t) r] - orf[(size_t) r]) * (og[(size_t) r] - orf[(size_t) r]);
            ec += (oc[(size_t) r] - orf[(size_t) r]) * (oc[(size_t) r] - orf[(size_t) r]);
            egc += (double) (og[(size_t) r] - oc[(size_t) r]) * (og[(size_t) r] - oc[(size_t) r]);
        }
        std::fprintf(stderr, "glm fast: CPU lane check (layer %d, types %d/%d): relative L2 error vs the double "
                             "reference: device %.5f, CPU lane %.5f; device vs CPU lane %.5f\n", il_cal, Ly.gu_type,
                     Ly.d_type, std::sqrt(eg / nr), std::sqrt(ec / nr), std::sqrt(egc / nr));
        cudaFree(dh);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dout);
        cudaFree(dxq);
        cudaFree(dhq);
    }
    return true;
}

// ---------------------------------------------------------------- the usage profile
// Where this machine's expert usage is kept between sessions: MANTIC_USAGE=<file> (0: none), else
// expert_usage.txt in the pack's folder.
std::string Ds41Model::usage_path() const {
    const char* u = getenv("MANTIC_USAGE");
    if (u != nullptr) return std::string(u) == "0" ? std::string() : std::string(u);
    return pack_dir_.empty() ? std::string() : pack_dir_ + "/expert_usage.txt";
}

// Every half's long-memory routes ("layer e:count ..."), one file, written whole and renamed into place.
bool Ds41Model::save_usage() {
    const std::string up = usage_path();
    if (up.empty() || fast_ == nullptr) return false;
    std::string out = "# mantic expert usage: routes per expert across sessions (the warm-up fills the tiers in this "
                      "order)\n";
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        FastState* F = m->fast_;
        if (F == nullptr || F->usage.empty()) continue;
        std::vector<uint32_t> u;
        {
            std::lock_guard<std::mutex> lk(F->mu);
            u = F->usage;
        }
        if (F->usage_base.size() == u.size()) {   // (record only: earlier sessions' counts, added here alone)
            uint64_t top = 0;
            for (size_t i = 0; i < u.size(); ++i) top = std::max<uint64_t>(top, (uint64_t) u[i] + F->usage_base[i]);
            const int shift = top >= (1ull << 30) ? 1 : 0;   // the long memory's own halving rule
            for (size_t i = 0; i < u.size(); ++i) u[i] = (uint32_t) (((uint64_t) u[i] + F->usage_base[i]) >> shift);
        }
        const int NE = m->g_.n_expert;
        for (int il = m->l0_; il < m->lt_; ++il) {
            std::string line = std::to_string(il);
            bool any = false;
            for (int e = 0; e < NE; ++e) {
                const uint32_t n = u[(size_t) il * NE + e];
                if (n == 0) continue;
                line += " " + std::to_string(e) + ":" + std::to_string(n);
                any = true;
            }
            if (any) out += line + "\n";
        }
    }
    const std::string tmp = up + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return false;
        f << out;
        if (!f) return false;
    }
    return std::rename(tmp.c_str(), up.c_str()) == 0;
}

// ---------------------------------------------------------------- load-time warm-up
// VRAM and the pinned RAM tier together hold (nearly) every routed expert, so the whole model is streamed from the
// shards ONCE at load: each layer's most frequently routed experts (the pack's expert_prior.txt, written by
// tools/expert_prior.py from routing traces; id order without it) fill its VRAM slots - all but the spares - and
// the rest fill the RAM tier (a few slots per class stay free for disk reads).  The first request then runs warm and
// the disk is touched again only for experts that fit nowhere.  MANTIC_WARM=0 skips it (the tiers fill on demand).
bool Ds41Model::fast_warm(std::string& err) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    const auto t0 = std::chrono::steady_clock::now();
    const int NL = g.n_layers + 1;
    std::vector<std::vector<int>> order((size_t) NL);
    {
        std::ifstream pf(pack_dir_ + "/expert_prior.txt");
        std::string line;
        while (std::getline(pf, line)) {
            std::istringstream ss(line);
            int il = -1, e = 0;
            ss >> il;
            if (il < 0 || il >= NL) continue;
            while (ss >> e)
                if (e >= 0 && e < g.n_expert) order[(size_t) il].push_back(e);
        }
    }
    // THIS user's experts first: the usage profile of earlier sessions (save_usage) leads each layer's order, its
    // counts become the long memory again, and the LFU counts start from them scaled to at most 32 (enough to keep
    // the profile's experts against one-off routes, little enough that a new task takes over within ~100 tokens;
    // a restart then hits ~75% instead of ~67% over the first 50 tokens on one V100, simulated)
    // the routing profile's counts per expert id (expert_counts.txt), for the blend below
    std::vector<std::vector<double>> pcount((size_t) NL);
    {
        std::ifstream cf(expert_counts_path(pack_dir_));
        std::string line;
        while (std::getline(cf, line)) {
            std::istringstream ss(line);
            int il = -1;
            double c = 0;
            ss >> il;
            if (il < 0 || il >= NL) continue;
            while (ss >> c) pcount[(size_t) il].push_back(c);
        }
    }
    // no expert_prior.txt (a pack with only the counts, or the shipped profile MANTIC_PRIOR points at): each
    // layer's order from the counts, the way tools/expert_prior.py writes it (most routed first, ties by id)
    {
        bool any = false;
        for (const auto& o : order) any = any || !o.empty();
        int n_cnt = 0;
        for (int il = 0; il < NL && !any; ++il) {
            const auto& c = pcount[(size_t) il];
            if (c.empty()) continue;
            std::vector<int> o((size_t) g.n_expert);
            std::iota(o.begin(), o.end(), 0);
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) {
                const double ca = (size_t) a < c.size() ? c[(size_t) a] : 0.0, cb = (size_t) b < c.size() ? c[(size_t) b] : 0.0;
                return ca > cb;
            });
            order[(size_t) il].swap(o);
            ++n_cnt;
        }
        if (n_cnt > 0)
            std::fprintf(stderr, "glm fast: CUDA%d the warm-up follows the routing profile %s (%d layers)\n", dev_,
                         expert_counts_path(pack_dir_).c_str(), n_cnt);
    }
    static const double profile_w = [] {
        const char* v = getenv("MANTIC_PROFILE_WEIGHT");
        return v != nullptr ? std::max(0.0, std::atof(v)) : 1.0;
    }();
    int n_blend = 0;
    const std::string up = usage_path();
    int n_prof = 0;
    std::vector<char> useeded((size_t) NL, 0);   // layers whose LFU counts the usage profile seeded
    // MANTIC_USAGE_SEED=0: the profile is only RECORDED - its counts carry on across restarts (save_usage), but
    // they neither lead the warm-up order nor seed the LFU counts, so serving behaves as it does without a profile.
    // For collecting this machine's routes (tools/shape_ds41_router.py, tools/record_ds41_usage.py profile) where
    // the seeded tiers measured worse (see MANTIC_SEED_PRIOR below)
    static const bool usage_seed = [] {
        const char* v = getenv("MANTIC_USAGE_SEED");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!up.empty()) {
        std::ifstream uf(up);
        std::string line;
        while (std::getline(uf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int il = -1;
            ss >> il;
            if (il < l0_ || il >= lt_ || !F->L[(size_t) il].moe) continue;
            std::vector<std::pair<uint32_t, int>> v;
            std::string tok;
            while (ss >> tok) {
                const size_t c = tok.find(':');
                if (c == std::string::npos) continue;
                const int e = std::atoi(tok.substr(0, c).c_str());
                const uint32_t n = (uint32_t) std::strtoul(tok.substr(c + 1).c_str(), nullptr, 10);
                if (e >= 0 && e < g.n_expert && n > 0) v.emplace_back(n, e);
            }
            if (v.empty()) continue;
            std::sort(v.rbegin(), v.rend());
            if (!usage_seed) {
                if (F->usage_base.empty()) F->usage_base.assign(F->usage.size(), 0);
                for (auto& p : v) F->usage_base[(size_t) il * g.n_expert + p.second] = p.first;
                ++n_prof;
                continue;
            }
            std::vector<int> o;
            for (auto& p : v) {
                o.push_back(p.second);
                const size_t key = (size_t) il * g.n_expert + p.second;
                F->usage[key] = p.first;
                F->cnt[key] = (uint32_t) std::max<uint64_t>(1, (uint64_t) 32 * p.first / v.front().first);
            }
            // with the pack's routing profile (expert_counts.txt, tools/expert_prior.py over a broad corpus): the
            // order is the blend of the two shares - this machine's history, and the profile, which corrects what the
            // history over-represents (one task, a benchmark) and ranks what it never routed
            if (!pcount[(size_t) il].empty() && profile_w > 0.0) {
                double ut = 0.0, pt = 0.0;
                for (auto& p : v) ut += p.first;
                for (double c : pcount[(size_t) il]) pt += c;
                if (ut > 0.0 && pt > 0.0) {
                    std::vector<double> score((size_t) g.n_expert, 0.0);
                    for (auto& p : v) score[(size_t) p.second] += p.first / ut;
                    for (size_t e = 0; e < pcount[(size_t) il].size() && e < score.size(); ++e)
                        score[e] += profile_w * pcount[(size_t) il][e] / pt;
                    o.resize((size_t) g.n_expert);
                    std::iota(o.begin(), o.end(), 0);
                    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; });
                    ++n_blend;
                }
            }
            o.insert(o.end(), order[(size_t) il].begin(), order[(size_t) il].end());
            order[(size_t) il].swap(o);
            useeded[(size_t) il] = 1;
            ++n_prof;
        }
        if (n_prof > 0 && !usage_seed)
            std::fprintf(stderr, "glm fast: CUDA%d this machine's usage profile is recorded only (%s, %d layers, "
                                 "MANTIC_USAGE_SEED=0)\n", dev_, up.c_str(), n_prof);
        else if (n_prof > 0)
            std::fprintf(stderr, "glm fast: CUDA%d the tiers follow this machine's usage profile (%s, %d layers%s)\n", dev_,
                         up.c_str(), n_prof, n_blend > 0 ? ", blended with the pack's routing profile" : "");
    }
    // Without a usage profile every LFU count started at 0, and the eviction rules then broke every tie on slot
    // order and recency: the boundary's VRAM victim was DROPPED to disk instead of demoted (rc_min < bc never held
    // with both at 0), and the RAM victim was whichever landed first.  DeepSeek V4.1 (nazeshinjite Q2, seq0): 1,255
    // VRAM drops in 512 tokens, 31% of the disk reads in the first 64 tokens.  The pack's routing profile seeds the
    // counts the way the usage profile does (at most 32 a layer, relative to the layer's hottest expert).
    // MANTIC_SEED_PRIOR=1 - measured WORSE on V4.1 (seq0 512: 53.6 -> 61.6 ms/token, RAM re-reads 450 -> 774):
    // the seeded counts protect the profile's experts against the text's own, as a session usage file did.  Off.
    static const bool seed_prior = [] {
        const char* v = getenv("MANTIC_SEED_PRIOR");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (seed_prior) {
        int n_seed = 0;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe || useeded[(size_t) il] || pcount[(size_t) il].empty()) continue;
            double mx = 0.0;
            for (double c : pcount[(size_t) il]) mx = std::max(mx, c);
            if (mx <= 0.0) continue;
            for (size_t e = 0; e < pcount[(size_t) il].size() && e < (size_t) g.n_expert; ++e)
                if (pcount[(size_t) il][e] > 0.0)
                    F->cnt[(size_t) il * g.n_expert + e] =
                        (uint32_t) std::max(1.0, std::floor(32.0 * pcount[(size_t) il][e] / mx));
            ++n_seed;
        }
        if (n_seed > 0)
            std::fprintf(stderr, "glm fast: CUDA%d LFU counts seeded from the pack's routing profile (%d layers)\n", dev_,
                         n_seed);
    }
    for (int il = 0; il < NL; ++il) {
        auto& o = order[(size_t) il];
        std::vector<char> seen((size_t) g.n_expert, 0);
        std::vector<int> clean;
        for (int e : o)
            if (!seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                clean.push_back(e);
            }
        for (int e = 0; e < g.n_expert; ++e)
            if (!seen[(size_t) e]) clean.push_back(e);
        o.swap(clean);
    }
    struct Job {
        int il, e;
        uint8_t* dst;    // the RAM slot, or the VRAM slot (staged)
        bool vram;
    };
    std::vector<Job> jobs;
    const size_t N = (size_t) F->n_keys;
    std::vector<unsigned long long> th(2 * N + (size_t) NL * gf::kSpares, 0ull);
    std::vector<int> next((size_t) NL, 0);
    for (int il = l0_; il < lt_; ++il) {
        if (!F->L[(size_t) il].moe) continue;
        auto& P = F->lp[(size_t) il];
        const int nv = fast::warm_pool_slots(F->unified_memory, P.n, g.n_expert, gf::kSpares);
        for (int j = 0; j < nv; ++j) {
            const int e = order[(size_t) il][(size_t) j];
            const int key = il * g.n_expert + e;
            P.key[(size_t) j] = e;
            P.st[(size_t) j] = FastState::kResident;
            F->slot_of[(size_t) key] = j;
            th[(size_t) key] = (unsigned long long) P.slot_ptr(j);
            jobs.push_back(Job{il, e, P.slot_ptr(j), true});
        }
        next[(size_t) il] = nv;
    }
    // the RAM tier, round-robin over the layers so every layer gets its share of a class that cannot hold all
    std::vector<int> rfree(F->rc.size(), 0), rcur(F->rc.size(), 0);
    for (size_t c = 0; c < F->rc.size(); ++c) rfree[c] = F->rc[c].n;
    for (bool progress = true; progress;) {
        progress = false;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe || next[(size_t) il] >= g.n_expert) continue;
            const int c = F->layer_rc[(size_t) il];
            auto& R = F->rc[(size_t) c];
            if (rfree[(size_t) c] <= (F->ram_resident ? 0 : 4)) continue;   // resident: no disk-read slots to keep
            while (rcur[(size_t) c] < R.n && R.st[(size_t) rcur[(size_t) c]] != FastState::kRFree) ++rcur[(size_t) c];
            if (rcur[(size_t) c] >= R.n) continue;
            const int s = rcur[(size_t) c]++;
            const int e = order[(size_t) il][(size_t) next[(size_t) il]++];
            const int key = il * g.n_expert + e;
            R.key[(size_t) s] = key;
            R.st[(size_t) s] = FastState::kRHold;
            F->ram_of[(size_t) key] = s;
            th[N + (size_t) key] = (unsigned long long) (R.base + (size_t) s * R.stride);
            jobs.push_back(Job{il, e, R.base + (size_t) s * R.stride, false});
            --rfree[(size_t) c];
            progress = true;
        }
    }

    size_t done_bytes = 0, total_bytes = 0;
    for (const auto& j : jobs) total_bytes += F->L[(size_t) j.il].blob;
    int last_pct = -1;
    for (size_t b = 0; b < jobs.size(); b += 8) {
        const int nb = (int) std::min<size_t>(8, jobs.size() - b);
        const int parts = execution_pack_ ? 1 : 3;
        F->workers->run(nb * parts, [&](int job) {
            const Job& J = jobs[b + (size_t) (job / parts)];
            uint8_t* base = J.vram ? F->stage[(size_t) (job / parts)] : J.dst;
            if (parts == 1) fast_read_expert(J.il, J.e, base);
            else fast_read_part(J.il, J.e, job % parts, base);
        });
        for (int k = 0; k < nb; ++k) {
            const Job& J = jobs[b + (size_t) k];
            if (J.vram)
                cudaMemcpyAsync(J.dst, F->stage[(size_t) k], F->L[(size_t) J.il].blob, cudaMemcpyHostToDevice, F->copy);
            done_bytes += F->L[(size_t) J.il].blob;
        }
        cudaStreamSynchronize(F->copy);
        const int pct = (int) (100.0 * (double) done_bytes / (double) std::max<size_t>(1, total_bytes));
        if (pct / 10 != last_pct / 10) {
            last_pct = pct;
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "glm fast: CUDA%d warming the expert tiers %d%% (%.1f of %.1f GB, %.0f s)\n", dev_, pct,
                         (double) done_bytes / 1e9, (double) total_bytes / 1e9, s);
        }
    }
    if (F->read_failed.load()) { err = "expert read failed during warmup"; return false; }
    if (cudaMemcpy(F->tab, th.data(), th.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "glm fast: the warmed expert tables did not upload";
        return false;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "glm fast: CUDA%d tiers warm: %zu experts (%.1f GB) in %.0f s (%.2f GB/s)\n", dev_, jobs.size(),
                 (double) total_bytes / 1e9, s, (double) total_bytes / 1e9 / std::max(1e-9, s));
    return true;
}

void Ds41Model::fast_destroy() {
    FastState* F = fast_;
    if (F == nullptr) return;
    cudaSetDevice(dev_);
    dspark_report();
    dspark_destroy();
    prefill_destroy();
    F->quit.store(true);
    if (F->svc.joinable()) F->svc.join();
    if (F->expert_helper) {
        F->expert_helper->report("destroy");
        F->expert_helper.reset();
    }
    if (const uint64_t mc = F->cpu_multi_calls.load(); mc > 0)
        std::fprintf(stderr, "glm fast CPU lane CUDA%d: %llu verify-window calls of %.2f columns each, %.2f experts read "
                             "for %.2f uses\n", dev_, (unsigned long long) mc,
                     (double) F->cpu_multi_cols.load() / (double) mc, (double) F->cpu_multi_experts.load() / (double) mc,
                     (double) F->cpu_multi_uses.load() / (double) mc);
    {
        std::lock_guard<std::mutex> lk(F->ah_mu);
        F->ah_quit = true;
    }
    F->ah_cv.notify_all();
    for (auto& t : F->ah_th) t.join();
    F->workers.reset();
    F->cpu_pool.reset();
    if (F->cpu_ans_h) cudaFreeHost(F->cpu_ans_h);
    if (F->cpu_seq_d) cudaFree(F->cpu_seq_d);
    if (F->dcnt_d) cudaFree(F->dcnt_d);
    if (F->timing && F->ah_routes > 0) {
        std::string ov;
        for (int d = 0; d < F->n_ahead; ++d)
            ov += " " + std::to_string(d + 1) + ":" +
                  std::to_string((double) F->ah_ov[d] / (double) std::max<uint64_t>(1, F->ah_npred[d])).substr(0, 4);
        std::string cov;
        for (int d = 0; d < F->n_ahead; ++d)
            cov += " " + std::to_string(d + 1) + ":" +
                   std::to_string(100.0 * (double) F->ah_disk_cov[d] / (double) std::max<uint64_t>(1, F->ah_disk))
                       .substr(0, 4) + "%";
        std::fprintf(stderr,
                     "glm fast ahead CUDA%d: of 8 experts predicted d layers early%s | disk misses %llu, named d early%s, "
                     "by any %.1f%% | reads issued %llu, used %llu (waited %llu, %.1f ms; taken over %llu), queue full %llu, "
                     "no free slot %llu\n",
                     dev_, ov.c_str(), (unsigned long long) F->ah_disk, cov.c_str(),
                     100.0 * (double) F->ah_disk_any / (double) std::max<uint64_t>(1, F->ah_disk),
                     (unsigned long long) F->ah_issued, (unsigned long long) F->ah_used,
                     (unsigned long long) F->ah_waited, (double) F->ah_wait_us.load() / 1000.0,
                     (unsigned long long) F->ah_stolen, (unsigned long long) F->ah_full,
                     (unsigned long long) F->ah_nofree);
    }
    if (F->timing && F->tokens > 0)
        std::fprintf(stderr, "glm fast timing: %llu tokens, %.2f ms/token\n", (unsigned long long) F->tokens,
                     F->ms / (double) F->tokens);
    if (F->timing && F->fill_issued > 0)
        std::fprintf(stderr, "glm fast RAM fill CUDA%d: %llu read into the RAM tier (%llu over a colder one), %llu "
                             "passed (no room)\n", dev_, (unsigned long long) F->fill_issued,
                     (unsigned long long) F->fill_evict, (unsigned long long) F->fill_passed);
    if (F->timing && F->hits.load() + F->misses.load() > 0)
        std::fprintf(stderr,
                     "glm fast tiers CUDA%d: vram hits %llu, ram fetches %llu, disk reads %llu (%.2f%% vram hit) | "
                     "promotions %llu (scratch %llu) demotions %llu drops %llu prefetches %llu | disk waits %llu, %.1f ms\n",
                     dev_, (unsigned long long) F->hits.load(), (unsigned long long) F->ram_hits.load(),
                     (unsigned long long) F->disk_reads.load(),
                     100.0 * (double) F->hits.load() / (double) std::max<uint64_t>(1, F->hits.load() + F->misses.load()),
                     (unsigned long long) F->promotions.load(), (unsigned long long) F->scratch_uses.load(),
                     (unsigned long long) F->demotions.load(), (unsigned long long) F->drops.load(),
                     (unsigned long long) F->prefetches.load(), (unsigned long long) F->miss_layers.load(),
                     (double) F->miss_us.load() / 1000.0);
    { dsv41_engram_report(); }
    if (const uint64_t m0 = mantic::core::shard_io::mirror_bytes[0].load(),
        m1 = mantic::core::shard_io::mirror_bytes[1].load();
        m1 > 0)
        std::fprintf(stderr,
                     "glm fast mirror CUDA%d: %.2f GB from the shards' drive, %.2f GB from the mirror "
                     "(%.1f%%)%s\n",
                     dev_, (double)m0 / 1e9, (double)m1 / 1e9, 100.0 * (double)m1 / (double)(m0 + m1),
                     mantic::core::shard_io::mirror_on() ? "" : " - the mirror was turned off by a read error");
    if (const uint64_t fb = mantic::core::shard_io::fallback_buffered.load(),
        fm = mantic::core::shard_io::fallback_mapped.load();
        fb > 0)
        std::fprintf(stderr,
                     "glm fast CUDA%d: %llu expert reads left the O_DIRECT path (buffered pread; %llu of them "
                     "copied from the mapping) - an SSD or filesystem that refuses O_DIRECT reads, or short reads\n",
                     dev_, (unsigned long long)fb, (unsigned long long)fm);
    if (F->disk_lane)
        std::fprintf(stderr,
                     "glm fast disk lane CUDA%d: %llu disk experts computed in RAM, %.1f ms; %llu evicted at "
                     "the miss\n",
                     dev_, (unsigned long long)F->dlane_experts.load(), (double)F->dlane_us.load() / 1000.0,
                     (unsigned long long)F->dlane_evict);
    if (F->timing && F->pred_n.load() > 0)
        std::fprintf(stderr, "glm fast predict CUDA%d: %.2f of 8 experts predicted one layer early; %.1f%% of the "
                             "non-resident ones (%llu)\n",
                     dev_, (double) F->pred_overlap.load() / (double) F->pred_n.load(),
                     100.0 * (double) F->pred_miss_hit.load() / (double) std::max<uint64_t>(1, F->pred_miss.load()),
                     (unsigned long long) F->pred_miss.load());
    if (F->prof_on && F->ptokens > 0) {
        std::vector<std::pair<double, std::string>> v;
        double tot = 0;
        for (auto& kv : F->pacc) {
            v.push_back({kv.second, kv.first});
            tot += kv.second;
        }
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "glm fast prof CUDA%d (%llu tokens, %.2f ms/token of GPU stream time):\n", dev_,
                     (unsigned long long) F->ptokens, tot / (double) F->ptokens);
        for (auto& e : v)
            std::fprintf(stderr, "  %-18s %7.3f ms/token  %5.1f%%\n", e.second.c_str(), e.first / (double) F->ptokens,
                         100.0 * e.first / tot);
    }
    for (auto e : F->pev) cudaEventDestroy(e);
    // (every resident sequence's snapshot and checkpoints: the bound one's are in the members)
    seqs_[(size_t) seq_cur_].snap = dsv4_snap_;
    seqs_[(size_t) seq_cur_].prefix_arena = dsv41_prefix_arena_;
    for (Seq& q : seqs_) {
        if (q.snap) cudaFree(q.snap);
        if (q.prefix_arena) cudaFree(q.prefix_arena);
        if (q.rings) cudaFree(q.rings);
        q.snap = q.prefix_arena = q.rings = nullptr;
    }
    dsv4_snap_ = nullptr;
    dsv41_prefix_arena_ = nullptr;
    dsv41_prefix_stride_ = 0;
    prefix_snapshots_clear();
    if (dsv4_state_) {
        cudaFree(dsv4_state_);
        dsv4_state_ = nullptr;
    }

    if (snap_) {
        cudaFree(snap_);
        snap_ = nullptr;
    }
    if (kda_bak_) {
        cudaFree(kda_bak_);
        kda_bak_ = nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        if (spec_hop_h_[i]) cudaFreeHost(spec_hop_h_[i]);
        if (spec_ev_hop_[i]) cudaEventDestroy(spec_ev_hop_[i]);
        spec_hop_h_[i] = nullptr;
        spec_ev_hop_[i] = nullptr;
    }
    if (spec_steps_ > 0)
        std::fprintf(stderr, "glm spec: %llu speculative positions, %.1f%% accepted\n", (unsigned long long) spec_steps_,
                     100.0 * (double) spec_hits_ / (double) spec_steps_);
    if (F->cs) cudaStreamSynchronize(F->cs);
    if (F->copy) cudaStreamSynchronize(F->copy);
    if (F->kda_graphs.captures || F->kda_graphs.replays)
        std::fprintf(stderr, "glm KDA graphs: %llu captures, %llu replays, %llu invalidations\n",
                     (unsigned long long) F->kda_graphs.captures,
                     (unsigned long long) F->kda_graphs.replays,
                     (unsigned long long) F->kda_graphs.invalidations);
    F->kda_graphs.clear();   // before the graph's buffers and streams are freed
    if (F->v41_refine != nullptr) {   // (MANTIC_DS41_DECODE_INDEX: what the refined index sources listed)
        unsigned long long st[3];
        mantic::kernels::dsv4::indexer_refined_stats(F->v41_refine, st);
        if (st[0] > 0)
            std::fprintf(stderr, "deepseek41 index: %llu refined calls, %.0f rows listed a call, %llu scored every row\n",
                         st[0], (double) st[1] / (double) st[0], st[2]);
    }
    if (F->v41_chk_bad != nullptr) {
        unsigned long long bad[2] = {0ull, 0ull};
        if (cudaMemcpy(bad, F->v41_chk_bad, sizeof(bad), cudaMemcpyDeviceToHost) != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "deepseek41 index check: %llu selections against the scalar path, %llu top-k and %llu "
                             "candidate-block selections differ\n", (unsigned long long) F->v41_chk_n, bad[0], bad[1]);
    }
    if (F->igpu_lib != nullptr) {   // (unregisters the RAM tier before it is freed)
        if (F->igpu_falls.load() > 0 || F->igpu_early.load() > 0)
            std::fprintf(stderr, "glm fast: iGPU lane: %llu calls (%llu started before their route's disk reads), %llu "
                                 "left to the CPU\n", (unsigned long long) F->igpu_calls.load(),
                         (unsigned long long) F->igpu_early.load(), (unsigned long long) F->igpu_falls.load());
        if (const uint64_t cc = F->igpu_cols_calls.load(); cc > 0 || F->igpu_cols_falls.load() > 0)
            std::fprintf(stderr, "glm fast: iGPU lane: %llu verify-window calls of %.2f columns each, %llu windows a call a column\n",
                         (unsigned long long) cc, cc > 0 ? (double) F->igpu_cols_cols.load() / (double) cc : 0.0,
                         (unsigned long long) F->igpu_cols_falls.load());
        if (auto cl = (mantic_igpu_close_fn) dlsym(F->igpu_lib, "mantic_igpu_close")) cl();
        F->igpu_experts = nullptr;
        F->igpu_rows = nullptr;
        F->igpu_rows_reserve = nullptr;
        F->igpu_rows_start = nullptr;
        F->igpu_rows_start_wait = nullptr;
        F->igpu_rows_finish = nullptr;
        F->igpu_reg = nullptr;
        F->igpu_unreg = nullptr;
    }
    for (auto& R : F->rc)
        if (R.base && R.registered) numa_pinned_free(R.base, (size_t) R.n * R.stride);
        else if (R.base) cudaFreeHost(R.base);
    for (auto& d : F->draining) cudaEventDestroy(d.ev);
    for (auto& m : F->bg) cudaEventDestroy(m.ev);
    for (auto e : F->ev_free) cudaEventDestroy(e);
    for (auto* sb : F->stage)
        if (sb) cudaFreeHost(sb);
    for (int ub = 0; ub < 2; ++ub) {
        if (F->upd_key_h[ub]) cudaFreeHost(F->upd_key_h[ub]);
        if (F->upd_val_h[ub]) cudaFreeHost(F->upd_val_h[ub]);
        if (F->upd_key_d[ub]) cudaFree(F->upd_key_d[ub]);
        if (F->upd_val_d[ub]) cudaFree(F->upd_val_d[ub]);
        if (F->upd_ev[ub]) cudaEventDestroy(F->upd_ev[ub]);
    }
    if (F->ring_h) cudaFreeHost(F->ring_h);
    if (F->md.route_error_d) cudaFree(F->md.route_error_d);
    if (F->resp_h) cudaFreeHost(F->resp_h);
    if (F->emb_h) cudaFreeHost(F->emb_h);
    if (F->router_bias_vl_d) cudaFree(F->router_bias_vl_d);
    if (F->tok_in_h) cudaFreeHost(F->tok_in_h);
    if (F->emb_tab_h) cudaFreeHost(F->emb_tab_h);
    if (F->emb_q8_h) cudaFreeHost(F->emb_q8_h);
    if (F->hop_h) cudaFreeHost(F->hop_h);
    if (F->tok_h) cudaFreeHost(F->tok_h);
    if (F->scratch) cudaFree(F->scratch);
    if (F->pool) cudaFree(F->pool);
    for (uint8_t* p : F->pool_more) cudaFree(p);
    if (F->xpool && tail_range_ < 0) cudaFree(F->xpool);
    tail_destroy();   // (the tail and the conversations' rows where they are on the device memory map)
    if (F->arena) cudaFree(F->arena);
    if (F->ps) cudaStreamSynchronize(F->ps);
    if (F->ev_hop) cudaEventDestroy(F->ev_hop);
    if (F->ev_done) cudaEventDestroy(F->ev_done);
    if (F->ev_bgq) cudaEventDestroy(F->ev_bgq);
    if (F->ev_gs) cudaEventDestroy(F->ev_gs);
    if (F->ev_g0) cudaEventDestroy(F->ev_g0);
    for (cudaEvent_t e : F->ev_ge)
        if (e) cudaEventDestroy(e);
    if (F->ev_pred) cudaEventDestroy(F->ev_pred);
    if (F->ev_pf) cudaEventDestroy(F->ev_pf);
    if (F->ev_pf_prev) cudaEventDestroy(F->ev_pf_prev);
    if (F->cs) cudaStreamDestroy(F->cs);
    if (F->copy) cudaStreamDestroy(F->copy);
    if (F->ps) cudaStreamDestroy(F->ps);
    delete F;
    fast_ = nullptr;
}

// the CPU lane's split as a share of a route's RAM-tier experts that go over PCIe (the mean over f = 1..8)
static double plan_share(unsigned long long plan) {
    double s = 0.0;
    for (int f = 1; f <= 8; ++f) s += (double) (f - (int) ((plan >> (4 * f)) & 15ull)) / f;
    return s / 8.0;
}

double Ds41Model::pcie_share() const {
    return fast_ != nullptr && fast_->cpu_pool != nullptr ? plan_share(fast_->cpu_plan) : 1.0;
}

bool Ds41Model::set_pcie_share(double share) {
    bool any = false;
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        FastState* F = m->fast_;
        if (F == nullptr || F->cpu_pool == nullptr) continue;
        unsigned long long plan = F->settle && F->settle_late ? F->cpu_plan_late : F->cpu_plan_start;
        if (share >= 0.0) {
            plan = 0;
            const double s = std::min(1.0, share);
            for (int f = 0; f <= plan_f(m->g_); ++f) plan |= (unsigned long long) (f - (int) std::lround(s * f)) << (4 * f);
        }
        F->cpu_plan = plan;   // (the next route reads it; the boundary's background moves follow it too)
        // a request's own share holds for the whole request; the engine's starts the late switch's count again
        F->late_n = 0;
        F->late_done = share >= 0.0 || F->late_after == 0;
        any = true;
    }
    return any;
}

int Ds41Model::cpu_lane_threads() const {
    return fast_ != nullptr && fast_->cpu_pool != nullptr ? fast_->cpu_pool->active() : 0;
}

bool Ds41Model::set_cpu_lane_threads(int n) {
    bool any = false;
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        FastState* F = m->fast_;
        if (F == nullptr || F->cpu_pool == nullptr) continue;
        F->cpu_pool->set_active(n > 0 ? n : F->cpu_pool->size());
        any = true;
    }
    return any;
}

Ds41Model::FastStats Ds41Model::fast_stats(bool occupancy) const {
    FastStats s;
    for (const Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        const FastState* F = m->fast_;
        if (F == nullptr) continue;
        s.hits += F->hits.load();
        s.misses += F->misses.load();
        s.miss_layers += F->miss_layers.load();
        s.ram_hits += F->ram_hits.load();
        s.disk_reads += F->disk_reads.load();
        s.promotions += F->promotions.load();
        s.cpu_experts += F->cpu_experts.load();
        s.cpu_ms += (double) F->cpu_us.load() / 1000.0;
        s.miss_ms += (double) F->miss_us.load() / 1000.0;
        s.disk_ms += (double) F->disk_us.load() / 1000.0;
        if (!occupancy) continue;
        s.pool_slots += F->pool_slots;
        s.pool_gb += (double) F->pool_bytes / 1073741824.0;
        s.ram_gb += (double) F->ram_bytes / 1073741824.0;
        for (const auto& P : F->lp)
            for (char c : P.st) s.pool_used += c == FastState::kResident;
        for (const auto& R : F->rc) {
            s.ram_slots += R.n;
            for (char c : R.st) s.ram_used += c == FastState::kRHold || c == FastState::kRNew;
        }
    }
    if (fast_ != nullptr) {
        s.tokens = fast_->tokens;
        s.ms = fast_->ms;
    }
    s.mirror_b0 = mantic::core::shard_io::mirror_bytes[0].load(std::memory_order_relaxed);
    s.mirror_b1 = mantic::core::shard_io::mirror_bytes[1].load(std::memory_order_relaxed);
    return s;
}

// ---------------------------------------------------------------- the service thread
//
// Consumes every route the device publishes, in order: LFU counts, the promotions the device made (an expert
// landed in a spare slot), and - the only case the device waits for - the experts that are on disk only: read
// into a free RAM-tier slot (or pinned staging) and answered with that source for the fetch kernel.
bool Ds41Model::fast_boundary(std::string& err) {
    FastState* F = fast_;
    if (F == nullptr || F->lp.empty() || F->rc.empty()) return true;
    const auto tb0 = std::chrono::steady_clock::now();
    // Also catches an asynchronous failure before waiting for routes that may never have been published.
    if (!fast::cuda_ok(cudaStreamSynchronize(F->cs), "glm boundary compute", err) || !F->route_ok(err))
        return false;
    const Ds41Geometry& g = g_;
    const auto tb1 = std::chrono::steady_clock::now();
    while (F->processed.load(std::memory_order_acquire) < F->expected) cpu_relax();
    std::lock_guard<std::mutex> lk(F->mu);
    if (!F->late_done && ++F->late_n >= F->late_after) {   // (MANTIC_PCIE_SHARE_LATE)
        F->cpu_plan = F->cpu_plan_late;
        F->late_done = true;
    }
    if (F->settle && ++F->settle_n >= F->settle_win) {   // (MANTIC_PCIE_SHARE_LATE=<share>:settle)
        const uint64_t h = F->hits.load(std::memory_order_relaxed), t = h + F->misses.load(std::memory_order_relaxed);
        const double r = t > F->settle_t0 ? (double) (h - F->settle_h0) / (double) (t - F->settle_t0) : -1.0;
        F->settle_n = 0;
        F->settle_h0 = h;
        F->settle_t0 = t;
        if (r >= 0.0) {
            const bool own = F->cpu_plan == F->cpu_plan_start || F->cpu_plan == F->cpu_plan_late;
            if (!F->settle_late && F->settle_prev >= 0.0 && r - F->settle_prev < F->settle_eps) {
                F->settle_late = true;
                F->settle_level = r;
                if (own) F->cpu_plan = F->cpu_plan_late;   // (a request's own share stays)
                ++F->settle_moves;
                std::fprintf(stderr, "glm fast: CUDA%d CPU lane: the pool settled at %.1f%% VRAM hits - the late share "
                                     "(switch %llu)\n", dev_, 100.0 * r, (unsigned long long) F->settle_moves);
            } else if (F->settle_late && r < F->settle_level - F->settle_drop) {
                F->settle_late = false;
                if (own) F->cpu_plan = F->cpu_plan_start;
                ++F->settle_moves;
                std::fprintf(stderr, "glm fast: CUDA%d CPU lane: VRAM hits fell to %.1f%% (from %.1f%%) - the engine's "
                                     "share again (switch %llu)\n", dev_, 100.0 * r, 100.0 * F->settle_level,
                             (unsigned long long) F->settle_moves);
            }
            F->settle_prev = r;
        }
    }
    struct GapScan {   // the table scan's time, whichever way the function leaves
        FastState* F;
        std::chrono::steady_clock::time_point t;
        ~GapScan() {
            if (F) F->gap_bscan += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
        }
    } gap_scan{F->gap_on ? F : nullptr, std::chrono::steady_clock::now()};
    if (F->gap_on) {
        F->gap_bsync += std::chrono::duration<double, std::milli>(tb1 - tb0).count();
        F->gap_bwait += std::chrono::duration<double, std::milli>(gap_scan.t - tb1).count();
    }
    int nu = 0;
    bool ok = true;
    // the edits go through one of two pinned sets: a flush records an event on the stream after its copies, and a
    // set is refilled only once that event has passed (the previous boundary's set, in practice long done) - the
    // flush itself no longer waits for the stream (it was ~145 us a token with the GPU idle).
    // MANTIC_BOUNDARY_SYNC=1: the stream sync after every flush, as before
    static const bool bsync = getenv("MANTIC_BOUNDARY_SYNC") != nullptr && std::atoi(getenv("MANTIC_BOUNDARY_SYNC")) != 0;
    int ub = F->upd_buf;
    int* kh = F->upd_key_h[ub];
    unsigned long long* vh = F->upd_val_h[ub];
    const auto take_set = [&] {
        ub = F->upd_buf;
        kh = F->upd_key_h[ub];
        vh = F->upd_val_h[ub];
        if (!bsync) ok = ok && fast::cuda_ok(cudaEventSynchronize(F->upd_ev[ub]), "glm table set reuse", err);
    };
    take_set();
    const auto flush = [&] {
        if (nu > 0 && ok) {
            if (F->zero_copy) {
                // the kernel reads the host-mapped set itself: no copy engine, nothing to queue behind
                gf::tab_update(F->tab, F->upd_key_hd[ub], F->upd_val_hd[ub], nu, F->cs);
                ok = fast::cuda_ok(cudaGetLastError(), "glm table update", err);
            } else {
                ok = fast::cuda_ok(cudaMemcpyAsync(F->upd_key_d[ub], kh, (size_t) nu * sizeof(int),
                                                      cudaMemcpyHostToDevice, F->cs), "glm table keys", err) &&
                     fast::cuda_ok(cudaMemcpyAsync(F->upd_val_d[ub], vh,
                                                      (size_t) nu * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                                                      F->cs), "glm table values", err);
                if (ok) {
                    gf::tab_update(F->tab, F->upd_key_d[ub], F->upd_val_d[ub], nu, F->cs);
                    ok = fast::cuda_ok(cudaGetLastError(), "glm table update", err);
                }
            }
            if (bsync) {
                // Pinned sources belong to the DMA until THIS stream completes, including the final batch.
                const cudaError_t e = cudaStreamSynchronize(F->cs);
                if (ok) ok = fast::cuda_ok(e, "glm table update sync", err);
            } else {
                if (ok) ok = fast::cuda_ok(cudaEventRecord(F->upd_ev[ub], F->cs), "glm table update event", err);
                F->upd_buf ^= 1;
                take_set();
            }
        }
        nu = 0;
        ++F->upd_g;
    };
    ++F->upd_g;
    const auto upd = [&](size_t k, unsigned long long v) {
        if (!ok) return;
        if (F->upd_gen[k] == F->upd_g) {   // edited earlier in this batch: the last value is the one that counts
            vh[F->upd_at[k]] = v;
            return;
        }
        if (nu == FastState::kMaxUpd) {   // a full batch goes out first (the host buffers are reused after it ran)
            flush();
            if (!ok) return;
        }
        F->upd_gen[k] = F->upd_g;
        F->upd_at[k] = nu;
        kh[nu] = (int) k;
        vh[nu] = v;
        ++nu;
    };
    // the RAM tier's victim among its held experts: the least-used by the aged counts among those no route used in the
    // last `protect` routes (~64 tokens) - a newly hot expert keeps its place while its count catches up, instead of
    // going back to disk as the lowest count and being read again a moment later (real chats measured 7-11 disk reads
    // a token that way); all of them recent: the least recently used.  MANTIC_RAM_EVICT=lfu: the plain least-used
    // (the old rule), =lru: the least recently used.  -1: none held.
    static const int ram_policy = [] {
        const char* v = getenv("MANTIC_RAM_EVICT");
        return v == nullptr ? 0 : std::strcmp(v, "lfu") == 0 ? 1 : std::strcmp(v, "lru") == 0 ? 2 : 0;
    }();
    static const uint64_t protect = [] {
        const char* v = getenv("MANTIC_RAM_PROTECT");
        return (uint64_t) (v ? std::max(0, std::atoi(v)) : 64) * 42u;
    }();
    const auto ram_victim = [&](const FastState::RamClass& R) -> int {
        int best = -1, oldest = -1;
        uint32_t bc = UINT32_MAX;
        uint64_t bt = UINT64_MAX;
        for (int s = 0; s < R.n; ++s) {
            if (R.st[(size_t) s] != FastState::kRHold) continue;
            const uint64_t t = R.tick[(size_t) s];
            if (t < bt) {
                bt = t;
                oldest = s;
            }
            if (ram_policy == 2) continue;
            if (ram_policy == 0 && t + protect > F->clock) continue;
            const uint32_t c = F->cnt[(size_t) R.key[(size_t) s]];
            if (c < bc || (c == bc && t < R.tick[(size_t) best])) {
                bc = c;
                best = s;
            }
        }
        return best >= 0 ? best : oldest;
    };
    static const bool tier_gc = [] {
        const char* v = getenv("MANTIC_TIER_GC");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // (1)
    for (size_t c = 0; c < F->rc.size(); ++c) {
        auto& R = F->rc[c];
        for (int s = 0; s < R.n; ++s) {
            if (R.st[(size_t) s] == FastState::kRLoad) {
                // a LOOKAHEAD read nobody asked for yet: in the RAM tier once it landed
                if ((F->rload[c][(size_t) s].load(std::memory_order_acquire) & 3u) == 2u) {
                    R.st[(size_t) s] = FastState::kRHold;
                    upd(F->rtab_key(R.key[(size_t) s]), (unsigned long long) (R.base + (size_t) s * R.stride));
                }
            } else if (R.st[(size_t) s] == FastState::kRRelease) {
                const int key = R.key[(size_t) s];
                if (key >= 0) {
                    upd(F->rtab_key(key), 0ull);
                    if (F->ram_of[(size_t) key] == s) F->ram_of[(size_t) key] = -1;
                }
                R.key[(size_t) s] = -1;
                R.st[(size_t) s] = FastState::kRFree;
            } else if (R.st[(size_t) s] == FastState::kRNew) {
                R.st[(size_t) s] = FastState::kRHold;
                upd(F->rtab_key(R.key[(size_t) s]), (unsigned long long) (R.base + (size_t) s * R.stride));
            } else if (R.st[(size_t) s] == FastState::kRHold && tier_gc) {
                // exclusive tiers, kept (MANTIC_TIER_GC=0: not): a held copy the tables lost (a route promoted or re-read the expert while its
                // demotion was still landing, which then held a second copy nothing points at) or of an expert VRAM
                // holds is freed; one that is the expert's only copy is adopted back.  Such copies piled up to ~12%
                // of the experts in no tier at all, the RAM tier full of duplicates (chats: ~5 disk reads a token)
                const int key = R.key[(size_t) s];
                const int ro = key >= 0 ? F->ram_of[(size_t) key] : -1;
                if (key >= 0 && ro == s && F->slot_of[(size_t) key] < 0) continue;   // the normal case
                if (key >= 0 && ro < 0 && F->slot_of[(size_t) key] < 0) {
                    F->ram_of[(size_t) key] = s;
                    upd(F->rtab_key(key), (unsigned long long) (R.base + (size_t) s * R.stride));
                    ++F->diag_adopt;
                    continue;
                }
                if (key >= 0 && (ro == s || ro < 0)) {
                    upd(F->rtab_key(key), 0ull);
                    if (ro == s) F->ram_of[(size_t) key] = -1;
                }
                R.key[(size_t) s] = -1;
                R.st[(size_t) s] = FastState::kRFree;
                ++F->diag_dup;
            }
        }
    }
    // (2)
    std::vector<FastState::Drain> still;
    for (auto& d : F->draining) {
        const cudaError_t de = cudaEventQuery(d.ev);
        if (de != cudaSuccess && de != cudaErrorNotReady)
            return fast::cuda_ok(de, "glm demotion event", err);
        if (de == cudaErrorNotReady) {
            still.push_back(d);
            continue;
        }
        auto& R = F->rc[(size_t) d.rclass];
        if (R.st[(size_t) d.rslot] == FastState::kRDemote && R.key[(size_t) d.rslot] == d.key) {
            R.st[(size_t) d.rslot] = FastState::kRHold;
            upd(F->rtab_key(d.key), (unsigned long long) (R.base + (size_t) d.rslot * R.stride));
            if (F->ram_resident) {   // the deferred half of the move: forget the VRAM copy only now
                upd(F->tab_key((size_t) d.key), 0ull);
                F->slot_of[(size_t) d.key] = -1;
            }
        }
        char& vst = F->lp[(size_t) d.il].st[(size_t) d.vslot];
        if (vst == FastState::kDraining) vst = FastState::kFree;   // (a lent slot stays lent)
        F->ev_free.push_back(d.ev);
    }
    F->draining.swap(still);
    // (3)
    for (int il = l0_; il < lt_; ++il) {
        if (F->bg_hold) break;   // lending retires moves without starting spare-refill demotions
        auto& P = F->lp[(size_t) il];
        if (P.n == 0) continue;
        auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
        for (int j = 0; j < gf::kSpares; ++j) {
            if (P.spare[j] >= 0) continue;
            int s = -1;
            for (int s2 = 0; s2 < P.n; ++s2)
                if (P.st[(size_t) s2] == FastState::kFree) {
                    s = s2;
                    break;
                }
            if (s >= 0) {
                P.st[(size_t) s] = FastState::kSpare;
                P.key[(size_t) s] = -1;
                P.spare[j] = s;
                upd(F->spare_key(il, j), (unsigned long long) P.slot_ptr(s));
                continue;
            }
            // A full unified pool needs spares only in empty slots (e.g. after
            // prompt lending). Never evict an expert just to reserve a spare.
            if (fast::full_unified_pool(F->unified_memory, P.n, g.n_expert)) break;
            // evict the least-used resident of this layer (recency breaks ties).  MANTIC_VRAM_EVICT=lru: the
            // least recently used instead - route traces replayed through these rules (Maya-M, 3090 + 3060 split):
            // the aged counts keep experts that were frequent a while ago, the smaller half's pool most of all (VRAM
            // hits 55.7 -> 65.2 %, off-card experts a token 57.7 -> 45.4 on the 3060; 71.8 -> 64.6 on the 3090)
            static const bool vram_lru = [] {
                const char* ve = getenv("MANTIC_VRAM_EVICT");
                return ve != nullptr && std::strcmp(ve, "lru") == 0;
            }();
            int v = -1;
            uint32_t bc = UINT32_MAX;
            uint64_t bt = UINT64_MAX;
            for (int s2 = 0; s2 < P.n; ++s2) {
                if (P.st[(size_t) s2] != FastState::kResident) continue;
                const uint32_t c = vram_lru ? 0u : F->cnt[(size_t) il * g.n_expert + P.key[(size_t) s2]];
                if (c < bc || (c == bc && P.tick[(size_t) s2] < bt)) {
                    bc = c;
                    bt = P.tick[(size_t) s2];
                    v = s2;
                }
            }
            if (v < 0) break;
            const int vkey = il * g.n_expert + P.key[(size_t) v];
            // demote it into the RAM tier: a free slot, else the RAM tier's victim (if colder than it)
            int rs = -1;
            uint32_t rc_min = UINT32_MAX;
            for (int s2 = 0; s2 < R.n; ++s2)
                if (R.st[(size_t) s2] == FastState::kRFree) {
                    rs = s2;
                    rc_min = 0;
                    break;
                }
            if (rs < 0 && F->ram_resident) {
                // no free RAM slot: keep the VRAM expert (nothing drops to disk); the spare is refilled later
                ++F->diag_resident_skip;
                break;
            }
            // resident mode keeps the VRAM table entry live until the demotion's copy lands (the slot is
            // kDraining, so nothing overwrites it): a route mid-flight still hits VRAM
            if (!F->ram_resident) {
                upd(F->tab_key(vkey), 0ull);
                F->slot_of[(size_t) vkey] = -1;
            }
            ++P.evictions;
            if (rs < 0) {
                rs = ram_victim(R);
                if (rs >= 0) rc_min = F->cnt[(size_t) R.key[(size_t) rs]];
            }
            // MANTIC_DEMOTE_TIES=1: a tie demotes instead of dropping (the VRAM expert was resident, the RAM
            // victim is the tier's coldest).  Off: with the counts mostly 0 the demotions pushed RAM experts out that
            // came back from disk (V4.1 seq0: re-reads after a RAM eviction 450 -> 774)
            static const bool demote_ties = [] {
                const char* v = getenv("MANTIC_DEMOTE_TIES");
                return v != nullptr && std::atoi(v) != 0;
            }();
            if (rs >= 0 && (R.st[(size_t) rs] == FastState::kRFree || rc_min < bc || (demote_ties && rc_min == bc))) {
                if (R.st[(size_t) rs] == FastState::kRHold) {
                    const int old = R.key[(size_t) rs];
                    F->left[(size_t) old] = 2;
                    ++F->diag_ram_evict;
                    upd(F->rtab_key(old), 0ull);
                    F->ram_of[(size_t) old] = -1;
                }
                R.key[(size_t) rs] = vkey;
                R.tick[(size_t) rs] = F->clock;
                R.st[(size_t) rs] = FastState::kRDemote;
                F->ram_of[(size_t) vkey] = rs;
                cudaMemcpyAsync(R.base + (size_t) rs * R.stride, P.slot_ptr(v),
                                F->L[(size_t) il].blob, cudaMemcpyDeviceToHost, F->copy);
                cudaEvent_t ev = F->get_event();
                cudaEventRecord(ev, F->copy);
                F->draining.push_back(FastState::Drain{il, v, vkey, F->layer_rc[(size_t) il], rs, ev});
                P.st[(size_t) v] = FastState::kDraining;
                P.key[(size_t) v] = -1;
                F->demotions.fetch_add(1, std::memory_order_relaxed);
            } else {
                // colder than everything in RAM: dropped (disk only); the slot can be a spare right away - the
                // table edit that forgets it runs before any route of the next token
                P.st[(size_t) v] = FastState::kSpare;
                P.key[(size_t) v] = -1;
                P.spare[j] = v;
                upd(F->spare_key(il, j), (unsigned long long) P.slot_ptr(v));
                F->drops.fetch_add(1, std::memory_order_relaxed);
                F->left[(size_t) vkey] = 1;
                ++F->diag_drop;
            }
        }
    }
    // (3b) the RESYNC after a helper decode (#24): the helper keeps its experts out of VRAM while it decodes, so the VRAM
    //      tier stops following the text (0.3 promotions a token against 2.4) and the next prompt runs ~10% slower.
    //      Here - between requests, no route in flight - each layer's hottest RAM-held experts go into its fresh spares
    //      when they beat its coldest resident (aged counts, hot >= 2 x cold + 4); the next boundary's step 3 refills
    //      the spares by demoting the coldest residents.  expert_helper_resync (after DONE) runs boundaries until it is done.
    if (F->resync_left > 0 && !F->bg_hold) {
        const int NE = g.n_expert;
        int made = 0;
        for (int il = l0_; il < lt_ && F->resync_left > 0; ++il) {
            if (!F->L[(size_t) il].moe || F->layer_rc[(size_t) il] < 0) continue;
            auto& P = F->lp[(size_t) il];
            if (P.n == 0) continue;
            auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
            for (int j = 0; j < gf::kSpares && F->resync_left > 0; ++j) {
                const int s = P.spare[j];
                if (s < 0 || P.st[(size_t) s] != FastState::kSpare) continue;
                uint32_t cold = UINT32_MAX;
                for (int s2 = 0; s2 < P.n; ++s2)
                    if (P.st[(size_t) s2] == FastState::kResident && P.key[(size_t) s2] >= 0)
                        cold = std::min(cold, F->cnt[(size_t) il * NE + P.key[(size_t) s2]]);
                if (cold == UINT32_MAX) cold = 0;
                int best = -1;
                uint32_t hot = 0;
                for (int e = 0; e < NE; ++e) {
                    const size_t key = (size_t) il * NE + e;
                    if (F->slot_of[key] >= 0) continue;
                    const int rs = F->ram_of[key];
                    if (rs < 0 || R.st[(size_t) rs] != FastState::kRHold) continue;
                    if (F->cnt[key] > hot) {
                        hot = F->cnt[key];
                        best = e;
                    }
                }
                if (best < 0 || hot < 2u * cold + 4u) break;   // this layer is in step
                const int key = il * NE + best, rs = F->ram_of[(size_t) key];
                if (!fast::cuda_ok(cudaMemcpyAsync(P.slot_ptr(s), R.base + (size_t) rs * R.stride, F->L[(size_t) il].blob,
                                                      cudaMemcpyHostToDevice, F->copy), "glm resync copy", err))
                    return false;
                P.st[(size_t) s] = FastState::kResident;
                P.key[(size_t) s] = best;
                P.tick[(size_t) s] = F->clock;
                P.spare[j] = -1;
                F->slot_of[(size_t) key] = s;
                upd(F->tab_key((size_t) key), (unsigned long long) P.slot_ptr(s));
                R.st[(size_t) rs] = FastState::kRRelease;   // (exclusive tiers: freed at the next boundary's step 1)
                --F->resync_left;
                ++made;
            }
        }
        // the copies land before the table edits (on the compute stream, at the next flush) can send a route there
        if (made > 0 && !fast::cuda_ok(cudaStreamSynchronize(F->copy), "glm resync copies", err)) return false;
        F->resync_n += (uint64_t) made;
    }
    // (4) a few free RAM slots per class for the next token's disk reads (and its reads ahead); RAM-resident
    // mode plans no disk reads, so no residents are evicted to keep landing room either
    static const char* kf = getenv("MANTIC_RAM_FREE");
    // (the disk lane lands every miss in a free RAM slot - ~25 a token here - so it keeps more free; 8 / 16 staged most
    // of them and read them again, 330-340 ms/token; with arena-adapt it evicts at the miss instead)
    const int keep_free = F->ram_resident ? 0 : kf ? std::max(1, std::atoi(kf)) :
                          F->disk_lane && !F->disk_adapt ? 32 : F->ahead_read ? 12 : 4;
    for (auto& R : F->rc) {
        int nfree = 0;
        for (char c : R.st) nfree += c == FastState::kRFree;
        while (nfree < keep_free) {
            const int best = ram_victim(R);
            if (best < 0) break;
            upd(F->rtab_key(R.key[(size_t) best]), 0ull);
            F->ram_of[(size_t) R.key[(size_t) best]] = -1;
            F->left[(size_t) R.key[(size_t) best]] = 2;
            ++F->diag_ram_evict;
            R.key[(size_t) best] = -1;
            R.st[(size_t) best] = FastState::kRFree;
            ++nfree;
        }
    }
    // (4b) the RAM FILL (MANTIC_RAM_FILL, default off): the most routed disk-only experts read into the RAM tier in
    //      the background, up to ram_fill a boundary.  A candidate takes a free slot past keep_free's reserve (the
    //      reserve is the routes'), else the class's victim when the candidate's count beats the victim's by
    //      ram_fill_margin; the lookahead's reader threads read it into the slot (kRLoad), and step (1) of a later
    //      boundary makes it live once it landed.  Nothing waits: the routes see it on the disk until then
    if (F->ram_fill > 0 && !F->bg_hold) {
        struct FillCand {
            uint32_t cnt;
            int il, e;
        };
        std::vector<FillCand> fc;
        const int NE = g.n_expert;
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe || F->layer_rc[(size_t) il] < 0 || F->L[(size_t) il].tid2eid != nullptr) continue;
            FillCand top[2] = {{0u, il, -1}, {0u, il, -1}};   // the layer's two most routed disk-only experts
            for (int e = 0; e < NE; ++e) {
                const size_t key = (size_t) il * NE + e;
                if (F->slot_of[key] >= 0 || F->ram_of[key] >= 0) continue;
                const uint32_t c = F->cnt[key];
                if (c <= top[1].cnt) continue;
                if (c > top[0].cnt) {
                    top[1] = top[0];
                    top[0] = FillCand{c, il, e};
                } else {
                    top[1] = FillCand{c, il, e};
                }
            }
            for (const auto& t : top)
                if (t.e >= 0 && t.cnt >= F->ram_fill_margin) fc.push_back(t);
        }
        std::sort(fc.begin(), fc.end(), [](const FillCand& a, const FillCand& b) { return a.cnt > b.cnt; });
        int issued = 0;
        bool queued = false;
        for (const auto& c : fc) {
            if (issued >= F->ram_fill || F->ah_inflight.load(std::memory_order_relaxed) >= 4) break;
            const int cls = F->layer_rc[(size_t) c.il];
            auto& R = F->rc[(size_t) cls];
            int nfree = 0, rs = -1;
            for (int s = 0; s < R.n; ++s)
                if (R.st[(size_t) s] == FastState::kRFree) {
                    if (rs < 0) rs = s;
                    ++nfree;
                }
            if (nfree <= keep_free) {   // the reserve is the routes': a colder RAM expert's slot instead, or nothing
                const int v = ram_victim(R);
                if (v < 0 || F->cnt[(size_t) R.key[(size_t) v]] + F->ram_fill_margin > c.cnt) {
                    ++F->fill_passed;
                    continue;
                }
                upd(F->rtab_key(R.key[(size_t) v]), 0ull);
                F->ram_of[(size_t) R.key[(size_t) v]] = -1;
                F->left[(size_t) R.key[(size_t) v]] = 2;
                ++F->diag_ram_evict;
                ++F->fill_evict;
                R.key[(size_t) v] = -1;
                R.st[(size_t) v] = FastState::kRFree;
                rs = v;
            }
            const int key = c.il * NE + c.e;
            R.key[(size_t) rs] = key;
            R.tick[(size_t) rs] = F->clock;
            R.st[(size_t) rs] = FastState::kRLoad;
            F->ram_of[(size_t) key] = rs;
            const uint64_t tag = ++F->ah_tag;
            F->rload[(size_t) cls][(size_t) rs].store(tag << 2, std::memory_order_release);
            F->ah_inflight.fetch_add(1, std::memory_order_relaxed);
            ++F->fill_issued;
            ++issued;
            {
                std::lock_guard<std::mutex> lk(F->ah_mu);
                F->ah_q.push_back(FastState::AheadJob{cls, rs, c.il, c.e, tag, true});
            }
            queued = true;
        }
        if (queued) F->ah_cv.notify_all();
    }
    // (5) background moves between the tiers, over the copy stream.  Where the CPU lane takes every RAM-tier expert
    //     (two sockets beside an x8 link: 0.18 ms an expert on the CPU, 2.1 over PCIe) no route fetches one into VRAM
    //     any more, so the pool kept what the warm-up loaded - minus what each prompt's lending moved out (one 3090:
    //     1134 -> 1022 residents after a prompt, 9-15% hits).  (a) Landed moves go live: a promoted expert is
    //     resident and its RAM slot free (exclusive tiers); a demoted one lives in RAM and its VRAM slot is free.
    //     (b) Up to bg_n new moves: a layer's most used RAM-only expert is promoted into a free slot; with none free,
    //     the layer's least used resident is demoted when a RAM-only expert is used bg_ratio times as much (the slot
    //     takes the promotion at a later boundary).  Either way the expert stays live where it was until its copy
    //     landed - no window in which a route would go to disk.  MANTIC_PROMOTE=<moves a boundary>, 0: off.
    {
        const int NE = g.n_expert;
        std::vector<FastState::BgMove> keep;
        for (auto& m : F->bg) {
            if (m.queued) {   // (paced: pieces still to go, the event not recorded yet)
                keep.push_back(m);
                continue;
            }
            const cudaError_t me = cudaEventQuery(m.ev);
            if (me != cudaSuccess && me != cudaErrorNotReady)
                return fast::cuda_ok(me, "glm background event", err);
            if (me == cudaErrorNotReady) {
                keep.push_back(m);
                continue;
            }
            auto& P = F->lp[(size_t) m.il];
            auto& R = F->rc[(size_t) m.rclass];
            if (m.up) {
                P.st[(size_t) m.vslot] = FastState::kResident;
                P.key[(size_t) m.vslot] = m.key % NE;
                P.tick[(size_t) m.vslot] = F->clock;
                F->slot_of[(size_t) m.key] = m.vslot;
                upd(F->tab_key((size_t) m.key), (unsigned long long) P.slot_ptr(m.vslot));
                if (R.st[(size_t) m.rslot] == FastState::kRPin) {
                    R.st[(size_t) m.rslot] = FastState::kRFree;
                    R.key[(size_t) m.rslot] = -1;
                }
                if (F->ram_of[(size_t) m.key] == m.rslot) F->ram_of[(size_t) m.key] = -1;
                upd(F->rtab_key((size_t) m.key), 0ull);
                ++F->bg_up;
            } else {
                upd(F->tab_key((size_t) m.key), 0ull);
                if (F->slot_of[(size_t) m.key] == m.vslot) F->slot_of[(size_t) m.key] = -1;
                if (P.st[(size_t) m.vslot] == FastState::kDraining) {
                    P.st[(size_t) m.vslot] = FastState::kFree;
                    P.key[(size_t) m.vslot] = -1;
                }
                R.st[(size_t) m.rslot] = FastState::kRHold;
                R.tick[(size_t) m.rslot] = F->clock;
                F->ram_of[(size_t) m.key] = m.rslot;
                upd(F->rtab_key((size_t) m.key), (unsigned long long) (R.base + (size_t) m.rslot * R.stride));
                ++F->bg_down;
            }
            F->ev_free.push_back(m.ev);
        }
        F->bg.swap(keep);
        // Qwen3.8-Flash-Next (qwen4exp): 16 moves a boundary and swaps at 2 / 8 (below).  Its experts are ~2 MB (IQ3_S;
        // a copy ~0.3 ms at Gen4 x4, DeepSeek V4's 8 MB held the link 1.2 ms), and at 8 and 4 / 16 the pool barely
        // followed the text: RTX 5090 + Gen4 x4, ISTA IQ3_S, 4 greedy answers, VRAM hits 60-77% -> 68-89%, drafter-on
        // 88 -> 100 tok/s, token by token 79 -> 90 (with the shipped routing profile: 115 -> 118, 94 -> 98)
        const bool small_x = g.q4x;
        static const int bg_n = [small_x] {
            const char* v = getenv("MANTIC_PROMOTE");
            return v != nullptr ? std::max(0, std::atoi(v)) : small_x ? 16 : 8;
        }();
        // (c) the REFILL: while layers have free VRAM slots - a prompt's lending ends with ~15 a layer free on a 24 GB
        //     card - each such layer promotes its hottest RAM-only experts into them, up to MANTIC_PROMOTE_FILL a
        //     boundary in all (24: about a token's worth of the x8 link's copies; the CPU lane loses nothing to the DMA,
        //     a 3090 beside 2x Xeon 6152: 65.5 vs 68.1 GB/s with 6.25 GB/s of H2D beside it) instead of one a layer and
        //     bg_n in all (~80 tokens to refill)
        static const int bg_fill = [] {
            const char* v = getenv("MANTIC_PROMOTE_FILL");
            return v != nullptr ? std::max(0, std::atoi(v)) : 24;
        }();
        const int bg_up_max = std::max(bg_n, bg_fill);
        // a swap (the layer's coldest resident out, a RAM-only expert in) when hot >= ratio * cold + margin
        // (MANTIC_PROMOTE_RATIO / _MARGIN, 4 / 16).  The counts halve every ~130 tokens, so they are small and
        // noisy: at 2 / 4 DeepSeek V4 swapped ~2.7 experts a token, and each 8 MB copy held the PCIe link ~1.2 ms -
        // the route's and the CPU lane's host-mapped reads and writes waited behind it (16 -> ~100 us a route).
        // 4 / 16: ~0.5 a token, decode +3% (prose) / +9% (code) on an RTX 5090 at Gen4 x4.
        static const uint32_t bg_ratio = [small_x] {
            const char* v = getenv("MANTIC_PROMOTE_RATIO");
            return v != nullptr ? (uint32_t) std::max(1, std::atoi(v)) : small_x ? 2u : 4u;
        }();
        static const uint32_t bg_margin = [small_x] {
            const char* v = getenv("MANTIC_PROMOTE_MARGIN");
            return v != nullptr ? (uint32_t) std::max(0, std::atoi(v)) : small_x ? 8u : 16u;
        }();
        bool lane_all = F->cpu_plan != 0ull;   // the CPU lane takes every RAM-tier expert of a route
        for (int f = 1; f <= g.n_exp_used && lane_all; ++f) lane_all = (int) ((F->cpu_plan >> (4 * f)) & 15ull) == f;
        if (bg_n > 0 && lane_all && !F->bg_hold && (int) F->bg.size() < 2 * bg_up_max) {
            struct Cand {
                uint32_t hot, cold;
                int il, e, rs, free_slot, cold_slot;
            };
            std::vector<Cand> cands;
            for (int il = l0_; il < lt_; ++il) {
                if (!F->L[(size_t) il].moe || F->layer_rc[(size_t) il] < 0) continue;
                const auto& P = F->lp[(size_t) il];
                const auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
                int cs = -1;
                uint32_t cold = UINT32_MAX;
                int frees[8], nfree = 0;   // (refill: up to 8 a layer a boundary)
                for (int s2 = 0; s2 < P.n; ++s2) {
                    if (P.st[(size_t) s2] == FastState::kFree) {
                        if (nfree < (bg_fill > 0 ? 8 : 1)) frees[nfree++] = s2;
                    } else if (P.st[(size_t) s2] == FastState::kResident && P.key[(size_t) s2] >= 0) {
                        const uint32_t c = F->cnt[(size_t) il * NE + P.key[(size_t) s2]];
                        if (c < cold) {
                            cold = c;
                            cs = s2;
                        }
                    }
                }
                // the layer's hottest RAM-only experts: one for each free slot (at least one: the demotion's candidate)
                const int want = std::max(1, nfree);
                std::array<Cand, 8> top{};
                int ntop = 0;
                for (int e = 0; e < NE; ++e) {
                    const size_t key = (size_t) il * NE + e;
                    if (F->slot_of[key] >= 0) continue;
                    const int rs = F->ram_of[key];
                    if (rs < 0 || R.st[(size_t) rs] != FastState::kRHold) continue;
                    const uint32_t h = F->cnt[key];
                    if (ntop == want && h <= top[(size_t) ntop - 1].hot) continue;
                    int at = ntop < want ? ntop++ : ntop - 1;
                    while (at > 0 && top[(size_t) at - 1].hot < h) {
                        top[(size_t) at] = top[(size_t) at - 1];
                        --at;
                    }
                    top[(size_t) at] = Cand{h, cold, il, e, rs, -1, -1};
                }
                for (int j = 0; j < ntop; ++j) {
                    Cand c = top[(size_t) j];
                    c.free_slot = j < nfree ? frees[j] : -1;
                    c.cold_slot = j == 0 ? cs : -1;
                    if (c.free_slot >= 0 || c.cold_slot >= 0) cands.push_back(c);
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.hot > b.hot; });
            int issued = 0, filled = 0;   // demotion moves (at most bg_n), promotions into free slots (bg_up_max)
            for (const auto& c : cands) {
                if (issued >= bg_n && filled >= bg_up_max) break;
                if (c.free_slot >= 0 ? filled >= bg_up_max : issued >= bg_n) continue;
                auto& P = F->lp[(size_t) c.il];
                const int rc = F->layer_rc[(size_t) c.il];
                auto& R = F->rc[(size_t) rc];
                if (c.free_slot >= 0) {
                    P.st[(size_t) c.free_slot] = FastState::kLanding;
                    R.st[(size_t) c.rs] = FastState::kRPin;
                    cudaEvent_t ev = F->get_event();
                    // paced: the MoE layers of the next tokens issue it piece by piece (FastState::bg_drain); not
                    // under the KDA graphs (a copy queued from inside a capture would join it)
                    const bool paced = F->bg_pace > 0 && !F->kda_graph_on;
                    if (paced) {
                        F->bg_q.push_back(FastState::BgPiece{P.slot_ptr(c.free_slot), R.base + (size_t) c.rs * R.stride,
                                                             F->L[(size_t) c.il].blob, 0, ev, cudaMemcpyHostToDevice});
                    } else {
                        cudaMemcpyAsync(P.slot_ptr(c.free_slot), R.base + (size_t) c.rs * R.stride,
                                        F->L[(size_t) c.il].blob, cudaMemcpyHostToDevice, F->copy);
                        cudaEventRecord(ev, F->copy);
                    }
                    F->bg.push_back(FastState::BgMove{c.il, c.free_slot, c.il * NE + c.e, rc, c.rs, true, ev, paced});
                    ++filled;
                } else if (c.cold_slot >= 0 && c.hot >= bg_ratio * std::max<uint32_t>(c.cold, 1u) + bg_margin) {
                    int rs = -1;
                    for (int s2 = 0; s2 < R.n && rs < 0; ++s2)
                        if (R.st[(size_t) s2] == FastState::kRFree) rs = s2;
                    if (rs < 0) continue;
                    const int vkey = c.il * NE + P.key[(size_t) c.cold_slot];
                    P.st[(size_t) c.cold_slot] = FastState::kDraining;   // (still live in VRAM until the copy landed)
                    R.st[(size_t) rs] = FastState::kRDemote;
                    R.key[(size_t) rs] = vkey;
                    cudaEvent_t ev = F->get_event();
                    const bool paced = F->bg_pace > 0 && !F->kda_graph_on;   // (as the promotions above)
                    if (paced) {
                        F->bg_q.push_back(FastState::BgPiece{R.base + (size_t) rs * R.stride, P.slot_ptr(c.cold_slot),
                                                             F->L[(size_t) c.il].blob, 0, ev, cudaMemcpyDeviceToHost});
                    } else {
                        cudaMemcpyAsync(R.base + (size_t) rs * R.stride, P.slot_ptr(c.cold_slot),
                                        F->L[(size_t) c.il].blob, cudaMemcpyDeviceToHost, F->copy);
                        cudaEventRecord(ev, F->copy);
                    }
                    F->bg.push_back(FastState::BgMove{c.il, c.cold_slot, vkey, rc, rs, false, ev, paced});
                    ++issued;
                }
            }
        }
    }
    flush();
    static const bool diag = getenv("MANTIC_TIER_DIAG") != nullptr;
    if (diag && ++F->diag_b % 64 == 0)
        std::fprintf(stderr, "glm tier diag CUDA%d (%llu boundaries): VRAM drops %llu, RAM evictions %llu, lend drops %llu (to RAM %llu), background promotions %llu / demotions %llu, resident skips %llu | "
                             "disk reads of: never held %llu, dropped from VRAM %llu, evicted from RAM %llu, lend-dropped %llu\n",
                     dev_, (unsigned long long) F->diag_b, (unsigned long long) F->diag_drop,
                     (unsigned long long) F->diag_ram_evict, (unsigned long long) F->diag_lend,
                     (unsigned long long) F->diag_lend_park, (unsigned long long) F->bg_up,
                     (unsigned long long) F->bg_down, (unsigned long long) F->diag_resident_skip,
                     (unsigned long long) F->diag_disk[0], (unsigned long long) F->diag_disk[1],
                     (unsigned long long) F->diag_disk[2], (unsigned long long) F->diag_disk[3]);
    if (diag && F->diag_b % 64 == 0) {
        // per RAM class: slots, held, free, and how many of its layers' experts are in no tier at all
        for (size_t c = 0; c < F->rc.size(); ++c) {
            const auto& R = F->rc[c];
            int held = 0, nfree = 0, out = 0, layers = 0;
            for (char st : R.st) {
                held += st == FastState::kRHold;
                nfree += st == FastState::kRFree;
            }
            for (int il = l0_; il < lt_; ++il) {
                if (!F->L[(size_t) il].moe || F->layer_rc[(size_t) il] != (int) c) continue;
                ++layers;
                for (int e = 0; e < g.n_expert; ++e)
                    out += F->slot_of[(size_t) il * g.n_expert + e] < 0 && F->ram_of[(size_t) il * g.n_expert + e] < 0;
            }
            std::fprintf(stderr, "glm tier diag class %zu (%d layers, %.2f MB): %d slots, %d held, %d free, %d experts in "
                                 "no tier\n", c, layers, (double) R.stride / 1e6, R.n, held, nfree, out);
        }
        std::fprintf(stderr, "glm tier diag clean-up: %llu duplicate RAM copies freed, %llu lost copies adopted\n",
                     (unsigned long long) F->diag_dup, (unsigned long long) F->diag_adopt);
    }
    return ok;
}

// MANTIC_CB_DIR seam dumps (the reference path's names, so the same diff script bisects both): synchronous,
// debug only - every token overwrites, so a run of n tokens leaves position n-1's seams
static void fast_dump(cudaStream_t s, const std::string& name, const float* dev, int64_t n) {
    static const char* dir = getenv("MANTIC_CB_DIR");
    if (!dir || !dir[0]) return;
    cudaStreamSynchronize(s);
    std::vector<float> buf((size_t) n);
    cudaMemcpy(buf.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost);
    if (FILE* f = std::fopen((std::string(dir) + "/" + name + ".f32").c_str(), "wb")) {
        std::fwrite(buf.data(), 4, (size_t) n, f);
        std::fclose(f);
    }
}

// ---------------------------------------------------------------- the forward
// ---- one DSA (MLA + indexer) mixer: F->x / F->xq -> F->mixer at position p (the trunk's DSA layers and the NextN block)

// ---- one MoE FFN: F->x / F->xq -> F->ffn (routes, tiers, routed + shared experts)
bool Ds41Model::fast_moe(int il, bool& pf_pending, std::string& err) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int FFs = g.n_ff_exp * g.n_shared;
    gf::MvJob j[gf::kMaxMvJobs];
    // The shared expert's gate/up GEMV runs after the route, not beside the router: the route - and with it the CPU /
    // iGPU lane's request - goes out a GEMV earlier (DS4's shared gate/up: 18 MB of Q8_0, ~12 us a layer), and the
    // shared expert then runs while the lane computes.  RTX 5090 + Radeon 8060S lane, DS4 1,024-token answers, two
    // A/B rounds: prose 79.0 -> 81.3 tok/s, code 78.3 -> 81.4; KL unchanged (the same sums, in another order).
    // MANTIC_SH_LATE=0 restores gate/up beside the router.
    static const bool sh_late = [] {
        const char* v = getenv("MANTIC_SH_LATE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool late = sh_late && FFs > 0;
    int nj = late ? 1 : 3;
    j[0] = {Ly.router, nullptr, F->x, F->rlog, nullptr, 1.0f, Ly.router_type, g.n_embd, g.n_expert};
    if (!late) {
        j[1] = {Ly.sh_gate.q, F->xq, F->x, F->sh_g, nullptr, 1.0f, Ly.sh_gate.type, g.n_embd, FFs};
        j[2] = {Ly.sh_up.q, F->xq, F->x, F->sh_u, nullptr, 1.0f, Ly.sh_up.type, g.n_embd, FFs};
    }
    // qwen35moe: the shared expert's gate logit (sigmoid(w . x) scales its output, below)
    // the next layer's router on THIS layer's FFN input: its experts, one layer early
    // (only with prefetch on: the prediction costs a router GEMV and a second top-k per layer)
    const bool pred = F->max_pf > 0 && il + 1 < l1_ && F->L[(size_t) il + 1].moe;
    if (pred)
        j[nj++] = {F->L[(size_t) il + 1].router, nullptr, F->x, F->plog, nullptr, 1.0f, F->L[(size_t) il + 1].router_type, g.n_embd,
                   g.n_expert};
    // LOOKAHEAD: the next layers' routers on this input too (their disk-only experts are read ahead)
    int n_ah = 0;
    const float* ah_bias[gf::kAhead] = {nullptr, nullptr, nullptr, nullptr};
    for (int d = 0; d < F->n_ahead && il + 1 + d < l1_ && F->L[(size_t) il + 1 + d].moe && nj < gf::kMaxMvJobs; ++d) {
        const auto& La = F->L[(size_t) il + 1 + d];
        j[nj++] = {La.router, nullptr, F->x, F->alog + (size_t) d * g.n_expert, nullptr, 1.0f, La.router_type, g.n_embd,
                   g.n_expert};
        ah_bias[d] = La.router_bias; // (an image row: exp_probs_b_vl)
        ++n_ah;
    }
    if (!gf::mv(j, nj, s)) { err = "glm fast: router / shared expert"; return false; }
    if (F->prof_on) F->mark("router_shexp_mv");
    // the prefetch list of THIS route lives in the buffer of this layer's parity (the side stream may still
    // read the previous layer's list while this route writes)
    gf::MoeDev md = F->md;
    if (F->expert_helper && F->expert_helper->active && !F->expert_helper->failed) {
        md.helper_owned = F->expert_helper->owned_d;
        md.helper_promote = expert_helper_promote();
    }
    md.pf_src = F->pf_buf[il & 1];
    md.pf_dst = F->pf_buf[il & 1] + 8;
    md.pf_n = F->pf_n_buf[il & 1];
    // the CPU lane splits this layer's RAM-tier experts when the CPU has a dot product for its types
    const bool lane = F->cpu_plan != 0ull && F->cpu_fmt[(size_t) il].n_ff > 0;
    // MANTIC_PROMOTE_MIN=<n>: a fetched expert is kept in VRAM only when its aged route count clears n.
    // Unset or <= 1: the old rule (keep it whenever a spare is free).
    static const int promote_min = [] {
        const char* v = getenv("MANTIC_PROMOTE_MIN");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    // MANTIC_DISK_LANE=1: a disk-only expert is computed by the CPU / iGPU lane straight from the RAM slot it was
    // read into (it stays in the RAM tier) instead of being pulled over PCIe into a VRAM spare (-1 tells the route)
    const bool dlane = lane && F->disk_lane;
    // MANTIC_PREFETCH_RANK=<n>: prefetch only the prediction's first n ranks (unset: any of its top k)
    static const int pf_rank = [] {
        const char* v = getenv("MANTIC_PREFETCH_RANK");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    gf::moe_route(F->rlog, Ly.router_bias, g.n_expert, g.n_exp_used, g.w_scale, g.norm_w != 0, il, F->x, g.n_embd, md,
                  late ? nullptr : F->sh_g, late ? nullptr : F->sh_u, g.swiglu_shexp, late ? 0 : FFs, F->sh_hq, s,
                  pred ? F->plog : nullptr, pred ? F->L[(size_t)il + 1].router_bias : nullptr, pred ? F->max_pf : 0,
                  n_ah > 0 ? F->alog : nullptr, ah_bias, n_ah, lane ? F->cpu_plan : 0ull,
                  dlane ? -1 : promote_min, pf_rank, g.gating,
                  Ly.tid2eid != nullptr ? Ly.tid2eid + (size_t)F->cur_tok * g.n_exp_used : nullptr,
                  lane && F->igpu_experts_q != nullptr ? F->xq : nullptr);
    if (F->prof_on) F->mark("moe_route");
    ++F->expected;
    // the side stream copies the next layer's predicted experts while this layer computes.  MANTIC_PREFETCH_AT:
    // when that copy starts - "route" (the default: at once, beside this layer's own PCIe fetch and CPU lane),
    // "fetch" (after this layer's own fetch: the link is free) or "cpu" (after this layer's CPU-lane answer: RAM is
    // free too; the copy then runs beside the next layer's attention).  The prefetch lists are double-buffered by
    // layer parity and the next layer waits for this copy before its experts run, so any of the three is safe.
    static const int pf_at = [] {
        const char* v = getenv("MANTIC_PREFETCH_AT");
        return v == nullptr ? 0 : std::strcmp(v, "fetch") == 0 ? 1 : std::strcmp(v, "cpu") == 0 ? 2 : 0;
    }();
    const bool pf = pred && F->max_pf > 0;
    const auto issue_prefetch = [&] {
        cudaEventRecord(F->ev_pred, s);
        cudaStreamWaitEvent(F->ps, F->ev_pred, 0);
        gf::moe_prefetch(md, F->L[(size_t) il + 1].blob, F->ps);
        cudaEventRecord(F->ev_pf, F->ps);
    };
    if (pf && pf_at == 0) issue_prefetch();
    if (late) {
        gf::MvJob sj[2];
        sj[0] = {Ly.sh_gate.q, F->xq, F->x, F->sh_g, nullptr, 1.0f, Ly.sh_gate.type, g.n_embd, FFs};
        sj[1] = {Ly.sh_up.q, F->xq, F->x, F->sh_u, nullptr, 1.0f, Ly.sh_up.type, g.n_embd, FFs};
        if (!gf::mv(sj, 2, s)) { err = "glm fast: shared expert"; return false; }
        gf::sh_swiglu(F->sh_g, F->sh_u, g.swiglu_shexp, FFs, F->sh_hq, s);
        if (F->prof_on) F->mark("shexp_mv");
    }
    // disk-only experts (rare once warm) park the device until the host has read them; everything not
    // in VRAM is then pulled over PCIe into its slot.
    constexpr bool wait_fetch = false;
    if (wait_fetch && !F->prof_on) {
        if (F->stream_fetch)
            gf::moe_wait_fetch(md, g.n_embd, g.n_exp_used, Ly.blob, s, Ly.gu_bytes, Ly.dn_bytes, F->read_chunks);
        else
            gf::moe_wait_fetch(md, g.n_embd, g.n_exp_used, Ly.blob, s);
    } else {
        gf::moe_wait(md, g.n_embd, s);
        if (F->prof_on) F->mark("moe_wait");
        if (F->stream_fetch) gf::moe_fetch(md, g.n_exp_used, Ly.blob, s, Ly.gu_bytes, Ly.dn_bytes, F->read_chunks);
        else gf::moe_fetch(md, g.n_exp_used, Ly.blob, s);
        if (F->prof_on) F->mark("moe_fetch");
    }
    if (pf && pf_at == 1) issue_prefetch();
    // this layer's own prefetched experts (issued one layer ago) must have landed before they are read
    if (pf_pending) cudaStreamWaitEvent(s, F->ev_pf_prev, 0);
    pf_pending = false;
    // (the shared expert's down rides the gate/up launch: sh_out)
    gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, g.n_embd, g.n_ff_exp, g.swiglu_exp, F->xq, F->hq, Ly.sh_down.q,
                    Ly.sh_down.type, F->sh_hq, FFs, F->sh_out, s);
    if (Ly.sh_down.q != nullptr) abl_apply(il, 1, F->sh_out, 1, g.n_embd, s);
    if (F->prof_on) F->mark("moe_gate_up");
    gf::moe_down(Ly.d_type, md, g.n_exp_used, g.n_embd, g.n_ff_exp, Ly.down_off, F->hq,
                 Ly.sh_down.q != nullptr ? F->sh_out : nullptr, F->ffn, s);
    if (F->prof_on) F->mark("moe_down");
    // the CPU lane's experts last: the device's own down rows ran while the CPU worked.  Deferred (F->defer): the
    // layer before's part is added here instead, this layer's by the next (the last trunk layer adds both; in a
    // layer split each part's last layer, so the hop carries a complete residual and the next part starts clean)
    // MANTIC_HC_CPU (default on with HIP; 0 off, 1 on CUDA too - not measured there): deepseek4's answer is added
    // by the next layer's attention-side hc3 read instead (gf::HcArgs::cpu_seq) - a launch less a layer, and the
    // answer's 16 KB read by hc3's 32 blocks instead of the wait kernel's 8.  The same float add: bit-identical
    static const bool hc_cpu_env = [] {
        const char* v = getenv("MANTIC_HC_CPU");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static const bool dumps = getenv("MANTIC_CB_DIR") != nullptr;
    // (deepseek41: not before an Engram layer - its separate hc_post writes the FFN's output before the next read)
    const bool hc_cpu = lane && hc_cpu_env && g.dsv4() && !F->defer && !F->prof_on && !abl_full() &&
                        !dumps && il + 1 < l1_ && !(g.v41 && F->L[(size_t)il + 1].eng >= 0) && !(pf && pf_at == 2) &&
                        !F->kda_graph_on && gf::hc_fuses_cpu(g.n_embd);
    if (F->defer) {
        if (il == l1_ - 1) {   // the trunk's (or this part's) last layer: nothing after it here to defer into
            gf::moe_cpu_wait(md, g.n_embd, F->ffn, s);
            if (F->prof_on) F->mark("moe_cpu_wait");
        } else if (lane) {            // its write weights, for the add after the next layer's attention
            gf::copy_floats(F->post_defer, F->post, 8, s);
        }
    } else if (hc_cpu) {
        F->hc_cpu_on = true;
        F->hc_cpu_seq = md.cpu_seq;
        F->hc_cpu_ans = md.cpu_ans;
    } else if (lane) {
        gf::moe_cpu_wait(md, g.n_embd, F->ffn, s);
        if (F->prof_on) F->mark("moe_cpu_wait");
    }
    if (pf && pf_at == 2) issue_prefetch();
    if (pf) {
        std::swap(F->ev_pf, F->ev_pf_prev);   // the next layer waits on THIS layer's prefetch
        pf_pending = true;
    }
    // the paced promotions' next bytes: across the link while the next layer's mixer runs (no zero-copy reads there)
    if (hc_cpu) F->bg_after_hc = true;
    else if (!F->kda_graph_on) F->bg_drain(s, F->bg_pace);
    return true;
}

// MANTIC_DS4_DUMP_FEAT=<file> (debug, the DSpark probe): append the residual streams a layer of
// MANTIC_DS4_DUMP_FEAT_LAYERS (default 40,41,42: the drafter's target layers) leaves - hc x n_embd floats a layer, in
// the list's order, every position the token path runs
void Ds41Model::fast_dump_feat(int il, const float* R) {
    static const char* feat_file = getenv("MANTIC_DS4_DUMP_FEAT");
    if (feat_file == nullptr || !feat_file[0] || !g_.dsv4()) return;
    static const std::vector<int> feat_layers = [] {
        std::vector<int> v;
        const char* l = getenv("MANTIC_DS4_DUMP_FEAT_LAYERS");
        for (const char* q = l != nullptr ? l : "40,41,42"; *q;) {
            char* e = nullptr;
            const long x = std::strtol(q, &e, 10);
            if (e == q) break;
            v.push_back((int) x);
            q = *e == ',' ? e + 1 : e;
        }
        return v;
    }();
    for (int fl : feat_layers)
        if (fl == il) {
            cudaStreamSynchronize(fast_->cs);
            std::vector<float> fb((size_t) g_.hc * g_.n_embd);
            cudaMemcpy(fb.data(), R, fb.size() * sizeof(float), cudaMemcpyDeviceToHost);
            if (FILE* f = std::fopen(feat_file, "ab")) {
                std::fwrite(fb.data(), sizeof(float), fb.size(), f);
                std::fclose(f);
            }
        }
}

bool Ds41Model::fast_layers(int64_t p, bool hop_in, std::string& err) {
    (void) hop_in;
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    cudaStream_t s = F->cs;
    static const bool dumps = getenv("MANTIC_CB_DIR") != nullptr;
    bool pf_pending = false;
    float* Rc = state_;
    float* Ro = state_ + (int64_t) g.hc * g.n_embd;
    const char* graph_opt = getenv("MANTIC_KDA_GRAPH");
    const bool graphs = graph_opt && std::atoi(graph_opt) != 0 && n_parts_ == 1 && !hop_in && !F->prof_on && !dumps &&
                        F->max_pf == 0 && F->n_ahead == 0 && getenv("MANTIC_DUMP_H") == nullptr;
    F->kda_graph_on = graphs;
    if (graphs) F->bg_drain(nullptr, SIZE_MAX);   // (paced copies are not issued from inside a capture)
    F->hc_cpu_on = F->bg_after_hc = false;
    if (F->prof_on) F->mark("start");
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const auto body = [&]() -> bool {
        // deepseek41: Engram before the layer's read - the previous FFN's write alone first, then the add into the
        // streams, then a read without a write
        bool wrote = il != l0_;
        if (g.v41 && Ly.eng >= 0) {
            if (il != l0_) {
                gf::hc_post(F->ffn, Rc, F->post, F->comb, g.n_embd, Ro, s);
                std::swap(Rc, Ro);
                wrote = false;
            }
            if (!dsv41_engram_add(il, Rc, err)) return false;
            abl_res(Rc, g.hc, g.n_embd, s);   // (Engram's rows are a residual write too)
        }
        // ---- the attention-side read (fused with the previous FFN's write)
        gf::HcArgs h;
        h.block_out = wrote ? F->ffn : nullptr;
        h.R_old = Rc;
        h.R_new = Ro;
        h.post_in = F->post;
        h.comb_in = F->comb;
        h.pre = F->pre;
        h.post = F->post;
        h.comb = F->comb;
        h.w_fn = Ly.hc_attn_fn;
        h.w_scale = Ly.hc_attn_scale;
        h.w_base = Ly.hc_attn_base;
        h.norm_w = Ly.attn_norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = g.n_embd;
        h.x = F->x;
        h.xq = F->xq;
        h.part = F->part;
        h.counter = F->counter;
        { // the collapse with the previous sublayer's pre (layer 0: the one-hot fast_token sets)
            h.pre = F->v41_pre[0];
            h.pre_use = F->v41_pre[1];
        }

        if (F->hc_cpu_on && wrote) {   // the last MoE's CPU-lane answer, added by this read (fast_moe)
            h.cpu_seq = F->hc_cpu_seq;
            h.cpu_ans = F->hc_cpu_ans;
            F->hc_cpu_on = false;
        }
        gf::hc(h, s);
        h.cpu_seq = nullptr;
        h.cpu_ans = nullptr;
        if (F->bg_after_hc) {
            F->bg_after_hc = false;
            F->bg_drain(s, F->bg_pace);
        }
        if (F->prof_on) F->mark("hc_attn");
        if (wrote) std::swap(Rc, Ro);
        abl_cap(il, Rc, g.hc, s);
        if (il > l0_) fast_dump_feat(il - 1, Rc);   // (the layer before's output: the residual entering this one)
        if (dumps) {
            const std::string Ls = std::to_string(il);
            if (il != l0_) fast_dump(s, "l_out-" + std::to_string(il - 1), Rc, (int64_t) g.hc * g.n_embd);
            fast_dump(s, "attn_norm-" + Ls, F->x, g.n_embd);
        }

        {
            if (!fast_dsv41_attn(il, p, err)) return false;
        }

        // expert deferral: the layer before's CPU-lane part into the streams now (its own write weights), so this
        // layer's router and experts see it; the attention above did not
        if (F->defer && Ly.moe && il > g.dense_lead && il > l0_) {
            gf::hc_defer_add(F->md, F->post_defer, g.n_embd, Rc, s);
            if (F->prof_on) F->mark("hc_defer_add");
        }
        // DSpark's features: the layer before's complete output (its deferred part added above)
        if (dsp_ != nullptr && il > l0_) dspark_capture(il - 1, Rc, 0, s);
        // ---- the FFN-side read (fused with the mixer's write)
        abl_out(il, 0, F->mixer, 1, g.n_embd, s);
        h.block_out = F->mixer;
        h.R_old = Rc;
        h.R_new = Ro;
        h.w_fn = Ly.hc_ffn_fn;
        h.w_scale = Ly.hc_ffn_scale;
        h.w_base = Ly.hc_ffn_base;
        h.norm_w = Ly.ffn_norm;
        {
            h.pre = F->v41_pre[1];
            h.pre_use = F->v41_pre[0];
        }

        gf::hc(h, s);
        if (F->prof_on) F->mark("hc_ffn");
        std::swap(Rc, Ro);
        if (dumps) {
            const std::string Ls = std::to_string(il);
            fast_dump(s, "hc_attn_post-" + Ls, Rc, (int64_t) g.hc * g.n_embd);
            fast_dump(s, "ffn_norm-" + Ls, F->x, g.n_embd);
            fast_dump(s, "mixer-" + Ls, F->mixer, g.n_embd);
        }

        if (!Ly.moe) {
            gf::MvJob j[2];
            j[0] = {Ly.ffn_gate.q, F->xq, F->x, F->dg, nullptr, 1.0f, Ly.ffn_gate.type, g.n_embd, g.n_ff_dense};
            j[1] = {Ly.ffn_up.q, F->xq, F->x, F->du, nullptr, 1.0f, Ly.ffn_up.type, g.n_embd, g.n_ff_dense};
            if (!gf::mv(j, 2, s)) { err = "glm fast: dense ffn"; return false; }
            if (F->prof_on) F->mark("dense_gu_mv");
            gf::swiglu_q8(F->dg, F->du, g.swiglu_shexp, g.n_ff_dense, F->dhq, s);
            if (F->prof_on) F->mark("dense_swiglu");
            gf::MvJob dn = {Ly.ffn_down.q, F->dhq, nullptr, F->ffn, nullptr, 1.0f, Ly.ffn_down.type, g.n_ff_dense,
                            g.n_embd};
            if (!gf::mv(&dn, 1, s)) { err = "glm fast: dense ffn down"; return false; }
            if (F->prof_on) F->mark("dense_down_mv");
        } else {
            if (!fast_moe(il, pf_pending, err)) return false;
        }
        abl_out(il, 1, F->ffn, 1, g.n_embd, s);   // (complete: an edit keeps the CPU lane's answer out of the read)
        if (dumps) fast_dump(s, "ffn_out-" + std::to_string(il), F->ffn, g.n_embd);
        return true;
        };
        if (graphs && Ly.recr) {
            bool replayed = false;
            const fast::LayerGraphs::Key key{F->cpu_plan, Rc, Ro};
            if (!F->kda_graphs.enqueue(il, key, s, F->expected, Ly.moe ? 1 : 0, body, replayed, err))
                return false;
            // Capture executes the host pointer swaps; replay only executes device
            // work. Maintain the identical residual convention in both cases.
            if (replayed) {
                if (il != l0_) std::swap(Rc, Ro);
                std::swap(Rc, Ro);
            }
        } else if (!body()) {
            return false;
        }
    }
    // the last layer's write half: R (in the OTHER buffer) = post x ffn + comb . R  (fast_moe leaves no answer to a
    // hc3 read past the part's last layer; the check is for safety)
    if (F->hc_cpu_on) {
        gf::MoeDev d;
        d.cpu_seq = (unsigned int*) F->hc_cpu_seq;
        d.cpu_ans = F->hc_cpu_ans;
        gf::moe_cpu_wait(d, g.n_embd, F->ffn, s);
        F->hc_cpu_on = false;
    }
    if (F->bg_after_hc) {
        F->bg_after_hc = false;
        F->bg_drain(s, F->bg_pace);
    }
    gf::hc_post(F->ffn, Rc, F->post, F->comb, g.n_embd, Ro, s);
    if (l1_ == g.n_layers) abl_cap(g.n_layers, Ro, g.hc, s);
    if (F->prof_on) F->mark("hc_post_end");
    fast_dump_feat(l1_ - 1, Ro);
    if (dsp_ != nullptr) dspark_capture(l1_ - 1, Ro, 0, s);
    // keep the convention "the residual lives at state_" for the hop and the head: copy back
    if (Ro != state_)
        cudaMemcpyAsync(state_, Ro, (size_t) g.hc * g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, s);
    { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { err = std::string("glm fast: ") + cudaGetErrorString(e); return false; } }
    return true;
}

// deepseek41: the router bias of image rows (tools/iq_pack.py writes it beside the pack: n_layers x n_expert F32,
// layer order, from the GGUF's blk.N.exp_probs_b_vl.bias).  An image row selects its experts with it where a text
// row uses exp_probs_b; the weights stay the unbiased scores either way (batch.cu route_kernel).  A pack without
// the file serves text: a prompt with image rows is then refused (main.cpp).  This layer split's layers only.
bool Ds41Model::dsv41_image_bias(std::string& err) {
    (void) err;   // (whatever is wrong with the file, the model still serves text: never a failed start)
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    if (pack_dir_.empty()) return true;
    const std::string path = pack_dir_ + "/exp_probs_b_vl.f32";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return true;
    const size_t n = (size_t) g.n_layers * (size_t) g.n_expert;
    const auto text_only = [&](const std::string& why) {
        std::fprintf(stderr, "deepseek41: %s - the model reads no images\n", why.c_str());
        if (F->router_bias_vl_d != nullptr) cudaFree(F->router_bias_vl_d);
        F->router_bias_vl_d = nullptr;
        return true;
    };
    if ((size_t) f.tellg() != n * sizeof(float))
        return text_only(path + " is not " + std::to_string(g.n_layers) + " x " + std::to_string(g.n_expert) +
                         " F32 values");
    std::vector<float> bias(n);
    f.seekg(0);
    if (!f.read((char*) bias.data(), (std::streamsize) (n * sizeof(float)))) return text_only("cannot read " + path);
    if (cudaMalloc(&F->router_bias_vl_d, n * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        F->router_bias_vl_d = nullptr;
        return text_only("the image router bias did not allocate");
    }
    if (cudaMemcpy(F->router_bias_vl_d, bias.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return text_only("the image router bias did not upload");
    }
    for (int il = l0_; il < l1_; ++il) {
        auto& Ly = F->L[(size_t) il];
        // (a layer without a bias of its own - a hash-routed one - has no image bias either)
        if (Ly.moe && Ly.router_bias != nullptr) Ly.router_bias_vl = F->router_bias_vl_d + (size_t) il * g.n_expert;
    }
    std::fprintf(stderr, "deepseek41: image router bias loaded (%s)\n", path.c_str());
    return true;
}

bool Ds41Model::image_bias() const {
    if (fast_ == nullptr || fast_->router_bias_vl_d == nullptr || split_next_) return false;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = fast_->L[(size_t) il];
        if (Ly.moe && Ly.router_bias_vl == nullptr) return false;
    }
    return true;
}

bool Ds41Model::fast_token(int32_t token, std::string& err, bool need_argmax) {
    FastState* F = fast_;
    const Ds41Geometry& g = g_;
    if (token < 0) {   // an image row (prefill_image_row): only the prompt path reads them
        err = "deepseek41: an image row reached the token path";
        return false;
    }
    dspark_settle();   // (a window's kept columns before this token's features take column 0)
    if (!seq_ensure(pos_ + 1, err, true)) return false;   // (the sequence's extent holds this position's rows)
    const int64_t p = pos_++;
    const bool gp = F->gap_on && split_next_ == nullptr;
    if (gp) {
        cudaEventRecord(F->ev_g0, F->cs);   // the first command of this token: when it reaches the GPU
        if (F->gap_live)
            F->gap_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - F->t_ready).count();
    }
    // between tokens (every device idle): finished promotions go live in the device tables
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!m->fast_boundary(err)) return false;
    }
    cudaSetDevice(dev_);
    const auto te0 = std::chrono::steady_clock::now();
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
        m->fast_->cur_tok = token;   // hash routing
    }
    // ---- the embedding row (host-dequantized from the shard mapping) -> the 4 streams
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm fast: no embedding dequantizer";
        return false;
    }
    if (F->emb_tab_d != nullptr) {
        // the row from the pinned table, gathered by the kernel (the id read host-mapped): no copy engine
        F->tok_in_h[0] = token;
        gf::embed_rows_q(pack_emb_type_, F->emb_tab_d, F->tok_in_d, 1, g.n_embd, F->emb, F->cs);
    } else {
        tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd), F->emb_h,
                     g.n_embd);
        if (!fast::cuda_ok(cudaMemcpyAsync(F->emb, F->emb_h, (size_t) g.n_embd * sizeof(float),
                                           cudaMemcpyHostToDevice, F->cs), "token embedding", err)) return false;
    }
    abl_res(F->emb, 1, g.n_embd, F->cs);
    { gf::embed_streams(F->emb, state_, g.n_embd, F->cs); }
    {
        static const float onehot[4] = {1.0f, 0.0f, 0.0f, 0.0f};   // layer 0's attention collapses stream 0
        if (!fast::cuda_ok(cudaMemcpyAsync(F->v41_pre[1], onehot, sizeof(onehot), cudaMemcpyHostToDevice, F->cs),
                           "token stream weights", err)) return false;
        if (!dsv41_engram_token(token, err)) return false;
    }

    if (gp) {
        cudaEventRecord(F->ev_gs, F->cs);
        F->gap_emb += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
    }
    if (!fast_layers(p, false, err)) return false;
    if (dsp_ != nullptr && !dspark_commit(p, 1, false, F->cs)) {
        err = "dspark: the context commit";
        return false;
    }
    // each later part of a split: the residual crosses over through the previous part's pinned hop buffer, the
    // copy ordered on the devices by an event (the host never waits between the parts)
    Ds41Model* tail = this;
    for (Ds41Model* B = split_next_.get(); B != nullptr; B = B->split_next_.get()) {
        FastState* FA = tail->fast_;
        FastState* FB = B->fast_;
        const size_t hop = (size_t) g.hc * g.n_embd * sizeof(float);
        cudaSetDevice(tail->dev_);
        cudaMemcpyAsync(FA->hop_h, tail->state_, hop, cudaMemcpyDeviceToHost, FA->cs);
        cudaEventRecord(FA->ev_hop, FA->cs);
        cudaSetDevice(B->dev_);
        B->pos_ = pos_;
        cudaStreamWaitEvent(FB->cs, FA->ev_hop, 0);
        cudaMemcpyAsync(B->state_, FA->hop_h, hop, cudaMemcpyHostToDevice, FB->cs);
        if (!B->fast_layers(p, true, err)) return false;
        tail = B;
    }
    FastState* FT = tail->fast_;
    cudaSetDevice(tail->dev_);
    {
        if (!tail->dsv41_head(err)) return false;
    }

    // MANTIC_DUMP_H=<file> (debug): append every position's final hidden state (output_norm of the stream mean - what the
    // NextN/MTP block reads) as n_embd floats
    static const char* dh = getenv("MANTIC_DUMP_H");
    if (dh != nullptr && dh[0]) {
        cudaStreamSynchronize(FT->cs);
        std::vector<float> hb((size_t) g.n_embd);
        cudaMemcpy(hb.data(), FT->head_x, hb.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (FILE* f = std::fopen(dh, "ab")) {
            std::fwrite(hb.data(), sizeof(float), hb.size(), f);
            std::fclose(f);
        }
    }
    const WSlot& ow = tail->ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, FT->head_xq, FT->head_x, tail->sc_ + tail->sc_logits, nullptr, 1.0f, ow.type, g.n_embd,
                   g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!gf::mv(&o, 1, FT->cs)) {
        err = "glm fast: output head (type " + std::to_string(ow.type) + ")";
        return false;
    }
    if (need_argmax && FT->zero_copy) {
        gf::argmax(tail->sc_ + tail->sc_logits, g.n_vocab, FT->tok_hd, FT->cs);   // straight into the host-mapped word
    } else if (need_argmax) {
        gf::argmax(tail->sc_ + tail->sc_logits, g.n_vocab, FT->tok, FT->cs);
        if (!fast::cuda_ok(cudaMemcpyAsync(FT->tok_h, FT->tok, sizeof(int), cudaMemcpyDeviceToHost, FT->cs),
                           "token argmax", err)) return false;
    }
    if (gp) cudaEventRecord(F->ev_ge[F->gap_par], F->cs);
    if (!fast::cuda_ok(cudaEventRecord(FT->ev_done, FT->cs), "token completion", err)) return false;
    // wait for the token (the service threads answer misses meanwhile)
    const auto tw = std::chrono::steady_clock::now();
    bool warned = false;
    cudaError_t done;
    while ((done = cudaEventQuery(FT->ev_done)) == cudaErrorNotReady) {
        if (F->token_spin) cpu_relax(); else std::this_thread::yield();
        if (!warned && std::chrono::steady_clock::now() - tw > std::chrono::seconds(10)) {
            warned = true;
            for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get()) {
                const FastState* Fm = m->fast_;
                unsigned int last = 0;
                for (int i = 0; i < gf::kRingSize; ++i) last = std::max(last, (unsigned int) Fm->ring_h[i].seq);
                std::fprintf(stderr, "glm fast: token %lld waiting > 10 s - CUDA%d last route seq %u, last answer %u\n",
                             (long long) p, m->dev_, last, (unsigned int) Fm->resp_h->seq);
            }
        }
    }
    if (!fast::cuda_ok(done, "glm token completion", err)) return false;
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get())
        if (!m->fast_->route_ok(err)) return false;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm fast: ") + cudaGetErrorString(e);
        return false;
    }
    if (gf::launch_errors() > 0) {
        err = "glm fast: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    // The device wait flags are released on I/O failure too. Check the owning
    // token before publishing its argmax, logits, or any result to another worker.
    if (g.v41 && !dsv41_engram_ok(err)) return false;
    last_tok_ = need_argmax ? FT->tok_h[0] : -1;
    if (gp) fast_gap_mark(tw);
    for (Ds41Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ && m->fast_->prof_on) {
            cudaSetDevice(m->dev_);
            m->fast_->collect();
        }
    cudaSetDevice(dev_);
    return true;
}

// A sampled (not greedy) token from this half's logits, drawn on its own stream and read back through the pinned
// token word.  On the default stream the draw ended in a device-wide sync, which also waited for the tier copies in
// flight on the copy stream every sampled token - and on Windows / HIP lost the prompt after the first token (#6,
// found by jerem91150).  The stream holds this position's forward and nothing after it (the split's tail drains
// before it takes its next position), so the logits read are the ones just computed.
int Ds41Model::fast_sample(mantic::kernels::SamplerParams& sp, std::string& err, const float* logits) {
    FastState* F = fast_;
    cudaSetDevice(dev_);
    const auto ts0 = std::chrono::steady_clock::now();
    // how the draw fell (sample_info()): words 4..7 of the token word's host-mapped page, written by the sampled
    // kernel beside the token - a greedy launch leaves the rank at the -1 set here
    float* info_h = F->zero_copy ? (float*) (F->tok_h + 4) : nullptr;
    if (info_h != nullptr) info_h[2] = -1.0f;
    if (!mantic::kernels::sample_tokens(logits ? logits : sc_ + sc_logits, 1, (int) g_.n_vocab, nullptr, 0, sp,
                                        F->zero_copy ? F->tok_hd : d_tok_, F->cs,
                                        F->zero_copy ? (float*) (F->tok_hd + 4) : nullptr)) {
        err = "glm sampler launch failed";
        return -1;
    }
    if (!F->zero_copy && !fast::cuda_ok(cudaMemcpyAsync(F->tok_h, d_tok_, sizeof(int), cudaMemcpyDeviceToHost, F->cs),
                                        "glm sampler copy", err)) return -1;
    if (!fast::cuda_ok(cudaStreamSynchronize(F->cs), "glm sampler", err) || !F->route_ok(err)) return -1;
    for (int i = 0; i < mantic::kernels::SAMPLE_INFO; ++i)
        sample_info_[i] = info_h != nullptr ? info_h[i] : i == 2 ? -1.0f : 0.0f;
    if (F->gap_on) {
        F->gap_sample += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
        ++F->gap_sample_n;
    }
    return F->tok_h[0];
}

// MANTIC_GAP_PROF: a token (or window) is ready at the host - the spin since `tw` ends, the GPU's idle gap before
// this token (its previous end event -> its first launch) is read, and the clock for the host's share starts
void Ds41Model::fast_gap_mark(std::chrono::steady_clock::time_point tw) {
    FastState* F = fast_;
    const auto now = std::chrono::steady_clock::now();
    F->gap_spin += std::chrono::duration<double, std::milli>(now - tw).count();
    if (F->gap_live) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, F->ev_ge[F->gap_par ^ 1], F->ev_gs) == cudaSuccess) {
            F->gap_gpu += ms;
            ++F->gap_gpu_n;
        }
        if (cudaEventElapsedTime(&ms, F->ev_ge[F->gap_par ^ 1], F->ev_g0) == cudaSuccess) F->gap_notice += ms;
    }
    {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, F->ev_gs, F->ev_ge[F->gap_par]) == cudaSuccess) F->gap_busy += ms;
    }
    F->gap_par ^= 1;
    F->gap_live = true;
    F->t_ready = now;
    ++F->gap_n;
}

void Ds41Model::gap_report() {
    FastState* F = fast_;
    if (F == nullptr || !F->gap_on || F->gap_n == 0) return;
    const double n = (double) F->gap_n;
    std::fprintf(stderr,
                 "glm gap prof (%llu calls, ms/call): host after token %.3f (sampler %.3f x %.2f) | boundary sync %.3f "
                 "wait %.3f scan %.3f | embed %.3f | spin %.3f | GPU busy %.3f, idle between tokens %.3f (%llu), "
                 "of it before the next token's first command %.3f\n",
                 (unsigned long long) F->gap_n, F->gap_host / n,
                 F->gap_sample / (double) std::max<uint64_t>(1, F->gap_sample_n), (double) F->gap_sample_n / n,
                 F->gap_bsync / n, F->gap_bwait / n, F->gap_bscan / n, F->gap_emb / n, F->gap_spin / n, F->gap_busy / n,
                 F->gap_gpu / (double) std::max<uint64_t>(1, F->gap_gpu_n), (unsigned long long) F->gap_gpu_n,
                 F->gap_notice / (double) std::max<uint64_t>(1, F->gap_gpu_n));
    F->gap_host = F->gap_bsync = F->gap_bwait = F->gap_bscan = F->gap_emb = F->gap_spin = F->gap_gpu = F->gap_sample = 0;
    F->gap_busy = F->gap_notice = 0;
    F->gap_n = F->gap_gpu_n = F->gap_sample_n = 0;
    F->gap_live = false;
}

// the bytes the expert pool may take from what is free: headroom kept (cuBLAS-free path; the context's own growth is
// already allocated in the state arena) - fast::default_reserve_mb, MANTIC_RESERVE_MB; MANTIC_POOL_GB caps it;
// MANTIC_VRAM_GB=<n> behaves like a card with n GB (the cap
// counts everything this process already holds on the device, so the pool gets what such a card would have).  The
// prompt path and the layer split search size from the same number, before the pool is carved (a discrete card's:
// fast_setup prices a unified-memory APU's pool itself).
size_t Ds41Model::pool_avail(size_t free_b, size_t total_b) {
    const size_t reserve = fast::vram_reserve_bytes(fast::default_reserve_mb(total_b));
    size_t avail = fast::expert_pool_budget(false, free_b, 0, reserve, 0, 0);
    if (getenv("MANTIC_POOL_GB")) avail = std::min(avail, fast::env_gib("MANTIC_POOL_GB"));
    if (getenv("MANTIC_VRAM_GB")) {
        const size_t cap = fast::env_gib("MANTIC_VRAM_GB");
        const size_t used = total_b - free_b;
        avail = std::min(avail, cap > used + reserve ? cap - used - reserve : (size_t) 0);
    }
    return avail;
}

// ---- the run's facts for the server's INFO line (Abyss Terminal): read once at the start, nothing on the token path
const char* Ds41Model::lane_kind() const {
    const FastState* F = fast_;
    if (F == nullptr || F->cpu_pool == nullptr) return "off";
    if (F->igpu_experts != nullptr) return "igpu";
    return "cpu";
}

const char* Ds41Model::drafter_kind() const {
    if (dsp_ != nullptr) return "dspark";
    return "none";
}

bool Ds41Model::defer_on() const { return fast_ != nullptr && fast_->defer; }

bool Ds41Model::mirror_configured() const {
    for (const auto& s : pack_shards_)
        if (s.fd_mirror >= 0) return true;
    return false;
}

bool Ds41Model::helper_configured() const {
    for (const Ds41Model* m = this; m != nullptr; m = m->split_next_.get())
        if (m->fast_ != nullptr && m->fast_->expert_helper != nullptr) return true;
    return false;
}

bool Ds41Model::forward_fast(const std::vector<int32_t>& tokens, std::vector<float>& logits_out,
                              std::string& err, bool need_argmax) {
    FastState* F = fast_;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        last_tok_ = -1;
        if (!fast_token(tokens[i], err, need_argmax && i + 1 == tokens.size())) {
            std::string pending;
            if (g_.v41 && !dsv41_engram_ok(pending) && err.empty()) err = pending;
            return false;
        }
        F->ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++F->tokens;
    }
    if (host_logits_) {
        Ds41Model* tail = this;
        while (tail->split_next_) tail = tail->split_next_.get();
        cudaSetDevice(tail->dev_);
        logits_out.resize((size_t) g_.n_vocab);
        if (cudaMemcpy(logits_out.data(), tail->sc_ + tail->sc_logits, (size_t) g_.n_vocab * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "glm fast: logits copy";
            return false;
        }
        cudaSetDevice(dev_);
    }
    return true;
}

}  // namespace mantic::core
