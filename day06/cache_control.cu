// Day 6 example: seeing the L2 cache, and steering it
//
// Two experiments, each one a prediction you make first and a number the GPU
// gives you afterwards.
//
// Experiment 1 -- where does the L2 end, and what does LRU do at the edge?
//   One kernel reads a buffer of S bytes over and over. While S fits in L2,
//   every pass after the first is served from L2; once it doesn't, from DRAM.
//   Next to each measurement the program prints what a small software model
//   of the L2 predicts, once with LRU replacement and once with random
//   replacement. Under LRU a cyclic sweep just 10% larger than the cache gets
//   NO hits at all: every line is evicted just before it is needed again.
//   Random replacement degrades gradually. Which one does the hardware
//   resemble?
//
//   Two columns of measurements:
//     ld.cg    __ldcg(): cache in L2 only, bypass L1   -> the L2 on its own
//     ld       a plain load: L1 and L2                 -> what code normally gets
//
// Experiment 2 -- protecting hot data from a stream.
//   A "hot" buffer (think lookup table, weights) is read after a "stream"
//   (data read once) four times the size of L2. LRU keeps whatever was used
//   most recently, which is the stream, so the hot buffer comes back from
//   DRAM every time. Three ways to tell the cache otherwise:
//     ld.cs            the stream is read with __ldcs(): evict-first
//     persisting L2    the hot buffer is marked with an access policy window:
//                      its lines go to a set-aside part of L2 that ordinary
//                      lines cannot evict (compute capability 8.0+)
//   Only the hot kernel is timed. Faster = more of it came from L2.
//
// Build:  ./compile.sh day06/cache_control.cu      (login node, repository root)
// Run:    sbatch --time=00:02:00 submit_rtx.sh  cache_control
//         sbatch --time=00:02:00 submit_h100.sh cache_control
//
// Cross-check either experiment with the L2 hit rate itself:
//   ncu --metrics lts__t_sector_hit_rate.pct ./cache_control

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include "../common/cuda_check.h"
#include "../common/timer.h"

constexpr int    THREADS          = 256;
constexpr size_t BYTES_PER_LAUNCH = 64u << 20;   // experiment 1: repeat small buffers up to this
constexpr int    TIMED_LAUNCHES   = 5;
constexpr int    ROUNDS           = 30;          // experiment 2: stream + hot, this many times

static int g_grid = 0;   // blocks: enough to fill every SM, no more

// ======================================================= the software L2 model
//
// Set-associative, 128-byte lines, 16 ways. The real L2 hashes addresses
// across sets and slices and its replacement policy is undocumented, so this
// is a model, not a simulator: it shows what a textbook LRU cache of the same
// size would do with the same access pattern.

struct cache_model_t
{
    int ways;
    size_t sets;
    bool lru;
    std::vector<uint64_t> tag, last_use;
    uint64_t clock = 0;
    uint32_t rng = 2463534242u;

    cache_model_t(size_t bytes, int ways_, bool lru_)
        : ways(ways_), sets(bytes / (128 * ways_)), lru(lru_),
          tag(sets * ways_, UINT64_MAX), last_use(sets * ways_, 0) {}

    bool access(uint64_t line)
    {
        uint64_t *t = &tag[(line % sets) * ways];
        uint64_t *u = &last_use[(line % sets) * ways];
        ++clock;
        for (int w = 0; w < ways; ++w)
            if (t[w] == line) { u[w] = clock; return true; }

        int victim = -1;
        for (int w = 0; w < ways && victim < 0; ++w)
            if (t[w] == UINT64_MAX) victim = w;               // a free way first
        if (victim < 0) {
            if (lru) {                                        // least recently used
                victim = 0;
                for (int w = 1; w < ways; ++w) if (u[w] < u[victim]) victim = w;
            } else {                                          // any way at random
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                victim = rng % ways;
            }
        }
        t[victim] = line;
        u[victim] = clock;
        return false;
    }
};

// Hit rate of a cyclic sweep over `ws` bytes, after the first (cold) pass.
static double model_hit_pct(size_t l2_bytes, size_t ws, bool lru)
{
    cache_model_t c(l2_bytes, 16, lru);
    const uint64_t lines = ws / 128;
    uint64_t hits = 0, total = 0;
    for (int pass = 0; pass < 4; ++pass)
        for (uint64_t l = 0; l < lines; ++l) {
            const bool hit = c.access(l);
            if (pass > 0) { hits += hit; ++total; }
        }
    return 100.0 * hits / total;
}

// ======================================================= kernels
//
// All of them read 16 bytes per thread per step, grid-stride, and fold what
// they read into a value that is written only if it equals an impossible
// constant. Without that the compiler would delete the loads as unused.

enum load_t { LD_DEFAULT, LD_CG, LD_CS };

template <load_t L>
__device__ __forceinline__ uint4 load(const uint4 *p)
{
    if (L == LD_CG) return __ldcg(p);   // cache global: L2 only
    if (L == LD_CS) return __ldcs(p);   // cache streaming: evict first
    return *p;                          // default: L1 and L2
}

template <load_t L>
__global__ void read_kernel(const uint4 *__restrict__ buf, size_t n, int passes, unsigned *sink)
{
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (int p = 0; p < passes; ++p)
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
            const uint4 v = load<L>(buf + i);
            acc += v.x + v.y + v.z + v.w;
        }
    if (acc == 0x9E3779B9u) *sink = acc;
}

template <load_t L>
static void read(const void *buf, size_t bytes, int passes, unsigned *sink, cudaStream_t s = 0)
{
    read_kernel<L><<<g_grid, THREADS, 0, s>>>((const uint4 *)buf, bytes / 16, passes, sink);
    CUDA_CHECK_LAST_ERROR();
}

// ======================================================= experiment 2 helpers

// Attach (or, with bytes = 0, remove) a persisting access policy window to a
// stream. Kernels launched into that stream then treat accesses inside
// [base, base + bytes) as persisting: those lines go to the set-aside part of
// L2 and are not evicted by ordinary (non-persisting) lines.
static void set_persisting_window(cudaStream_t s, void *base, size_t bytes, size_t set_aside)
{
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr  = base;
    attr.accessPolicyWindow.num_bytes = bytes;
    // hitRatio: the fraction of the window that gets the persisting property.
    // If the window is larger than the set-aside, persisting lines would evict
    // each other; giving only part of it the property avoids that thrashing.
    attr.accessPolicyWindow.hitRatio  = bytes ? std::min(1.0f, (float)set_aside / (float)bytes) : 0.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    CUDA_CHECK(cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr));
}

// Read the stream (with load L), then time one read of the hot buffer.
// Returns the hot read's bandwidth in GB/s.
template <load_t L>
static double hot_after_stream(const void *hot, size_t hot_bytes, const void *stream, size_t stream_bytes,
                               bool with_stream, unsigned *sink, cudaStream_t s)
{
    kernel_timer_t t;
    read<LD_CG>(hot, hot_bytes, 1, sink, s);                       // warm-up
    for (int r = 0; r < ROUNDS; ++r) {
        if (with_stream) read<L>(stream, stream_bytes, 1, sink, s);   // untimed
        t.start(s);
        read<LD_CG>(hot, hot_bytes, 1, sink, s);
        t.stop(s);
    }
    return t.gb_per_s((double)hot_bytes);
}

// ======================================================= main

static void print_size(size_t b)
{
    if (b >= (1u << 20)) printf("%8.1f MiB", b / 1048576.0);
    else                 printf("%8.0f KiB", b / 1024.0);
}

int main()
{
    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));

    int blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, read_kernel<LD_CG>, THREADS, 0));
    g_grid = p.multiProcessorCount * blocks_per_sm;

    const size_t l2 = (size_t)p.l2CacheSize;
    printf("%s: %d SMs, L2 %.1f MiB, L1/shared %zu KiB per SM (%.1f MiB over all SMs)\n",
           p.name, p.multiProcessorCount, l2 / 1048576.0, p.sharedMemPerMultiprocessor / 1024,
           p.multiProcessorCount * (p.sharedMemPerMultiprocessor / 1048576.0));
    printf("persisting L2: up to %.1f MiB set-aside, access policy window up to %.1f MiB\n",
           p.persistingL2CacheMaxSize / 1048576.0, p.accessPolicyMaxWindowSize / 1048576.0);
    printf("DRAM theoretical peak: %.0f GB/s\n", kernel_timer_t::peak_gb_per_s(dev));

    unsigned *sink;
    CUDA_CHECK(cudaMalloc(&sink, sizeof(unsigned)));

    // ---------------------------------------------------------- experiment 1
    const double fractions[] = { 1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0 / 2, 0.75, 0.9,
                                 1.0, 1.1, 1.25, 1.5, 2.0, 4.0 };
    const size_t max_ws = (size_t)(4.0 * l2);

    void *buf;
    CUDA_CHECK(cudaMalloc(&buf, max_ws));
    CUDA_CHECK(cudaMemset(buf, 1, max_ws));

    printf("\nExperiment 1: read a working set of S bytes repeatedly\n");
    printf("%12s %6s | %10s %10s | %12s %12s\n", "S", "S/L2", "LRU model", "random", "ld.cg GB/s", "ld GB/s");
    printf("%12s %6s | %10s %10s | %12s %12s\n", "", "", "hit %", "hit %", "(L2 only)", "(L1 + L2)");

    for (double f : fractions) {
        const size_t ws = ((size_t)(f * l2) + 4095) & ~(size_t)4095;
        const int passes = (int)std::max<size_t>(1, BYTES_PER_LAUNCH / ws);

        double gbps[2];
        for (int k = 0; k < 2; ++k) {
            kernel_timer_t t;
            for (int i = -1; i < TIMED_LAUNCHES; ++i) {       // i == -1: warm-up, fills the cache
                if (i >= 0) t.start();
                if (k == 0) read<LD_CG>(buf, ws, passes, sink);
                else        read<LD_DEFAULT>(buf, ws, passes, sink);
                if (i >= 0) t.stop();
                else CUDA_CHECK(cudaDeviceSynchronize());
            }
            gbps[k] = t.gb_per_s((double)ws * passes);
        }

        print_size(ws);
        printf("   %6.2f | %10.0f %10.0f | %12.0f %12.0f\n", f,
               model_hit_pct(l2, ws, true), model_hit_pct(l2, ws, false), gbps[0], gbps[1]);
    }

    // ---------------------------------------------------------- experiment 2
    // Hot buffer: half of L2, but no larger than the set-aside can hold.
    size_t hot_bytes = l2 / 2;
    if (p.persistingL2CacheMaxSize > 0)
        hot_bytes = std::min(hot_bytes, (size_t)p.persistingL2CacheMaxSize);
    hot_bytes &= ~(size_t)4095;
    const size_t stream_bytes = 4 * l2;

    void *hot = buf;                                      // reuse experiment 1's allocation:
    void *stream;                                         // 4 x L2 is plenty for both
    CUDA_CHECK(cudaMalloc(&stream, stream_bytes));
    CUDA_CHECK(cudaMemset(stream, 2, stream_bytes));

    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));

    printf("\nExperiment 2: hot buffer %.1f MiB, read after a stream of %.1f MiB\n",
           hot_bytes / 1048576.0, stream_bytes / 1048576.0);
    printf("  bandwidth of the hot read only (higher = more of it came from L2)\n");

    const double alone = hot_after_stream<LD_CG>(hot, hot_bytes, stream, stream_bytes, false, sink, s);
    const double cg    = hot_after_stream<LD_CG>(hot, hot_bytes, stream, stream_bytes, true,  sink, s);
    const double cs    = hot_after_stream<LD_CS>(hot, hot_bytes, stream, stream_bytes, true,  sink, s);
    printf("  %-44s %8.0f GB/s\n", "hot only, nothing in between", alone);
    printf("  %-44s %8.0f GB/s\n", "after stream read with ld.cg (normal)", cg);
    printf("  %-44s %8.0f GB/s\n", "after stream read with ld.cs (evict first)", cs);

    if (p.persistingL2CacheMaxSize > 0) {
        const size_t set_aside = std::min(hot_bytes, (size_t)p.persistingL2CacheMaxSize);
        const size_t window    = std::min(hot_bytes, (size_t)p.accessPolicyMaxWindowSize);
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, set_aside));
        set_persisting_window(s, hot, window, set_aside);

        const double pers = hot_after_stream<LD_CG>(hot, hot_bytes, stream, stream_bytes, true, sink, s);
        printf("  %-44s %8.0f GB/s\n", "after stream (ld.cg), hot marked persisting", pers);

        // Undo everything: the set-aside is shared by every kernel on the GPU,
        // and persisting lines stay persisting until they are reset.
        set_persisting_window(s, nullptr, 0, 0);
        CUDA_CHECK(cudaCtxResetPersistingL2Cache());
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    } else {
        printf("  %-44s %8s\n", "after stream, hot marked persisting", "n/a (not supported on this GPU)");
    }

    // Exercises
    //
    // 1. Before running: sketch the ld.cg column against S/L2. Where is the
    //    drop, and is it a cliff (LRU model) or a slope (random model)?
    //
    // 2. The ld column can stay fast past S/L2 = 1. Why? (Look at the L1 total
    //    printed in the first line, and at which thread reads which address in
    //    read_kernel: the same threads read the same addresses every pass.)
    //
    // 3. In experiment 2, which of "hot only" and the experiment 1 numbers
    //    should "persisting" approach, and which should "ld.cg" approach?
    //
    // 4. Make the hot buffer larger than the set-aside (multiply hot_bytes by
    //    2 after it is computed). What does hitRatio do now, and what happens
    //    to the persisting number?
    //
    // 5. Confirm one result without a timer:
    //      ncu --kernel-name regex:read_kernel --metrics lts__t_sector_hit_rate.pct ./cache_control
    //    and find the hot reads in the output (they are the launches with the
    //    hot buffer's size).

    CUDA_CHECK(cudaStreamDestroy(s));
    CUDA_CHECK(cudaFree(stream));
    CUDA_CHECK(cudaFree(buf));
    CUDA_CHECK(cudaFree(sink));
    return 0;
}
