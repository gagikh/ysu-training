// Day 4: Host <-> device transfer bandwidth, measured with std::chrono
//
// Five ways to move the same bytes between host RAM and device VRAM, every one
// timed the same way, for transfer sizes from 4 KiB to 256 MiB:
//
//   pageable     malloc'd host buffer   + cudaMemcpy            hidden staging copy in the driver
//   pinned       cudaMallocHost buffer  + cudaMemcpy            direct DMA by the copy engine
//   zero-copy    cudaHostAllocMapped    + a copy kernel         SMs read/write host RAM over the bus
//   UM-fault     cudaMallocManaged      + touch from other side on-demand page migration (page faults)
//   UM-prefetch  cudaMallocManaged      + cudaMemPrefetchAsync  bulk page migration, no faults
//
// "Upload" = H2D, "download" = D2H. For zero-copy there is no copy call at
// all: a kernel reads the mapped host buffer into a device buffer (upload) or
// writes a device buffer into it (download), so what is measured is how fast
// the SMs can stream across the host-device link.
//
// Build:  ./compile.sh day04/transfer_bandwidth.cu      (login node, repository root)
// Run:    sbatch --time=00:02:00 submit_rtx.sh  transfer_bandwidth logs/day04_rtx.csv
//         sbatch --time=00:02:00 submit_h100.sh transfer_bandwidth logs/day04_h100.csv
//         The CSV path is optional: one row per direction/mode/size, for plotting
//         bandwidth against transfer size (self-study task 1).
//
// Why std::chrono is honest here, when common/timer.h says to prefer cudaEvents:
// a host clock measures everything between its two now() calls, so it only
// measures the GPU work if that work has *finished* by the second now(). Every
// sample below therefore ends with cudaDeviceSynchronize() before the clock is
// stopped. The price is a few microseconds of call + synchronization overhead
// inside every sample. That is why small transfers show a tiny GB/s: they are
// latency-bound, not bandwidth-bound -- and a real program pays that latency too.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include "../common/cuda_check.h"
#include "../common/timer.h"   // only for kernel_timer_t::peak_gb_per_s(), as a reference

constexpr size_t KiB = 1024;
constexpr size_t MiB = 1024 * KiB;

constexpr size_t MIN_BYTES       = 4 * KiB;
constexpr size_t MAX_BYTES       = 256 * MiB;
constexpr size_t BYTES_PER_POINT = 256 * MiB;   // repetitions per size ~ this / size
constexpr int    MIN_REPS        = 5;
constexpr int    MAX_REPS        = 200;

enum memory_mode_t { PAGEABLE, PINNED, ZERO_COPY, UM_FAULT, UM_PREFETCH, NUM_MODES };
static const char *MODE_NAME[NUM_MODES] = { "pageable", "pinned", "zero-copy", "UM-fault", "UM-prefetch" };

enum direction_t { H2D, D2H, NUM_DIRS };
static const char *DIR_NAME[NUM_DIRS] = { "H2D (upload)", "D2H (download)" };

static int g_device     = 0;
static int g_max_blocks = 0;

// ---------------------------------------------------------------- timing

// steady_clock rather than high_resolution_clock: steady_clock is guaranteed
// monotonic (never adjusted backwards by NTP), which is what an interval
// timer needs. On Linux/glibc both have nanosecond resolution.
struct host_timer_t
{
    using clock = std::chrono::steady_clock;
    clock::time_point t0;

    void   start() { t0 = clock::now(); }
    double stop_ms() const
    {
        return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }
};

// One warm-up run, then `reps` timed runs; returns the median in ms.
// `prepare` is untimed and puts the data where the measurement expects it to
// start (only unified memory needs that). The median, not the mean, so that
// one sample hit by an OS interrupt does not move the result.
template <class Prepare, class Op>
static double median_ms(int reps, Prepare prepare, Op op)
{
    std::vector<double> samples;
    samples.reserve(reps);

    for (int r = -1; r < reps; ++r) {           // r == -1 is the warm-up
        prepare();
        CUDA_CHECK(cudaDeviceSynchronize());    // nothing left in flight from prepare()

        host_timer_t timer;
        timer.start();
        op();
        CUDA_CHECK(cudaDeviceSynchronize());    // stop the clock only when the GPU is done
        const double ms = timer.stop_ms();

        if (r >= 0) samples.push_back(ms);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

// GB/s with GB = 10^9 bytes, the same convention as common/timer.h.
static double gb_per_s(double bytes, double ms) { return bytes / (ms * 1e6); }

// ---------------------------------------------------------------- kernels

// 16 bytes per thread per iteration (uint4), grid-stride so any grid covers n.
// Wide, coalesced accesses matter most for zero-copy: every request crosses
// the bus, so the more bytes each request carries the better.
__global__ void copy_kernel(const uint4 *__restrict__ src, uint4 *__restrict__ dst, size_t n)
{
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = src[i];
}

__global__ void fill_kernel(uint4 *dst, size_t n, unsigned v)
{
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        dst[i] = make_uint4(v, v, v, v);
}

static int blocks_for(size_t n16)
{
    const size_t want = (n16 + 255) / 256;
    return (int)std::max<size_t>(1, std::min<size_t>(want, (size_t)g_max_blocks));
}

static void device_copy(const void *src, void *dst, size_t bytes)   // bytes % 16 == 0
{
    const size_t n = bytes / sizeof(uint4);
    copy_kernel<<<blocks_for(n), 256>>>((const uint4 *)src, (uint4 *)dst, n);
    CUDA_CHECK_LAST_ERROR();
}

static void device_fill(void *dst, size_t bytes, unsigned v)
{
    const size_t n = bytes / sizeof(uint4);
    fill_kernel<<<blocks_for(n), 256>>>((uint4 *)dst, n, v);
    CUDA_CHECK_LAST_ERROR();
}

// cudaMemPrefetchAsync changed signature in CUDA 13 (cudaMemLocation instead
// of a device id). The cluster uses 12.8; this keeps the file building on both.
static void prefetch(const void *p, size_t bytes, int dst)   // dst: device id or cudaCpuDeviceId
{
#if CUDART_VERSION >= 13000
    cudaMemLocation loc = {};
    loc.type = (dst == cudaCpuDeviceId) ? cudaMemLocationTypeHost : cudaMemLocationTypeDevice;
    loc.id   = (dst == cudaCpuDeviceId) ? 0 : dst;
    CUDA_CHECK(cudaMemPrefetchAsync(p, bytes, loc, 0, 0));
#else
    CUDA_CHECK(cudaMemPrefetchAsync(p, bytes, dst, 0));
#endif
}

// ---------------------------------------------------------------- buffers

struct buffers_t
{
    unsigned char *pageable = nullptr;   // malloc
    unsigned char *pinned   = nullptr;   // cudaMallocHost
    unsigned char *mapped   = nullptr;   // cudaHostAlloc(cudaHostAllocMapped): host address
    unsigned char *mapped_d = nullptr;   //   ... and the device address of the same bytes
    unsigned char *managed  = nullptr;   // cudaMallocManaged
    unsigned char *device   = nullptr;   // cudaMalloc
};

// The timed operation, per mode and direction.
static void upload(int mode, const buffers_t &b, size_t bytes)
{
    switch (mode) {
    case PAGEABLE:    CUDA_CHECK(cudaMemcpy(b.device, b.pageable, bytes, cudaMemcpyHostToDevice)); break;
    case PINNED:      CUDA_CHECK(cudaMemcpy(b.device, b.pinned,   bytes, cudaMemcpyHostToDevice)); break;
    case ZERO_COPY:   device_copy(b.mapped_d, b.device, bytes); break;   // SMs read host RAM
    case UM_FAULT:    device_copy(b.managed,  b.device, bytes); break;   // GPU faults pages over
    case UM_PREFETCH: prefetch(b.managed, bytes, g_device);     break;
    }
}

static void download(int mode, const buffers_t &b, size_t bytes)
{
    switch (mode) {
    case PAGEABLE:    CUDA_CHECK(cudaMemcpy(b.pageable, b.device, bytes, cudaMemcpyDeviceToHost)); break;
    case PINNED:      CUDA_CHECK(cudaMemcpy(b.pinned,   b.device, bytes, cudaMemcpyDeviceToHost)); break;
    case ZERO_COPY:   device_copy(b.device, b.mapped_d, bytes); break;   // SMs write host RAM
    // The CPU faults the pages back while reading them. This number includes a
    // host memcpy, because "the CPU reads the result" is how UM data comes home.
    case UM_FAULT:    std::memcpy(b.pageable, b.managed, bytes); break;
    case UM_PREFETCH: prefetch(b.managed, bytes, cudaCpuDeviceId); break;
    }
}

// Untimed: where the data must be before each sample starts. Unified memory
// remembers where its pages are, so without this every sample after the first
// would find the pages already at the destination and measure nothing.
static void before_upload(int mode, const buffers_t &b, size_t bytes)
{
    if (mode == UM_FAULT || mode == UM_PREFETCH)
        std::memset(b.managed, 1, bytes);           // CPU writes: pages now live in host RAM
}

static void before_download(int mode, const buffers_t &b, size_t bytes)
{
    if (mode == UM_FAULT || mode == UM_PREFETCH)
        device_fill(b.managed, bytes, 2u);          // GPU writes: pages now live in VRAM
}

// Upload a pattern, wipe the host side, download, compare. Unified memory is
// left out: its "transfer" never leaves the one buffer, so there is no
// separate destination to compare against.
static bool roundtrip_ok(int mode, const buffers_t &b, size_t bytes)
{
    unsigned char *h = (mode == PAGEABLE) ? b.pageable : (mode == PINNED) ? b.pinned : b.mapped;

    for (size_t i = 0; i < bytes; ++i) h[i] = (unsigned char)(i * 7 + 13);
    CUDA_CHECK(cudaMemset(b.device, 0, bytes));
    upload(mode, b, bytes);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::memset(h, 0, bytes);
    download(mode, b, bytes);
    CUDA_CHECK(cudaDeviceSynchronize());

    for (size_t i = 0; i < bytes; ++i)
        if (h[i] != (unsigned char)(i * 7 + 13)) return false;
    return true;
}

static void size_label(size_t bytes, char *out, size_t n)
{
    if (bytes >= MiB) snprintf(out, n, "%zu MiB", bytes / MiB);
    else              snprintf(out, n, "%zu KiB", bytes / KiB);
}

// ---------------------------------------------------------------- main

int main(int argc, char **argv)
{
    const char *csv_path = (argc > 1) ? argv[1] : nullptr;

    CUDA_CHECK(cudaSetDevice(g_device));
    CUDA_CHECK(cudaFree(0));   // create the context now; its ~100 ms must not land in a sample

    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, g_device));
    int can_map = 0, concurrent_managed = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, g_device));
    CUDA_CHECK(cudaDeviceGetAttribute(&concurrent_managed, cudaDevAttrConcurrentManagedAccess, g_device));
    g_max_blocks = p.multiProcessorCount * 16;

    // Modes this GPU/OS cannot do are reported as n/a instead of failing.
    // Without concurrentManagedAccess (e.g. Windows) there are no GPU page
    // faults and no prefetch: managed memory then migrates whole at each launch.
    bool enabled[NUM_MODES] = { true, true, can_map != 0, true, concurrent_managed != 0 };

    // ---- allocate once at the largest size, reuse for every size ----------
    buffers_t b;
    b.pageable = (unsigned char *)std::malloc(MAX_BYTES);
    if (!b.pageable) { fprintf(stderr, "malloc(%zu) failed\n", MAX_BYTES); return EXIT_FAILURE; }
    // malloc only reserves address space; the OS hands out a physical page at
    // its first touch. Touch every page now, or the first sample would time
    // page faults instead of the transfer.
    std::memset(b.pageable, 0, MAX_BYTES);

    CUDA_CHECK(cudaMallocHost((void **)&b.pinned, MAX_BYTES));
    std::memset(b.pinned, 0, MAX_BYTES);

    if (enabled[ZERO_COPY]) {
        CUDA_CHECK(cudaHostAlloc((void **)&b.mapped, MAX_BYTES, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer((void **)&b.mapped_d, b.mapped, 0));
        std::memset(b.mapped, 0, MAX_BYTES);
    }

    CUDA_CHECK(cudaMallocManaged((void **)&b.managed, MAX_BYTES));
    CUDA_CHECK(cudaMalloc((void **)&b.device, MAX_BYTES));
    CUDA_CHECK(cudaMemset(b.device, 0, MAX_BYTES));

    // ---- reference: device memory itself ----------------------------------
    // A device-to-device cudaMemcpy reads AND writes each byte, so it moves
    // 2 x count bytes through VRAM. Use the two halves of the device buffer.
    const size_t half = MAX_BYTES / 2;
    const double d2d_ms = median_ms(10, [] {}, [&] {
        CUDA_CHECK(cudaMemcpy(b.device + half, b.device, half, cudaMemcpyDeviceToDevice));
    });
    const double d2d_gbps  = gb_per_s(2.0 * half, d2d_ms);
    const double peak_gbps = kernel_timer_t::peak_gb_per_s(g_device);

    printf("Device %d: %s  (sm_%d%d, %d SMs)\n", g_device, p.name, p.major, p.minor, p.multiProcessorCount);
    printf("  device memory : %.0f GB/s theoretical peak, %.0f GB/s measured (cudaMemcpy D2D)\n",
           peak_gbps, d2d_gbps);
    printf("  zero-copy     : %s\n", enabled[ZERO_COPY] ? "supported" : "n/a (canMapHostMemory = 0)");
    printf("  UM prefetch   : %s\n", enabled[UM_PREFETCH] ? "supported" : "n/a (concurrentManagedAccess = 0)");
    printf("  timing        : std::chrono::steady_clock around op + cudaDeviceSynchronize(),\n"
           "                  median of %d..%d runs after one warm-up; GB = 1e9 bytes\n",
           MIN_REPS, MAX_REPS);

    printf("  round-trip check (1 MiB):");
    for (int m : { PAGEABLE, PINNED, ZERO_COPY }) {
        if (!enabled[m]) continue;
        const bool ok = roundtrip_ok(m, b, 1 * MiB);
        printf("  %s %s", MODE_NAME[m], ok ? "OK" : "FAILED");
        if (!ok) { printf("\n"); return EXIT_FAILURE; }
    }
    printf("\n");

    // ---- the sweep ---------------------------------------------------------
    std::vector<size_t> sizes;
    for (size_t s = MIN_BYTES; s <= MAX_BYTES; s *= 4) sizes.push_back(s);
    const size_t S = sizes.size();

    std::vector<double> ms[NUM_DIRS][NUM_MODES], bw[NUM_DIRS][NUM_MODES];
    std::vector<int> reps_used(S);

    for (size_t si = 0; si < S; ++si) {
        const size_t bytes = sizes[si];
        const int reps = (int)std::min<size_t>(MAX_REPS, std::max<size_t>(MIN_REPS, BYTES_PER_POINT / bytes));
        reps_used[si] = reps;

        for (int m = 0; m < NUM_MODES; ++m) {
            for (int d = 0; d < NUM_DIRS; ++d) {
                double t = 0.0;
                if (enabled[m]) {
                    if (d == H2D)
                        t = median_ms(reps, [&] { before_upload(m, b, bytes); },
                                            [&] { upload(m, b, bytes); });
                    else
                        t = median_ms(reps, [&] { before_download(m, b, bytes); },
                                            [&] { download(m, b, bytes); });
                }
                ms[d][m].push_back(t);
                bw[d][m].push_back(enabled[m] ? gb_per_s((double)bytes, t) : 0.0);
            }
        }
    }

    // ---- tables ------------------------------------------------------------
    char label[32];
    for (int d = 0; d < NUM_DIRS; ++d) {
        printf("\n%s, GB/s\n%10s %6s", DIR_NAME[d], "size", "runs");
        for (int m = 0; m < NUM_MODES; ++m) printf(" %12s", MODE_NAME[m]);
        printf("\n");
        for (size_t si = 0; si < S; ++si) {
            size_label(sizes[si], label, sizeof label);
            printf("%10s %6d", label, reps_used[si]);
            for (int m = 0; m < NUM_MODES; ++m) {
                if (enabled[m]) printf(" %12.2f", bw[d][m][si]);
                else            printf(" %12s", "n/a");
            }
            printf("\n");
        }
    }

    // Small transfers: GB/s is the wrong lens, time is. Show the 4 KiB latency.
    printf("\nSmallest transfer (%zu KiB), microseconds per call:\n", sizes[0] / KiB);
    for (int d = 0; d < NUM_DIRS; ++d) {
        printf("  %-15s", DIR_NAME[d]);
        for (int m = 0; m < NUM_MODES; ++m)
            if (enabled[m]) printf("  %s %.1f", MODE_NAME[m], ms[d][m][0] * 1000.0);
        printf("\n");
    }

    // The two comparisons the day is about, at the largest size.
    const size_t L = S - 1;
    size_label(sizes[L], label, sizeof label);
    printf("\nAt %s:\n", label);
    printf("  pinned vs pageable : H2D %.2fx, D2H %.2fx faster\n",
           bw[H2D][PINNED][L] / bw[H2D][PAGEABLE][L], bw[D2H][PINNED][L] / bw[D2H][PAGEABLE][L]);
    printf("  device memory vs best host link (pinned H2D) : %.0fx  (%.0f vs %.1f GB/s)\n",
           d2d_gbps / bw[H2D][PINNED][L], d2d_gbps, bw[H2D][PINNED][L]);

    // ---- CSV -----------------------------------------------------------------
    if (csv_path) {
        FILE *f = fopen(csv_path, "w");
        if (!f) { fprintf(stderr, "cannot write %s\n", csv_path); return EXIT_FAILURE; }
        fprintf(f, "gpu,direction,mode,bytes,runs,median_ms,gb_per_s\n");
        for (int d = 0; d < NUM_DIRS; ++d)
            for (int m = 0; m < NUM_MODES; ++m) {
                if (!enabled[m]) continue;
                for (size_t si = 0; si < S; ++si)
                    fprintf(f, "\"%s\",%s,%s,%zu,%d,%.6f,%.4f\n", p.name,
                            d == H2D ? "H2D" : "D2H", MODE_NAME[m], sizes[si], reps_used[si],
                            ms[d][m][si], bw[d][m][si]);
            }
        fclose(f);
        printf("\nCSV written to %s\n", csv_path);
    }

    std::free(b.pageable);
    CUDA_CHECK(cudaFreeHost(b.pinned));
    if (b.mapped) CUDA_CHECK(cudaFreeHost(b.mapped));
    CUDA_CHECK(cudaFree(b.managed));
    CUDA_CHECK(cudaFree(b.device));
    return 0;
}
