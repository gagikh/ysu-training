// Day 6 example: cache operators, in four small steps
//
// Each step compares the default access with ONE cache operator. The kernels
// are shared; a step only chooses which load or store they use, so the two
// lines of a step differ in exactly one instruction (see the PTX/SASS names).
//
//   step 1  default load vs __ldg    ld.global vs ld.global.nc   scenario: reuse
//   step 2  default load vs __ldcg   ld.global vs ld.global.cg   scenario: reuse
//   step 3  default load vs __ldcs   ld.global vs ld.global.cs   scenario: pollution
//   step 4  default store vs __stcs  st.global vs st.global.cs   scenario: pollution
//
// Scenario "reuse": every block reads the same small table (64 KiB, fits in
// L1) many times. Data that is read again and again is what a cache is for.
//
// Scenario "pollution": a hot buffer (half of L2) is read again and again,
// and between two reads of it a big stream (4 x L2) is read or written once.
// L2 keeps roughly what was used last (LRU), which is the stream, so the hot
// buffer is pushed out. Only the hot read is timed: faster = more of it was
// still in L2. The first line is the best case, with no stream at all.
//
// Build:  ./compile.sh day06/cache_operators.cu      (login node, repository root)
// Run:    sbatch submit_rtx.sh cache_operators       all four steps
//         sbatch submit_rtx.sh cache_operators 3     only step 3
// SASS:   cuobjdump -sass cache_operators | grep -E "LDG|STG"

#include <cstdio>
#include <cstdlib>
#include "../common/cuda_check.h"
#include "../common/timer.h"

// ================================================================= loads
// The one line every step is about.

enum op_t { DEFAULT, LDG, LDCG, LDCS, STCS };

template <op_t OP>
__device__ __forceinline__ float load(const float *p)
{
    if (OP == LDG)  return __ldg(p);    // read-only path         ld.global.nc
    if (OP == LDCG) return __ldcg(p);   // L2 only, skip L1       ld.global.cg
    if (OP == LDCS) return __ldcs(p);   // streaming: evict first ld.global.cs
    return *p;                          // default                ld.global
}

template <op_t OP>
__device__ __forceinline__ void store(float *p, float v)
{
    if (OP == STCS) __stcs(p, v);       // streaming: evict first st.global.cs
    else            *p = v;             // default                st.global
}

// ================================================================= kernels
// Every read kernel adds up what it reads and writes the sum only if it is
// impossible (-1). Without that the compiler would delete the loads.

constexpr int TABLE  = 16 * 1024;   // floats: 64 KiB
constexpr int PASSES = 200;

// Reuse: every block reads the whole table PASSES times.
template <op_t OP>
__global__ void read_table(const float *table, float *sink)
{
    float acc = 0.0f;
    for (int p = 0; p < PASSES; ++p)
        for (int i = threadIdx.x; i < TABLE; i += blockDim.x)
            acc += load<OP>(&table[(i + p) & (TABLE - 1)]);   // shifted each pass
    if (acc == -1.0f) *sink = acc;
}

// Pollution: read or write n floats once, grid-stride.
template <op_t OP>
__global__ void read_buffer(const float *buf, size_t n, float *sink)
{
    float acc = 0.0f;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        acc += load<OP>(&buf[i]);
    if (acc == -1.0f) *sink = acc;
}

template <op_t OP>
__global__ void write_buffer(float *buf, size_t n)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        store<OP>(&buf[i], (float)i);
}

// ================================================================= shared setup

struct setup_t
{
    cudaDeviceProp prop;
    int    blocks;                   // 4 per SM
    float *table, *hot, *stream, *sink;
    size_t n_hot, n_stream;
};

static void print_line(const char *name, const kernel_timer_t &t, double bytes)
{
    printf("  %-30s %8.3f ms  %8.0f GB/s\n", name, t.get_avg(), t.gb_per_s(bytes));
}

// ================================================================= reuse steps

template <op_t OP>
static void time_table(const char *name, const setup_t &s)
{
    kernel_timer_t t;
    for (int i = 0; i < 10; ++i) {
        t.start();
        read_table<OP><<<s.blocks, 256>>>(s.table, s.sink);
        CUDA_CHECK_LAST_ERROR();
        t.stop();
    }
    print_line(name, t, double(s.blocks) * PASSES * TABLE * sizeof(float));
}

// Step 1. Predict first: on Volta and newer, ordinary loads are already cached
// in L1. Does __ldg still make a difference?
static void step1_ldg(const setup_t &s)
{
    printf("\nStep 1: default load vs __ldg (64 KiB table, read %d times per block)\n", PASSES);
    time_table<DEFAULT>("default", s);
    time_table<LDG>("__ldg", s);
}

// Step 2. __ldcg skips L1, so every read goes to L2. The ratio of the two
// lines is roughly the ratio of L1 to L2 bandwidth.
static void step2_ldcg(const setup_t &s)
{
    printf("\nStep 2: default load vs __ldcg (same table)\n");
    time_table<DEFAULT>("default", s);
    time_table<LDCG>("__ldcg", s);
}

// ================================================================= pollution steps

// Run `pollute` (untimed), then time one read of the hot buffer; 20 times.
template <class Pollute>
static void time_hot(const char *name, const setup_t &s, Pollute pollute)
{
    kernel_timer_t t;
    for (int i = 0; i < 20; ++i) {
        pollute();
        t.start();
        read_buffer<DEFAULT><<<s.blocks, 256>>>(s.hot, s.n_hot, s.sink);
        CUDA_CHECK_LAST_ERROR();
        t.stop();
    }
    print_line(name, t, s.n_hot * sizeof(float));
}

// Step 3. Is reading the stream with evict-first enough to keep the hot
// buffer in L2?
static void step3_ldcs(const setup_t &s)
{
    printf("\nStep 3: stream READ with default load vs __ldcs (hot read timed)\n");
    time_hot("hot only (best case)", s, [] {});
    time_hot("after stream, default load", s,
             [&] { read_buffer<DEFAULT><<<s.blocks, 256>>>(s.stream, s.n_stream, s.sink); });
    time_hot("after stream, __ldcs", s,
             [&] { read_buffer<LDCS><<<s.blocks, 256>>>(s.stream, s.n_stream, s.sink); });
}

// Step 4. The same for stores: a kernel's output is usually written once and
// not read back by that kernel.
static void step4_stcs(const setup_t &s)
{
    printf("\nStep 4: stream WRITE with default store vs __stcs (hot read timed)\n");
    time_hot("hot only (best case)", s, [] {});
    time_hot("after stream, default store", s,
             [&] { write_buffer<DEFAULT><<<s.blocks, 256>>>(s.stream, s.n_stream); });
    time_hot("after stream, __stcs", s,
             [&] { write_buffer<STCS><<<s.blocks, 256>>>(s.stream, s.n_stream); });
}

// ================================================================= main

int main(int argc, char **argv)
{
    const int only = argc > 1 ? atoi(argv[1]) : 0;   // 0 = all steps

    setup_t s;
    CUDA_CHECK(cudaGetDeviceProperties(&s.prop, 0));
    s.blocks   = 4 * s.prop.multiProcessorCount;
    s.n_hot    = s.prop.l2CacheSize / 2 / sizeof(float);          // half of L2
    s.n_stream = 4 * (size_t)s.prop.l2CacheSize / sizeof(float);  // 4 x L2

    CUDA_CHECK(cudaMalloc(&s.table,  TABLE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&s.hot,    s.n_hot * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&s.stream, s.n_stream * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&s.sink,   sizeof(float)));
    CUDA_CHECK(cudaMemset(s.table,  0, TABLE * sizeof(float)));
    CUDA_CHECK(cudaMemset(s.hot,    0, s.n_hot * sizeof(float)));
    CUDA_CHECK(cudaMemset(s.stream, 0, s.n_stream * sizeof(float)));

    printf("%s: %d SMs, L2 %.1f MiB, DRAM peak %.0f GB/s\n", s.prop.name, s.prop.multiProcessorCount,
           s.prop.l2CacheSize / 1048576.0, kernel_timer_t::peak_gb_per_s());
    printf("hot buffer %.1f MiB, stream %.1f MiB\n",
           s.n_hot * 4 / 1048576.0, s.n_stream * 4 / 1048576.0);

    if (only == 0 || only == 1) step1_ldg(s);
    if (only == 0 || only == 2) step2_ldcg(s);
    if (only == 0 || only == 3) step3_ldcs(s);
    if (only == 0 || only == 4) step4_stcs(s);

    CUDA_CHECK(cudaFree(s.table));
    CUDA_CHECK(cudaFree(s.hot));
    CUDA_CHECK(cudaFree(s.stream));
    CUDA_CHECK(cudaFree(s.sink));
    return 0;
}
