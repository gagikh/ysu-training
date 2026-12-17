// Day 7 example: warp reduction and scan with shuffles, then the mean of an image
//
// Part 1 runs ONE warp and records every step, so the program prints the same
// tables as the diagrams:
//   warp_reduce_down.svg  sum with __shfl_down_sync  -> total in lane 0
//   warp_reduce_xor.svg   sum with __shfl_xor_sync   -> total in every lane
//   warp_scan_up.svg      prefix sum with __shfl_up_sync, inclusive and exclusive
// Every lane starts with 1, so each printed value counts the lanes it covers.
// The same functions are then checked against the host on random input.
//
// Part 2 uses warp_sum_down to compute the mean brightness of an image:
//   each thread sums its pixels -> each warp sums its threads (shuffles)
//   -> each block sums its warps (shared memory) -> one atomicAdd per block.
//
// Build:  ./compile.sh day07/warp_reduce_scan.cu      (login node, repository root)
// Run:    sbatch submit_rtx.sh warp_reduce_scan data/camera.bmp

#include <cstdio>
#include <cstdlib>
#include "../common/cuda_check.h"
#include "../common/image_io.h"

constexpr unsigned FULL = 0xffffffffu;   // all 32 lanes take part

// ================================================================= the four building blocks

// Sum over the warp; the result is valid in lane 0 only.
template <typename T>
__device__ T warp_sum_down(T v)
{
    for (int d = 16; d > 0; d /= 2)
        v += __shfl_down_sync(FULL, v, d);          // lane i adds lane i + d
    return v;
}

// Sum over the warp; every lane gets the result.
template <typename T>
__device__ T warp_sum_xor(T v)
{
    for (int mask = 16; mask > 0; mask /= 2)
        v += __shfl_xor_sync(FULL, v, mask);        // lanes i and i ^ mask swap
    return v;
}

// Inclusive prefix sum: lane i gets v[0] + ... + v[i].
template <typename T>
__device__ T warp_scan_inclusive(T v)
{
    const int lane = threadIdx.x % 32;
    for (int d = 1; d < 32; d *= 2) {
        const T t = __shfl_up_sync(FULL, v, d);     // lane i reads lane i - d
        if (lane >= d) v += t;                      // lanes below d have nothing to add
    }
    return v;
}

// Exclusive prefix sum: lane i gets v[0] + ... + v[i - 1], lane 0 gets 0.
template <typename T>
__device__ T warp_scan_exclusive(T v)
{
    const T inc = warp_scan_inclusive(v);
    const T ex  = __shfl_up_sync(FULL, inc, 1);     // shift the inclusive result up by one
    return (threadIdx.x % 32 == 0) ? T(0) : ex;
}

// ================================================================= part 1: one warp, every step

// trace is [6][32]: row 0 is the input, rows 1..5 the value after each step.
// These are the same loops as above, written out so each step can be stored.
__global__ void trace_down(const int *in, int *trace)
{
    const int lane = threadIdx.x;
    int v = in[lane];
    trace[lane] = v;
    int row = 1;
    for (int d = 16; d > 0; d /= 2) {
        v += __shfl_down_sync(FULL, v, d);
        trace[row++ * 32 + lane] = v;
    }
}

__global__ void trace_xor(const int *in, int *trace)
{
    const int lane = threadIdx.x;
    int v = in[lane];
    trace[lane] = v;
    int row = 1;
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(FULL, v, mask);
        trace[row++ * 32 + lane] = v;
    }
}

// trace is [7][32]: input, 5 steps, then the exclusive result.
__global__ void trace_scan(const int *in, int *trace)
{
    const int lane = threadIdx.x;
    int v = in[lane];
    trace[lane] = v;
    int row = 1;
    for (int d = 1; d < 32; d *= 2) {
        const int t = __shfl_up_sync(FULL, v, d);
        if (lane >= d) v += t;
        trace[row++ * 32 + lane] = v;
    }
    const int ex = __shfl_up_sync(FULL, v, 1);
    trace[row * 32 + lane] = (lane == 0) ? 0 : ex;
}

// The building blocks themselves, for the check on random input.
__global__ void apply_all(const int *in, int *down, int *xr, int *inc, int *exc)
{
    const int lane = threadIdx.x;
    const int v = in[lane];
    down[lane] = warp_sum_down(v);
    xr[lane]   = warp_sum_xor(v);
    inc[lane]  = warp_scan_inclusive(v);
    exc[lane]  = warp_scan_exclusive(v);
}

// Print one row of 32 lanes. For shfl_down, lanes >= `valid` are not used
// any more and are printed as '.' (the dashed boxes in the diagram).
static void print_row(const char *label, const int *row, int valid = 32)
{
    printf("  %-12s", label);
    for (int i = 0; i < 32; ++i)
        if (i < valid) printf("%3d", row[i]);
        else           printf("  .");
    printf("\n");
}

static void print_lanes()
{
    printf("  %-12s", "lane");
    for (int i = 0; i < 32; ++i) printf("%3d", i);
    printf("\n");
}

static void part1()
{
    int h_in[32], h_trace[7 * 32];
    int *d_in, *d_trace;
    CUDA_CHECK(cudaMalloc(&d_in, sizeof h_in));
    CUDA_CHECK(cudaMalloc(&d_trace, sizeof h_trace));

    for (int i = 0; i < 32; ++i) h_in[i] = 1;
    CUDA_CHECK(cudaMemcpy(d_in, h_in, sizeof h_in, cudaMemcpyHostToDevice));
    char label[24];

    printf("\nSum with __shfl_down_sync (total collects in lane 0):\n");
    trace_down<<<1, 32>>>(d_in, d_trace);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaMemcpy(h_trace, d_trace, 6 * 32 * sizeof(int), cudaMemcpyDeviceToHost));
    print_lanes();
    print_row("v = 1", h_trace);
    for (int s = 1, d = 16; d > 0; ++s, d /= 2) {
        snprintf(label, sizeof label, "d = %d", d);
        print_row(label, h_trace + s * 32, d);      // only lanes 0..d-1 still matter
    }

    printf("\nSum with __shfl_xor_sync (every lane gets the total):\n");
    trace_xor<<<1, 32>>>(d_in, d_trace);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaMemcpy(h_trace, d_trace, 6 * 32 * sizeof(int), cudaMemcpyDeviceToHost));
    print_lanes();
    print_row("v = 1", h_trace);
    for (int s = 1, m = 16; m > 0; ++s, m /= 2) {
        snprintf(label, sizeof label, "mask = %d", m);
        print_row(label, h_trace + s * 32);
    }

    printf("\nPrefix sum with __shfl_up_sync:\n");
    trace_scan<<<1, 32>>>(d_in, d_trace);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaMemcpy(h_trace, d_trace, 7 * 32 * sizeof(int), cudaMemcpyDeviceToHost));
    print_lanes();
    print_row("v = 1", h_trace);
    for (int s = 1, d = 1; d < 32; ++s, d *= 2) {
        snprintf(label, sizeof label, "d = %d", d);
        print_row(label, h_trace + s * 32);
    }
    print_row("exclusive", h_trace + 6 * 32);

    // ---- the four functions on random input, checked on the host ----------
    int h_down[32], h_xor[32], h_inc[32], h_exc[32];
    int *d_down, *d_xor, *d_inc, *d_exc;
    CUDA_CHECK(cudaMalloc(&d_down, 128)); CUDA_CHECK(cudaMalloc(&d_xor, 128));
    CUDA_CHECK(cudaMalloc(&d_inc, 128));  CUDA_CHECK(cudaMalloc(&d_exc, 128));

    srand(7);
    for (int i = 0; i < 32; ++i) h_in[i] = rand() % 100;
    CUDA_CHECK(cudaMemcpy(d_in, h_in, sizeof h_in, cudaMemcpyHostToDevice));
    apply_all<<<1, 32>>>(d_in, d_down, d_xor, d_inc, d_exc);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaMemcpy(h_down, d_down, 128, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xor,  d_xor,  128, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_inc,  d_inc,  128, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_exc,  d_exc,  128, cudaMemcpyDeviceToHost));

    int total = 0, wrong = 0;
    for (int i = 0; i < 32; ++i) total += h_in[i];
    int run = 0;
    for (int i = 0; i < 32; ++i) {
        if (h_exc[i] != run) ++wrong;               // exclusive: before adding lane i
        run += h_in[i];
        if (h_inc[i] != run) ++wrong;               // inclusive: after adding lane i
        if (h_xor[i] != total) ++wrong;             // xor: total in every lane
    }
    if (h_down[0] != total) ++wrong;                // down: total in lane 0 only
    printf("\nRandom input, sum %d: warp_sum_down lane 0 = %d, warp_sum_xor = %d; "
           "scans checked: %s\n", total, h_down[0], h_xor[0], wrong ? "FAILED" : "OK");

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_trace));
    CUDA_CHECK(cudaFree(d_down)); CUDA_CHECK(cudaFree(d_xor));
    CUDA_CHECK(cudaFree(d_inc)); CUDA_CHECK(cudaFree(d_exc));
    if (wrong) exit(EXIT_FAILURE);
}

// ================================================================= part 2: mean of an image

// One block = 256 threads = 8 warps.
//   1. each thread sums the pixels it visits (grid-stride over all pixels)
//   2. each warp sums its 32 threads with warp_sum_down -> lane 0 has it
//   3. lane 0 of each warp writes its sum to shared memory
//   4. warp 0 sums the 8 warp sums, again with warp_sum_down
//   5. thread 0 adds the block's sum to the global total: one atomic per block
__global__ void image_sum(const unsigned char *img, size_t pitch, int width, int height,
                          unsigned long long *total)
{
    __shared__ unsigned int warp_sums[8];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    // 1. per thread. Each thread sees only a few hundred pixels, so an
    //    unsigned int cannot overflow here; the global total is 64-bit.
    unsigned int sum = 0;
    const size_t n = (size_t)width * height;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        const int y = (int)(i / width), x = (int)(i % width);
        sum += img[y * pitch + x];
    }

    // 2. per warp
    sum = warp_sum_down(sum);

    // 3. per block, through shared memory
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();

    // 4. the first warp reduces the 8 warp sums (lanes 8..31 contribute 0)
    if (warp == 0) {
        sum = (lane < (int)(blockDim.x / 32)) ? warp_sums[lane] : 0;
        sum = warp_sum_down(sum);
        // 5. one atomic per block instead of one per pixel
        if (lane == 0) atomicAdd(total, (unsigned long long)sum);
    }
}

static void part2(const char *path)
{
    const image_t h_img = load_bmp(path);
    device_image_t<unsigned char> d_img(h_img.width, h_img.height);
    d_img.upload(h_img);

    unsigned long long *d_total, h_total = 0;
    CUDA_CHECK(cudaMalloc(&d_total, sizeof h_total));
    CUDA_CHECK(cudaMemset(d_total, 0, sizeof h_total));

    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    const int blocks = 4 * p.multiProcessorCount;
    image_sum<<<blocks, 256>>>(d_img.ptr, d_img.pitch, h_img.width, h_img.height, d_total);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaMemcpy(&h_total, d_total, sizeof h_total, cudaMemcpyDeviceToHost));

    unsigned long long host_total = 0;
    for (unsigned char px : h_img.data) host_total += px;

    const double n = (double)h_img.width * h_img.height;
    printf("\nMean of %s (%d x %d):\n", path, h_img.width, h_img.height);
    printf("  GPU  sum %llu  mean %.4f\n", h_total, h_total / n);
    printf("  host sum %llu  mean %.4f  -> %s\n", host_total, host_total / n,
           h_total == host_total ? "OK" : "FAILED");

    CUDA_CHECK(cudaFree(d_total));
    if (h_total != host_total) exit(EXIT_FAILURE);
}

int main(int argc, char **argv)
{
    part1();
    part2(argc > 1 ? argv[1] : "data/camera.bmp");
    return 0;
}
