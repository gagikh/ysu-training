// Day 5 example: image (matrix) transpose through shared memory
//
// out[x][y] = in[y][x]. Nothing is computed; every byte is read once and
// written once. That makes transpose the cleanest test of memory access
// patterns there is, and the reason it is the standard shared-memory example
// (TASKS.md, task 56).
//
// Five kernels, same data, same number of bytes moved. Every one runs
// 32 x 32 blocks with one thread per pixel, so the launch shape is identical
// and only the memory access pattern differs:
//
//   copy              out[y][x] = in[y][x]   reference: what moving the bytes costs
//   naive transpose   reads rows, writes columns -- the writes are not coalesced
//   shared plain      reads rows into a 32 x 32 tile, writes rows out of the tile's
//                     columns; both global accesses coalesced, but reading a column
//                     of the tile is a 32-way bank conflict
//   shared padded     tile[32][33]: one extra word per row, no bank conflict
//   shared swizzled   tile[32][32] with XOR-permuted columns, no bank conflict and
//                     no wasted shared memory
//
// Build:  ./compile.sh day05/transpose.cu      (login node, repository root)
// Run:    sbatch submit_rtx.sh transpose data/chelsea.bmp
//         Writes day05_transpose.bmp (the image transposed: width and height
//         swap) and checks every kernel against a transpose done on the host.
//
// The image is only 451 x 300, which a GPU transposes in a few microseconds:
// too short to time anything except launch overhead. So the timings are taken
// on a large matrix made by repeating the image (at least 8192 pixels each
// way, 64 MiB); the small image is used for the picture and the check.

#include <cstdio>
#include "../common/cuda_check.h"
#include "../common/timer.h"
#include "../common/image_io.h"
#include "../common/device_info.h"

#define TILE 32   // tile = block = 32 x 32: one thread per pixel, one warp per tile row

// ---------------------------------------------------------------- reference
// The speed limit for this job: same grid, same block, same bytes as every
// transpose, but reads AND writes both run along rows. Each transpose is
// reported as a percentage of this kernel, not of the spec-sheet peak.
__global__ void copy_kernel(const unsigned char *in, size_t in_pitch,
                            unsigned char *out, size_t out_pitch, int width, int height)
{
    const int x = blockIdx.x * TILE + threadIdx.x;
    const int y = blockIdx.y * TILE + threadIdx.y;
    if (x < width && y < height)
        out[y * out_pitch + x] = in[y * in_pitch + x];
}

// ---------------------------------------------------------------- naive
// A warp is 32 consecutive threadIdx.x, i.e. 32 consecutive x. Reading
// in[y][x] they touch 32 neighbouring bytes of one row: one memory
// transaction. Writing out[x][y] they touch the same column of 32 different
// rows, out_pitch bytes apart: 32 separate transactions for 32 bytes.
__global__ void transpose_naive(const unsigned char *in, size_t in_pitch,
                                unsigned char *out, size_t out_pitch, int width, int height)
{
    const int x = blockIdx.x * TILE + threadIdx.x;
    const int y = blockIdx.y * TILE + threadIdx.y;
    if (x < width && y < height)
        out[x * out_pitch + y] = in[y * in_pitch + x];
}

// ---------------------------------------------------------------- shared
// All three shared-memory versions have the same two phases:
//
// Phase 1: the block reads a 32 x 32 tile of the input, row by row
//          (coalesced), into shared memory.
// Phase 2: after the barrier, the block writes that tile to the mirrored
//          position in the output, row by row (coalesced), taking each output
//          row from a *column* of the tile.
//
// They differ only in where element (row, col) of the tile is stored.
//
// Pixels are bytes, but the tile holds them as 32-bit words. That keeps the
// bank picture from the README exact: one element = one word = one bank.
// (Four uchar per word would change the arithmetic -- see exercise 3 below.)
//
// Phase 2, warp = 32 lanes with threadIdx.x = t = 0..31, reads column ty:
//
//   plain     tile[32][32], element (r, c) at word 32*r + c
//             lane t reads word 32*t + ty  ->  bank ty for every lane: 32-way conflict
//   padded    tile[32][33], element (r, c) at word 33*r + c
//             lane t reads word 33*t + ty  ->  bank (t + ty) mod 32: all different
//   swizzled  tile[32][32], element (r, c) at word 32*r + (c ^ r)
//             lane t reads word 32*t + (ty ^ t)  ->  bank ty ^ t: all different
//
// Phase 1 is conflict-free in all three: the warp writes one row, and within
// a row both "c" and "c ^ r" (fixed r) take 32 different values.

__device__ __forceinline__ int plain_col(int /*row*/, int col)   { return col; }
__device__ __forceinline__ int swizzled_col(int row, int col)    { return col ^ row; }

// PAD:     extra words per tile row (0 or 1)
// SWIZZLE: store column c of row r at column c ^ r
template <int PAD, bool SWIZZLE>
__global__ void transpose_shared(const unsigned char *in, size_t in_pitch,
                                 unsigned char *out, size_t out_pitch, int width, int height)
{
    __shared__ unsigned int tile[TILE][TILE + PAD];

    const int tx = threadIdx.x, ty = threadIdx.y;

    // Phase 1: input tile (blockIdx.x, blockIdx.y) -> tile row ty, column tx
    int x = blockIdx.x * TILE + tx;
    int y = blockIdx.y * TILE + ty;
    if (x < width && y < height)
        tile[ty][SWIZZLE ? swizzled_col(ty, tx) : plain_col(ty, tx)] = in[y * in_pitch + x];

    // Every thread reads below what *another* thread loaded above. Without
    // the barrier that load may not have happened yet. Note it sits outside
    // the if: every thread of the block must reach it.
    __syncthreads();

    // Phase 2: tile row tx, column ty -> output tile (blockIdx.y, blockIdx.x).
    // The output is height wide and width high.
    x = blockIdx.y * TILE + tx;
    y = blockIdx.x * TILE + ty;
    if (x < height && y < width)
        out[y * out_pitch + x] =
            (unsigned char)tile[tx][SWIZZLE ? swizzled_col(tx, ty) : plain_col(tx, ty)];
}

// ---------------------------------------------------------------- host side

static image_t transpose_on_host(const image_t &in)
{
    image_t out(in.height, in.width);
    for (int y = 0; y < in.height; ++y)
        for (int x = 0; x < in.width; ++x)
            out.data[size_t(x) * out.width + y] = in.data[size_t(y) * in.width + x];
    return out;
}

// The image repeated until it is at least `min_side` pixels in both
// directions: a big matrix with real content, for timing.
static image_t repeat_image(const image_t &in, int min_side)
{
    const int rx = div_up(min_side, in.width), ry = div_up(min_side, in.height);
    image_t out(in.width * rx, in.height * ry);
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x)
            out.data[size_t(y) * out.width + x] =
                in.data[size_t(y % in.height) * in.width + (x % in.width)];
    return out;
}

static size_t count_wrong(const image_t &a, const image_t &b)
{
    if (a.width != b.width || a.height != b.height) return a.data.size();
    size_t wrong = 0;
    for (size_t i = 0; i < a.data.size(); ++i) wrong += (a.data[i] != b.data[i]);
    return wrong;
}

typedef void (*kernel_t)(const unsigned char *, size_t, unsigned char *, size_t, int, int);

struct variant_t
{
    const char *name;
    kernel_t    kernel;
    bool        transposes;   // false for the copy reference
};

static const variant_t VARIANTS[] = {
    { "copy (reference)",     copy_kernel,         false },
    { "naive transpose",      transpose_naive,     true  },
    { "shared plain",         transpose_shared<0, false>, true },
    { "shared padded",        transpose_shared<1, false>, true },
    { "shared swizzled",      transpose_shared<0, true>,  true },
};

static void launch(const variant_t &v, const device_image_t<unsigned char> &in,
                   device_image_t<unsigned char> &out_same, device_image_t<unsigned char> &out_swapped)
{
    const dim3 block(TILE, TILE);
    const dim3 grid(div_up(in.width, TILE), div_up(in.height, TILE));
    device_image_t<unsigned char> &out = v.transposes ? out_swapped : out_same;
    v.kernel<<<grid, block>>>(in.ptr, in.pitch, out.ptr, out.pitch, in.width, in.height);
    CUDA_CHECK_LAST_ERROR();
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "data/chelsea.bmp";
    printf("%s", report_device_capabilities().c_str());

    // ---- 1. the real image: correctness and the picture -------------------
    const image_t h_in = load_bmp(path);
    const image_t h_expected = transpose_on_host(h_in);
    printf("\n%s: %d x %d -> transposed %d x %d\n", path, h_in.width, h_in.height,
           h_expected.width, h_expected.height);

    {
        device_image_t<unsigned char> d_in(h_in.width, h_in.height);
        device_image_t<unsigned char> d_same(h_in.width, h_in.height);      // copy output
        device_image_t<unsigned char> d_swapped(h_in.height, h_in.width);   // transpose output
        d_in.upload(h_in);

        for (const variant_t &v : VARIANTS) {
            CUDA_CHECK(cudaMemset2D(d_same.ptr, d_same.pitch, 0, d_same.width, d_same.height));
            CUDA_CHECK(cudaMemset2D(d_swapped.ptr, d_swapped.pitch, 0, d_swapped.width, d_swapped.height));
            launch(v, d_in, d_same, d_swapped);
            CUDA_CHECK(cudaDeviceSynchronize());

            image_t h_out = v.transposes ? image_t(h_in.height, h_in.width) : image_t(h_in.width, h_in.height);
            (v.transposes ? d_swapped : d_same).download(h_out);
            const size_t wrong = count_wrong(h_out, v.transposes ? h_expected : h_in);
            printf("  %-22s %s (%zu pixels wrong)\n", v.name, wrong ? "FAILED" : "OK", wrong);
            if (wrong) return 1;

            if (v.kernel == transpose_shared<0, true>) save_bmp("day05_transpose.bmp", h_out);
        }
        printf("  saved day05_transpose.bmp\n");
    }

    // ---- 2. a large matrix: timing -----------------------------------------
    const image_t h_big = repeat_image(h_in, 8192);
    printf("\nTiming on the image repeated to %d x %d (%.0f MiB), average of 50 runs:\n",
           h_big.width, h_big.height, h_big.data.size() / 1048576.0);

    device_image_t<unsigned char> d_in(h_big.width, h_big.height);
    device_image_t<unsigned char> d_same(h_big.width, h_big.height);
    device_image_t<unsigned char> d_swapped(h_big.height, h_big.width);
    d_in.upload(h_big);

    // Every variant reads each pixel once and writes it once.
    const double bytes = 2.0 * d_in.useful_bytes();
    kernel_timer_t t;
    double copy_gbps = 0.0;

    for (const variant_t &v : VARIANTS) {
        launch(v, d_in, d_same, d_swapped);   // warm-up
        CUDA_CHECK(cudaDeviceSynchronize());

        t.reset();
        for (int i = 0; i < 50; ++i) {
            t.start();
            launch(v, d_in, d_same, d_swapped);
            t.stop();
        }
        t.report_bandwidth(v.name, bytes);
        if (!v.transposes) copy_gbps = t.gb_per_s(bytes);
        else printf("%-24s = %.0f%% of copy\n", "", 100.0 * t.gb_per_s(bytes) / copy_gbps);
    }

    // Big result checked too: a bug that only shows at tile edges of a large
    // matrix would otherwise go unnoticed.
    image_t h_big_out(h_big.height, h_big.width);
    d_swapped.download(h_big_out);
    const size_t wrong = count_wrong(h_big_out, transpose_on_host(h_big));
    printf("\nlarge matrix, swizzled kernel: %s (%zu pixels wrong)\n", wrong ? "FAILED" : "OK", wrong);

    // Exercises
    //
    // 1. Before running: rank the five lines by bandwidth. Which ones should
    //    be close to copy, and should padded or swizzled be faster? Then check
    //    the bank conflicts with Nsight Compute:
    //      ncu --kernel-name regex:transpose_shared --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum ./transpose
    //    Plain should report conflicts, padded and swizzled none.
    //
    // 2. The naive kernel is slow because of its writes. Rewrite it to read
    //    columns and write rows instead. Is it faster, slower, or the same?
    //    Why? (Hint: the L1/L2 caches treat strided reads and strided writes
    //    differently.)
    //
    // 3. Change the tile to `unsigned char tile[TILE][TILE + PAD]`. Four
    //    pixels now share one 32-bit word. Work out, with the bank rule from
    //    the README, how many ways the column read conflicts for PAD = 0, and
    //    which PAD removes the conflict. Then measure.
    //
    // 4. Swizzling only works because TILE is a power of two: c ^ r must stay
    //    inside 0..TILE-1. Show what goes wrong with c ^ r for a 24 x 24 tile.
    //    Padding has no such limit. What does swizzling give in exchange?
    //    (Hint: count the bytes of shared memory, and think of float4 loads,
    //    which need every row to start on a 16-byte boundary.)
    //
    // 5. Rotation by 90 degrees is a transpose followed by flipping each row.
    //    Change phase 2 of the swizzled kernel so it writes the image rotated
    //    clockwise instead of transposed. Only the output index should change.
    return wrong ? 1 : 0;
}
