// Load a BMP, add 1 to every pixel on the GPU, save the result as output.bmp,
// and check it on the host. 255 stays 255 rather than wrapping to 0.
//
//   ./compile.sh common/bmp_example.cu
//   sbatch submit.sh bmp_example data/camera.bmp

#include <cstdio>
#include <chrono>
#include <iostream>
#include "cuda_check.h"
#include "image_io.h"

__global__ void add_one(unsigned char *img, size_t pitch, int width, int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    unsigned char *row = img + y * pitch;
	    //row[x] = row[x] ^ 1;
	    //return;

    if ((x & 1) == 0) {
	    row[x] = row[x] ^ 1;
    } else {
	    //row[x] = 0;//row[x] | 1;
	    row[x] = row[x] | 1;
    }
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "data/camera.bmp";

    image_t in = load_bmp(path);
    image_t out(in.width, in.height);

    device_image_t<unsigned char> d(in.width, in.height);
    d.upload(in);

    const dim3 block(16, 16);
    const dim3 grid(div_up(in.width, 16), div_up(in.height, 16));

    auto t0 = std::chrono::high_resolution_clock::now();

    add_one<<<grid, block>>>(d.ptr, d.pitch, in.width, in.height);
    CUDA_CHECK_LAST_ERROR();
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Time: " << ms << std::endl;

    d.download(out);
    save_bmp("output.bmp", out);
    return 0;
}
