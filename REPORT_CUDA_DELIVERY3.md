# Delivery 3: Implementation with CUDA

Student: `rm21`

Course: High Performance Computing

GitHub repository: `https://github.com/<your-user>/<your-repository>`

## Introduction

This report describes the CUDA implementation of the image convolution program. The original program, `convolution.c`, reads a P3 PPM image, reads a convolution kernel from `kernel25x25_random2.txt`, applies the kernel independently to the red, green, and blue channels, and writes the resulting PPM image. This report only covers Delivery 3, the CUDA implementation.

All compilation and execution steps are submitted through `qsub`. The original images are used from their existing location and are not copied to the home directory.

## I. Main Decisions Taken to Parallelize the Problem

The main computational cost of the original serial program is the function `convolve2D`. For each output pixel, the function applies all values of the convolution kernel over a neighborhood of the input image. Since the result of one pixel does not depend on the result of another pixel, the problem is highly data parallel.

The CUDA implementation keeps the serial file reading, file writing, and partition management on the CPU. This was chosen because the input format is P3 PPM, which is text based. Parsing and writing text files is not the part of the program that benefits most from GPU execution. The GPU is used for the convolution itself, where most arithmetic work is concentrated.

The main parallelization strategy is to assign one CUDA thread to one output pixel. A two-dimensional CUDA grid is used, where the x dimension represents image columns and the y dimension represents image rows. Each thread computes the convolution for one pixel and writes the corresponding output value. The block dimensions are configurable from the command line, so different thread configurations can be tested without recompiling the program.

The CUDA kernel computes the three color channels, R, G and B, inside the same thread. I chose this design instead of launching three separate kernels because the same image coordinates and the same kernel window are needed for all channels. Computing the channels together reduces kernel launch overhead and keeps the implementation close to the structure of the original program.

The original partition and halo strategy was preserved. When the image is split into partitions, extra halo rows are read around each partition so that pixels near partition borders can still use neighboring rows during convolution. This is especially important for the 25 x 25 kernel, which requires 12 rows above and 12 rows below the current pixel. Processing by chunks also avoids allocating the full largest images on the GPU at once.

The CUDA runtime functions used are:

- `cudaMalloc`, to allocate device memory for the image chunks and convolution kernel.
- `cudaMemcpy`, to transfer image chunks and kernel coefficients between host and GPU memory.
- A `__global__` CUDA kernel, to execute the convolution in parallel.
- `cudaGetLastError` and `cudaDeviceSynchronize`, to detect kernel launch errors and wait for GPU completion before copying results back.

The final CUDA source code is `convolution_cuda.cu`. It keeps the same command-line interface as the serial version and adds two optional parameters for the CUDA block dimensions:

```bash
./cudaconvolution <image-file> <kernel-file> <result-file> <partitions> [blockX blockY]
```

## II. Scalability of the Program

The scalability study compares the serial execution time with the CUDA execution time for different image sizes and different CUDA block sizes. The kernel used in all experiments is `kernel25x25_random2.txt`, which has size 25 x 25. The CUDA block configurations tested are 8 x 8, 16 x 16, 32 x 8 and 32 x 16 threads per block.

Speedup and efficiency are computed as:

```text
Speedup = Tserial / Tcuda
Efficiency = Speedup / Number_of_GPU_devices
```

In this delivery one GPU is used, so the efficiency value is numerically equal to the speedup. I still report it because it is one of the requested metrics.

The experiments use five problem sizes: `im01.ppm` with 292 x 320 pixels, `im02.ppm` with 600 x 400 pixels, `im03.ppm` with 800 x 600 pixels, `im04.ppm` with 6000 x 4000 pixels, and `im05.ppm` with 12000 x 8000 pixels. The selected CUDA partition counts are 1, 1, 2, 8, and 16 respectively. The number of partitions was selected so that it divides the image height and keeps GPU memory usage reasonable for the largest images.

The following commands are used to compile and run the experiments:

```bash
qsub compile_serial.qsub
qsub compile_cuda.qsub
qsub validate_cuda_small.qsub
qsub run_cuda_experiments.qsub
```

The report should include the following figures after the execution times are collected from the queue output files:

Figure 1: execution time versus image size for the serial and CUDA implementations.

Figure 2: speedup versus image size.

Figure 3: efficiency versus image size.

Figure 4: CUDA convolution time for different block sizes on the largest image.

Use `results_template.csv` to enter the collected times and compute the speedup/efficiency values before producing the final PDF figures.

## III. Discussion of the Obtained Results

The expected behavior is that CUDA provides a limited improvement for small images and a clearer improvement for large images. For small images, the amount of computation may not be large enough to compensate for GPU overheads such as memory allocation, memory transfer, and kernel launch time. For larger images, many more pixels are processed, and the GPU can execute many threads in parallel.

The convolution kernel is 25 x 25, so each output pixel requires up to 625 multiplications and additions per channel. This makes the operation computationally expensive and suitable for GPU acceleration. Computing R, G and B in the same CUDA thread increases the amount of work per thread and avoids launching three separate kernels.

The choice of CUDA block size affects occupancy, scheduling overhead and memory access behavior. Small blocks such as 8 x 8 create more blocks and can increase scheduling overhead, while larger blocks such as 32 x 16 create more threads per block and may improve occupancy or reduce it depending on the GPU resources used by each thread. For this reason, several block configurations were tested instead of assuming that one fixed configuration is optimal.

The chunking strategy affects the results. More partitions reduce the amount of memory needed per GPU allocation, which is useful for very large images. However, partitions also introduce overhead because each chunk requires host-to-device copies, device-to-host copies, and a CUDA kernel launch. Also, halo rows cause some repeated computation at chunk boundaries. Therefore, the partition count is a compromise between memory usage and overhead.

Memory traffic is an important factor in the CUDA version. Each chunk must be copied to the GPU, processed, and copied back to the CPU before it is written to disk. The output format is text PPM, so the final writing time can also be significant. For this reason, the report separates reading time, convolution time, writing time, and total time.

Compared with the Hybrid practice, the CUDA version uses a different parallelization model. In the Hybrid version, parallelism is distributed between MPI processes and OpenMP threads, and synchronization or communication is needed between distributed partitions. In the CUDA version, the parallelism happens inside the GPU for each chunk. The CPU-GPU memory transfers replace the distributed-memory communication costs. The CUDA version should perform best when the image is large enough to keep the GPU busy and when the transfer overhead is small compared with the convolution work.

## IV. Conclusions

This delivery implements the image convolution program with CUDA. The main decision was to preserve the original CPU-based PPM input/output and partition logic while moving the convolution loops to the GPU. The problem maps naturally to CUDA because each output pixel can be computed independently. The expected result is that CUDA gives the greatest benefit for large images, while small images are more affected by memory transfer and launch overhead. The final performance conclusions should be completed after collecting the execution times from the GPU server queue output.

## Source Code Reference

The source code must be submitted through GitHub.

Repository: `https://github.com/<your-user>/<your-repository>`

Main CUDA file: `convolution_cuda.cu`
