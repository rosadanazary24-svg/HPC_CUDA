# Delivery 3: CUDA Convolution

This delivery contains a CUDA version of the provided serial PPM convolution program.

Files:

- `convolution_cuda.cu`: CUDA implementation.
- `compile_cuda.qsub`: compiles the CUDA program through `qsub`.
- `run_cuda.qsub`: runs the CUDA program through `qsub`.
- `run_serial_experiments.qsub`: runs all serial comparison cases through `qsub`.
- `run_cuda_experiments.qsub`: runs all CUDA cases through `qsub`.
- `extract_qsub_results.py`: extracts timings from queue output files into `results.csv`.
- `make_figures.py`: creates execution-time, speedup, and efficiency figures.

The CUDA executable keeps the same interface as the serial code:

```bash
./cudaconvolution <image-file> <kernel-file> <result-file> <partitions> [blockX blockY]
```

## Compile on the GPU Server

Do not compile/run directly on the front-end node. Submit the compile job:

```bash
qsub compile_cuda.qsub
```

If the GPU server needs a specific architecture, pass it through `NVCC_FLAGS`:

```bash
qsub -v NVCC_FLAGS="-O3 -arch=sm_70" compile_cuda.qsub
```

## Run on the GPU Server

Submit a CUDA run job with the image path, kernel path, output path, and partition count:

```bash
qsub -v IMAGE=images/im01.ppm,KERNEL=kernel25x25_random2.txt,OUTPUT=result_cuda_im01.ppm,PARTITIONS=1 run_cuda.qsub
```

To test a specific CUDA thread-block configuration:

```bash
qsub -v IMAGE=images/im01.ppm,KERNEL=kernel25x25_random2.txt,OUTPUT=result_cuda_im01_b32x8.ppm,PARTITIONS=1,BLOCK_X=32,BLOCK_Y=8 run_cuda.qsub
```

Larger examples:

```bash
qsub -v IMAGE=images/im04.ppm,KERNEL=kernel25x25_random2.txt,OUTPUT=result_cuda_im04.ppm,PARTITIONS=8 run_cuda.qsub
qsub -v IMAGE=images/im05.ppm,KERNEL=kernel25x25_random2.txt,OUTPUT=result_cuda_im05.ppm,PARTITIONS=16 run_cuda.qsub
```

The scripts use the image files in place. They do not copy the original images to `$HOME`.

Choose `PARTITIONS` so it divides the image height. For the provided images:

- `im01.ppm`: height `320`
- `im02.ppm`: height `400`
- `im03.ppm`: height `600`
- `im04.ppm`: height `4000`
- `im05.ppm`: height `8000`

The program prints the same timing categories as the serial code, with the convolution line reporting CUDA time.

## Full Timing Workflow

Submit all execution through the queue:

```bash
qsub compile_serial.qsub
qsub compile_cuda.qsub
qsub validate_cuda_small.qsub
qsub run_serial_experiments.qsub
qsub run_cuda_experiments.qsub
```

If the original images are in a cluster resources directory, do not copy them. Point the scripts to that directory:

```bash
qsub -v IMAGE_DIR=/path/to/resources run_serial_experiments.qsub
qsub -v IMAGE_DIR=/path/to/resources run_cuda_experiments.qsub
```

After the queue jobs finish, extract timings and generate figures:

```bash
python3 extract_qsub_results.py *.o*
python3 make_figures.py
```

The figures are written to:

- `figures/execution_time.png`
- `figures/speedup.png`
- `figures/efficiency.png`
- `figures/block_size_comparison.png`

Use these figures in the final PDF report instead of result tables.
