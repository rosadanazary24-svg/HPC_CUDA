//
//  convolution_cuda.cu
//
//  CUDA implementation for the P3 PPM convolution assignment.
//
//  Main parallelization decisions:
//  - The serial code spends most of its time in convolve2D, where each output
//    pixel is computed independently. This independence is the natural CUDA
//    parallelization unit, so the CUDA kernel assigns one thread to one output
//    pixel.
//  - The host keeps the original file I/O and partition/halo logic. The images
//    are P3 text PPM files, so reading and writing them is branchy text parsing
//    work that is not useful to move to the GPU for this delivery.
//  - Each CUDA thread computes R, G and B for the same pixel. This avoids
//    launching three separate kernels and re-reading the same kernel window for
//    each color channel.
//  - The CUDA block size is configurable from the command line. This makes it
//    possible to test different thread/grid configurations as required by the
//    assignment, for example 8x8, 16x16, 32x8 and 32x16 threads per block.
//  - The program processes one chunk at a time. Large input images are not
//    copied completely to GPU memory, and halo rows preserve correctness at
//    partition boundaries.
//
//  CUDA library/runtime functions used:
//  - cudaMalloc reserves device memory for image chunks and kernel values.
//  - cudaMemcpy transfers chunks and convolution coefficients between host and
//    device memory.
//  - A CUDA __global__ kernel performs the parallel convolution.
//  - cudaGetLastError and cudaDeviceSynchronize check and wait for kernel
//    completion before copying results back to the CPU.
//

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/time.h>
#include <cuda_runtime.h>

struct imagenppm{
    int altura;
    int ancho;
    char *comentario;
    int maxcolor;
    int P;
    int *R;
    int *G;
    int *B;
};
typedef struct imagenppm* ImagenData;

struct structkernel{
    int kernelX;
    int kernelY;
    float *vkern;
};
typedef struct structkernel* kernelData;

#define CUDA_CHECK(call) do {                                                     \
    cudaError_t err__ = (call);                                                   \
    if (err__ != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
                cudaGetErrorString(err__));                                       \
        return -1;                                                                \
    }                                                                             \
} while (0)

static double now_seconds(void)
{
    struct timeval tim;
    gettimeofday(&tim, NULL);
    return tim.tv_sec + (tim.tv_usec / 1000000.0);
}

ImagenData initimage(char* nombre, FILE **fp, int partitions, int halo);
ImagenData duplicateImageData(ImagenData src, int partitions, int halo);
int readImage(ImagenData Img, FILE **fp, int dim, int halosize, long int *position);
int duplicateImageChunk(ImagenData src, ImagenData dst, int dim);
kernelData leerKernel(char* nombre);
int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position);
int savingChunk(ImagenData img, FILE **fp, int dim, int offset);
int convolve2D_cuda(int* inR, int* inG, int* inB, int* outR, int* outG, int* outB,
                    int sizeX, int sizeY, float* kernel, int ksizeX, int ksizeY,
                    int blockX, int blockY);
void freeImagestructure(ImagenData *src);

ImagenData initimage(char* nombre, FILE **fp, int partitions, int halo)
{
    char c;
    char comentario[300];
    int i = 0, chunk = 0;
    ImagenData img = NULL;

    if ((*fp = fopen(nombre, "r")) == NULL) {
        perror("Error");
    }
    else {
        img = (ImagenData) malloc(sizeof(struct imagenppm));
        if (!img) return NULL;

        fscanf(*fp, "%c%d ", &c, &(img->P));

        while ((c = fgetc(*fp)) != '\n' && i < 299) {
            comentario[i] = c;
            i++;
        }
        comentario[i] = '\0';
        img->comentario = (char *)calloc(strlen(comentario) + 1, sizeof(char));
        if (!img->comentario) return NULL;
        strcpy(img->comentario, comentario);

        fscanf(*fp, "%d %d %d", &img->ancho, &img->altura, &img->maxcolor);
        chunk = img->ancho * img->altura / partitions;
        chunk = chunk + img->ancho * halo;
        if ((img->R = (int *)calloc(chunk, sizeof(int))) == NULL) return NULL;
        if ((img->G = (int *)calloc(chunk, sizeof(int))) == NULL) return NULL;
        if ((img->B = (int *)calloc(chunk, sizeof(int))) == NULL) return NULL;
    }
    return img;
}

ImagenData duplicateImageData(ImagenData src, int partitions, int halo)
{
    int chunk = 0;
    ImagenData dst = (ImagenData) malloc(sizeof(struct imagenppm));
    if (!dst) return NULL;

    dst->P = src->P;
    dst->comentario = (char *)calloc(strlen(src->comentario) + 1, sizeof(char));
    if (!dst->comentario) return NULL;
    strcpy(dst->comentario, src->comentario);
    dst->ancho = src->ancho;
    dst->altura = src->altura;
    dst->maxcolor = src->maxcolor;
    chunk = dst->ancho * dst->altura / partitions;
    chunk = chunk + src->ancho * halo;
    if ((dst->R = (int *)calloc(chunk, sizeof(int))) == NULL) return NULL;
    if ((dst->G = (int *)calloc(chunk, sizeof(int))) == NULL) return NULL;
    if ((dst->B = (int *)calloc(chunk, sizeof(int))) == NULL) return NULL;
    return dst;
}

int readImage(ImagenData img, FILE **fp, int dim, int halosize, long *position)
{
    int i = 0, haloposition = 0;
    if (fseek(*fp, *position, SEEK_SET))
        perror("Error");
    haloposition = dim - (img->ancho * halosize * 2);
    for (i = 0; i < dim; i++) {
        if (halosize != 0 && i == haloposition) *position = ftell(*fp);
        fscanf(*fp, "%d %d %d ", &img->R[i], &img->G[i], &img->B[i]);
    }
    return 0;
}

int duplicateImageChunk(ImagenData src, ImagenData dst, int dim)
{
    int i = 0;
    for (i = 0; i < dim; i++) {
        dst->R[i] = src->R[i];
        dst->G[i] = src->G[i];
        dst->B[i] = src->B[i];
    }
    return 0;
}

kernelData leerKernel(char* nombre)
{
    FILE *fp;
    int i = 0;
    kernelData kern = NULL;

    fp = fopen(nombre, "r");
    if (!fp) {
        perror("Error");
    }
    else {
        kern = (kernelData) malloc(sizeof(struct structkernel));
        if (!kern) return NULL;

        fscanf(fp, "%d,%d,", &kern->kernelX, &kern->kernelY);
        kern->vkern = (float *)malloc(kern->kernelX * kern->kernelY * sizeof(float));
        if (!kern->vkern) return NULL;

        for (i = 0; i < (kern->kernelX * kern->kernelY) - 1; i++) {
            fscanf(fp, "%f,", &kern->vkern[i]);
        }
        fscanf(fp, "%f", &kern->vkern[i]);
        fclose(fp);
    }
    return kern;
}

int initfilestore(ImagenData img, FILE **fp, char* nombre, long *position)
{
    if ((*fp = fopen(nombre, "w")) == NULL) {
        perror("Error");
        return -1;
    }
    fprintf(*fp, "P%d\n%s\n%d %d\n%d\n", img->P, img->comentario,
            img->ancho, img->altura, img->maxcolor);
    *position = ftell(*fp);
    return 0;
}

int savingChunk(ImagenData img, FILE **fp, int dim, int offset)
{
    int i;
    for (i = offset; i < dim + offset; i++) {
        fprintf(*fp, "%d %d %d ", img->R[i], img->G[i], img->B[i]);
    }
    return 0;
}

void freeImagestructure(ImagenData *src)
{
    if (!src || !*src) return;
    free((*src)->comentario);
    free((*src)->R);
    free((*src)->G);
    free((*src)->B);
    free(*src);
}

__global__ void convolve2D_rgb_kernel(const int *inR, const int *inG, const int *inB,
                                      int *outR, int *outG, int *outB,
                                      int dataSizeX, int dataSizeY,
                                      const float *kernel,
                                      int kernelSizeX, int kernelSizeY)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;

    if (j >= dataSizeX || i >= dataSizeY) return;

    int kCenterX = kernelSizeX / 2;
    int kCenterY = kernelSizeY / 2;
    float sumR = 0.0f;
    float sumG = 0.0f;
    float sumB = 0.0f;

    for (int m = 0; m < kernelSizeY; ++m) {
        int y = i + kCenterY - m;
        if (y < 0 || y >= dataSizeY) continue;

        for (int n = 0; n < kernelSizeX; ++n) {
            int x = j + kCenterX - n;
            if (x < 0 || x >= dataSizeX) continue;

            int imageIdx = y * dataSizeX + x;
            float kval = kernel[m * kernelSizeX + n];
            sumR += inR[imageIdx] * kval;
            sumG += inG[imageIdx] * kval;
            sumB += inB[imageIdx] * kval;
        }
    }

    int outIdx = i * dataSizeX + j;
    outR[outIdx] = (sumR >= 0.0f) ? (int)(sumR + 0.5f) : (int)(sumR - 0.5f);
    outG[outIdx] = (sumG >= 0.0f) ? (int)(sumG + 0.5f) : (int)(sumG - 0.5f);
    outB[outIdx] = (sumB >= 0.0f) ? (int)(sumB + 0.5f) : (int)(sumB - 0.5f);
}

int convolve2D_cuda(int* inR, int* inG, int* inB, int* outR, int* outG, int* outB,
                    int dataSizeX, int dataSizeY, float* kernel,
                    int kernelSizeX, int kernelSizeY, int blockX, int blockY)
{
    if (!inR || !inG || !inB || !outR || !outG || !outB || !kernel) return -1;
    if (dataSizeX <= 0 || dataSizeY <= 0 || kernelSizeX <= 0 || kernelSizeY <= 0) return -1;
    if (blockX <= 0 || blockY <= 0 || blockX * blockY > 1024) return -1;

    int pixels = dataSizeX * dataSizeY;
    size_t imageBytes = (size_t)pixels * sizeof(int);
    size_t kernelBytes = (size_t)kernelSizeX * kernelSizeY * sizeof(float);
    int *d_inR = NULL, *d_inG = NULL, *d_inB = NULL;
    int *d_outR = NULL, *d_outG = NULL, *d_outB = NULL;
    float *d_kernel = NULL;

    CUDA_CHECK(cudaMalloc((void **)&d_inR, imageBytes));
    CUDA_CHECK(cudaMalloc((void **)&d_inG, imageBytes));
    CUDA_CHECK(cudaMalloc((void **)&d_inB, imageBytes));
    CUDA_CHECK(cudaMalloc((void **)&d_outR, imageBytes));
    CUDA_CHECK(cudaMalloc((void **)&d_outG, imageBytes));
    CUDA_CHECK(cudaMalloc((void **)&d_outB, imageBytes));
    CUDA_CHECK(cudaMalloc((void **)&d_kernel, kernelBytes));

    CUDA_CHECK(cudaMemcpy(d_inR, inR, imageBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inG, inG, imageBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inB, inB, imageBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kernel, kernel, kernelBytes, cudaMemcpyHostToDevice));

    dim3 block(blockX, blockY);
    dim3 grid((dataSizeX + block.x - 1) / block.x,
              (dataSizeY + block.y - 1) / block.y);
    convolve2D_rgb_kernel<<<grid, block>>>(d_inR, d_inG, d_inB,
                                           d_outR, d_outG, d_outB,
                                           dataSizeX, dataSizeY,
                                           d_kernel, kernelSizeX, kernelSizeY);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(outR, d_outR, imageBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(outG, d_outG, imageBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(outB, d_outB, imageBytes, cudaMemcpyDeviceToHost));

    cudaFree(d_inR);
    cudaFree(d_inG);
    cudaFree(d_inB);
    cudaFree(d_outR);
    cudaFree(d_outG);
    cudaFree(d_outB);
    cudaFree(d_kernel);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 5 && argc != 7) {
        printf("Usage: %s <image-file> <kernel-file> <result-file> <partitions> [blockX blockY]\n", argv[0]);
        printf("\n\nError, Missing parameters:\n");
        printf("format: ./cudaconvolution image_file kernel_file result_file partitions [blockX blockY]\n");
        printf("- image_file : source image path (*.ppm)\n");
        printf("- kernel_file: kernel path (text file with 1D kernel matrix)\n");
        printf("- result_file: result image path (*.ppm)\n");
        printf("- partitions : Image partitions\n");
        printf("- blockX     : CUDA threads per block in X dimension. Optional, default 16\n");
        printf("- blockY     : CUDA threads per block in Y dimension. Optional, default 16\n\n");
        return -1;
    }

    int imagesize, partitions, partsize, chunksize, halo, halosize;
    int blockX = 16, blockY = 16;
    long position = 0;
    double start, tstart = 0, tend = 0, tread = 0, tcopy = 0;
    double tconv = 0, tstore = 0, treadk = 0;
    FILE *fpsrc = NULL, *fpdst = NULL;
    ImagenData source = NULL, output = NULL;

    partitions = atoi(argv[4]);
    if (partitions <= 0) {
        fprintf(stderr, "Error: partitions must be greater than zero.\n");
        return -1;
    }
    if (argc == 7) {
        blockX = atoi(argv[5]);
        blockY = atoi(argv[6]);
    }
    if (blockX <= 0 || blockY <= 0 || blockX * blockY > 1024) {
        fprintf(stderr, "Error: invalid CUDA block size %dx%d. Product must be between 1 and 1024.\n",
                blockX, blockY);
        return -1;
    }

    start = now_seconds();
    tstart = start;
    kernelData kern = NULL;
    if ((kern = leerKernel(argv[2])) == NULL) {
        return -1;
    }
    if (partitions == 1) halo = 0;
    else halo = (kern->kernelY / 2) * 2;
    treadk += now_seconds() - start;

    start = now_seconds();
    if ((source = initimage(argv[1], &fpsrc, partitions, halo)) == NULL) {
        return -1;
    }
    tread += now_seconds() - start;

    if ((source->altura % partitions) != 0) {
        fprintf(stderr, "Error: image height (%d) must be divisible by partitions (%d).\n",
                source->altura, partitions);
        return -1;
    }

    start = now_seconds();
    if ((output = duplicateImageData(source, partitions, halo)) == NULL) {
        return -1;
    }
    tcopy += now_seconds() - start;

    start = now_seconds();
    if (initfilestore(output, &fpdst, argv[3], &position) != 0) {
        perror("Error");
        return -1;
    }
    tstore += now_seconds() - start;

    int c = 0, offset = 0;
    imagesize = source->altura * source->ancho;
    partsize = imagesize / partitions;

    while (c < partitions) {
        start = now_seconds();
        if (c == 0) {
            halosize = halo / 2;
            chunksize = partsize + (source->ancho * halosize);
            offset = 0;
        }
        else if (c < partitions - 1) {
            halosize = halo;
            chunksize = partsize + (source->ancho * halosize);
            offset = (source->ancho * halo / 2);
        }
        else {
            halosize = halo / 2;
            chunksize = partsize + (source->ancho * halosize);
            offset = (source->ancho * halo / 2);
        }

        if (readImage(source, &fpsrc, chunksize, halo / 2, &position)) {
            return -1;
        }
        tread += now_seconds() - start;

        start = now_seconds();
        if (duplicateImageChunk(source, output, chunksize)) {
            return -1;
        }
        tcopy += now_seconds() - start;

        start = now_seconds();
        if (convolve2D_cuda(source->R, source->G, source->B,
                            output->R, output->G, output->B,
                            source->ancho, (source->altura / partitions) + halosize,
                            kern->vkern, kern->kernelX, kern->kernelY,
                            blockX, blockY) != 0) {
            return -1;
        }
        tconv += now_seconds() - start;

        start = now_seconds();
        if (savingChunk(output, &fpdst, partsize, offset)) {
            perror("Error");
            return -1;
        }
        tstore += now_seconds() - start;
        c++;
    }

    fclose(fpsrc);
    fclose(fpdst);

    tend = now_seconds();

    printf("Imatge: %s\n", argv[1]);
    printf("ISizeX : %d\n", source->ancho);
    printf("ISizeY : %d\n", source->altura);
    printf("kSizeX : %d\n", kern->kernelX);
    printf("kSizeY : %d\n", kern->kernelY);
    printf("BlockX : %d\n", blockX);
    printf("BlockY : %d\n", blockY);
    printf("GridX  : %d\n", (source->ancho + blockX - 1) / blockX);
    printf("GridY  : %d\n", ((source->altura / partitions) + blockY - 1) / blockY);
    printf("%.6lf seconds elapsed for Reading image file.\n", tread);
    printf("%.6lf seconds elapsed for copying image structure.\n", tcopy);
    printf("%.6lf seconds elapsed for Reading kernel matrix.\n", treadk);
    printf("%.6lf seconds elapsed for make the convolution with CUDA.\n", tconv);
    printf("%.6lf seconds elapsed for writing the resulting image.\n", tstore);
    printf("%.6lf seconds elapsed\n", tend - tstart);

    freeImagestructure(&source);
    freeImagestructure(&output);
    free(kern->vkern);
    free(kern);

    return 0;
}
