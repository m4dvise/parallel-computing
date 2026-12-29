#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define TILE_DIM 32
#define GREEN "\033[0;32m"
#define RESET "\033[0m"

__global__ void matTranspose(float* matrix_a, float* matrix_b, unsigned int M, unsigned int N) {
    
    __shared__ float sdata[TILE_DIM][TILE_DIM + 1];
    int col_a = threadIdx.x + blockIdx.x * TILE_DIM;
    int row_a = threadIdx.y + blockIdx.y * TILE_DIM;

    if(col_a < N && row_a < M) {
        sdata[threadIdx.y][threadIdx.x] = matrix_a[row_a * N + col_a];
    }
    __syncthreads();

    int col_b = threadIdx.x + blockIdx.y * TILE_DIM;
    int row_b = threadIdx.y + blockIdx.x * TILE_DIM;

    if(col_b < M && row_b < N) {
        matrix_b[row_b * M + col_b] = sdata[threadIdx.x][threadIdx.y];
    }
}


int main(int argc, char* argv[])
{
    const unsigned int M = (argc > 1)? atoi(argv[1]) : (1u << 6);
    const unsigned int N = (argc > 2)? atoi(argv[2]) : (1u << 6);

    // matrix_a -> M * N
    // matrix_b -> N * M
    // Allocate memory on CPU
    float *matrix_a = (float*)malloc(M * N * sizeof(float));
    float *matrix_b = (float*)malloc(N * M * sizeof(float));

    for(unsigned int i = 0; i < M * N; i++) {
        matrix_a[i] = (float)rand();
    }

    // Allocate memory on GPU
    float *matrix_a_d, *matrix_b_d;

    cudaMalloc((void**)&matrix_a_d, M * N * sizeof(float));
    cudaMalloc((void**)&matrix_b_d, M * N * sizeof(float));

    // Copy array CPU -> GPU
    cudaMemcpy(matrix_a_d, matrix_a, M * N * sizeof(float), cudaMemcpyHostToDevice);

    // Launch kernel
    dim3 blockSize(TILE_DIM, TILE_DIM);
    dim3 gridSize((N + blockSize.x - 1) / blockSize.x, (M + blockSize.y - 1) / blockSize.y);

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start, 0);
    matTranspose<<<gridSize, blockSize>>>(matrix_a_d, matrix_b_d, M, N);
    cudaEventRecord(stop, 0);

    float ms = 0.0f;
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    printf(GREEN "Time taken by GPU: %fms \n" RESET, ms);

    // Copy array GPU -> CPU
    cudaMemcpy(matrix_b, matrix_b_d, N * M * sizeof(float), cudaMemcpyDeviceToHost);

    // Deallocate memory on GPU
    cudaFree(matrix_a_d);
    cudaFree(matrix_b_d);

    // Deallocate memory on CPU
    free(matrix_a);
    free(matrix_b);

    return 0;
}