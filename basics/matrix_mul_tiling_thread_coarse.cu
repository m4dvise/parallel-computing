#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <assert.h>

#define TILE_DIM 32
#define COARSE_FACTOR 4
#define GREEN   "\033[0;32m"
#define RESET   "\033[0m"

__global__ void matrixMul(float *matrix_a, float *matrix_b, float *matrix_c, unsigned int M, unsigned int K, unsigned int N) {
    
    int row = threadIdx.y + blockIdx.y * blockDim.y;
    int col_start = threadIdx.x + blockIdx.x * blockDim.x * COARSE_FACTOR;

    __shared__ float A_s[TILE_DIM][TILE_DIM];
    __shared__ float B_s[TILE_DIM][TILE_DIM];

    float acc[COARSE_FACTOR];

    for(unsigned int c = 0; c < COARSE_FACTOR; c++) {
        acc[c] = 0.0f;
    }

    for(unsigned int tile = 0; tile < (K + TILE_DIM - 1) / TILE_DIM; tile++) {
        int col_a = tile * TILE_DIM + threadIdx.x;
        int row_b = tile * TILE_DIM + threadIdx.y;
        A_s[threadIdx.y][threadIdx.x] = (row < M && col_a < K)? matrix_a[row * K + col_a] : 0.0f;
        
        for(unsigned int c = 0; c < COARSE_FACTOR; c++) {
            unsigned int col = col_start + c * TILE_DIM;
            B_s[threadIdx.y][threadIdx.x] = (row_b < K && col < N)? matrix_b[row_b * N + col] : 0.0f;
            __syncthreads();
            
            for(unsigned int i = 0; i < TILE_DIM; i++) {
                acc[c] += A_s[threadIdx.y][i] * B_s[i][threadIdx.x];
            }
            __syncthreads();
        }
    }

    for(unsigned int c = 0; c < COARSE_FACTOR; c++) {
        unsigned int col = col_start + c * TILE_DIM;
        if(row < M && col < N)
            matrix_c[row * N + col] = acc[c];
    }
    
}

int main(int argc, char* argv[])
{
    const unsigned int M = (argc > 1)? atoi(argv[1]) : (1u << 12);
    const unsigned int K = (argc > 2)? atoi(argv[2]) : (1u << 12);
    const unsigned int N = (argc > 3)? atoi(argv[3]) : (1u << 12);

    // matrix_a --> M * K, matrix_b --> K * N
    // Allocate memory on CPU
    float *matrix_a = (float*)malloc(M * K * sizeof(float));
    float *matrix_b = (float*)malloc(K * N * sizeof(float));
    float *matrix_c = (float*)malloc(M * N * sizeof(float));

    for(unsigned int i = 0; i < M * K; i++) {
        matrix_a[i] = (float)rand() / RAND_MAX;
    }

    for(unsigned int i = 0; i < K * N; i++) {
        matrix_b[i] = (float)rand() / RAND_MAX;
    }

    // Allocate memory on GPU
    float *matrix_a_d, *matrix_b_d, *matrix_c_d;

    cudaMalloc((void**)&matrix_a_d, M * K * sizeof(float));
    cudaMalloc((void**)&matrix_b_d, K * N * sizeof(float));
    cudaMalloc((void**)&matrix_c_d, M * N * sizeof(float));

    // Copy memory from CPU to GPU
    cudaMemcpy(matrix_a_d, matrix_a, M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(matrix_b_d, matrix_b, K * N * sizeof(float), cudaMemcpyHostToDevice);

    // Launch kernel
    dim3 blockSize(TILE_DIM, TILE_DIM);
    dim3 gridSize((N + blockSize.x * COARSE_FACTOR - 1) / (blockSize.x * COARSE_FACTOR), (M + blockSize.y - 1) / blockSize.y);
    cudaEvent_t start, stop;
    cudaEventCreateWithFlags(&start, cudaEventBlockingSync);
    cudaEventCreateWithFlags(&stop, cudaEventBlockingSync);
    float ms = 0.0f;
    cudaEventRecord(start, 0);
    matrixMul <<< gridSize, blockSize >>>(matrix_a_d, matrix_b_d, matrix_c_d, M, K, N);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&ms, start, stop);

    printf(GREEN "Time taken by GPU: %f ms\n" RESET, ms);

    // Copy arrays from GPU
    cudaMemcpy(matrix_c, matrix_c_d, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    // Deallocate memory on GPU
    cudaFree(matrix_a_d);
    cudaFree(matrix_b_d);
    cudaFree(matrix_c_d);

    // Dealocate memory on CPU
    free(matrix_a);
    free(matrix_b);
    free(matrix_c);

    return 0;
}