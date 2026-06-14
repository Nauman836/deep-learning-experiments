#include <iostream>
#include <cuda_runtime.h>

__global__ void add(int *a, int *b, int *c)
{
    int index = threadIdx.x;
    c[index] = a[index] + b[index];
}

int main()
{
    const int N = 5;

    // Host arrays
    int h_a[N] = {1, 2, 3, 4, 5};
    int h_b[N] = {10, 20, 30, 40, 50};
    int h_c[N];

    // Device pointers
    int *d_a, *d_b, *d_c;

    // Allocate GPU memory
    cudaMalloc(&d_a, N * sizeof(int));
    cudaMalloc(&d_b, N * sizeof(int));
    cudaMalloc(&d_c, N * sizeof(int));

    // Copy data CPU → GPU
    cudaMemcpy(d_a, h_a, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(int), cudaMemcpyHostToDevice);

    // Launch kernel
    add<<<1, N>>>(d_a, d_b, d_c);
    cudaDeviceSynchronize();

    // Copy result GPU → CPU
    cudaMemcpy(h_c, d_c, N * sizeof(int), cudaMemcpyDeviceToHost);

    // Print result
    for (int i = 0; i < N; i++)
        std::cout << h_c[i] << " ";

    std::cout << std::endl;

    // Free GPU memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    return 0;
}
