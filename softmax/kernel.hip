#include "main.h"

// 采用数值稳定的 softmax：先求 m = max(x)，再计算 t_i = exp(x_i - m)，
// 归约 S = sum(t_i)，最后 y_i = t_i / S。

#include <hip/hip_runtime.h>
#include <cfloat>

#define BLOCK_SIZE 512

__global__ void reduceMaxKernel(const float* __restrict__ data, float* __restrict__ blockMax, int N) {
    __shared__ float sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    float val = -FLT_MAX;
    if (gid < N) val = data[gid];
    sdata[tid] = val;
    __syncthreads();

    for (int s = BLOCK_SIZE >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float other = sdata[tid + s];
            sdata[tid] = fmaxf(sdata[tid], other);
        }
        __syncthreads();
    }

    if (tid == 0) blockMax[blockIdx.x] = sdata[0];
}

__global__ void computeExpShiftedKernel(const float* __restrict__ input, float* __restrict__ tmpExp, int N, float maxVal) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < N) {
        float shifted = input[gid] - maxVal;
        tmpExp[gid] = expf(shifted);
    }
}

__global__ void reduceSumKernel(const float* __restrict__ data, float* __restrict__ blockSum, int N) {
    __shared__ float sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    float val = 0.0f;
    if (gid < N) val = data[gid];
    sdata[tid] = val;
    __syncthreads();

    for (int s = BLOCK_SIZE >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) blockSum[blockIdx.x] = sdata[0];
}

__global__ void normalizeKernel(const float* __restrict__ tmpExp, float* __restrict__ output, int N, float sumVal) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < N) {
        float denom = fmaxf(sumVal, 1e-12f);
        output[gid] = tmpExp[gid] / denom;
    }
}

static float deviceReduceMax(const float* d_in, int N) {
    int currN = N;
    const float* currIn = d_in;
    float* d_bufA = nullptr;
    float* d_bufB = nullptr;

    int numBlocks = (currN + BLOCK_SIZE - 1) / BLOCK_SIZE;
    hipMalloc(&d_bufA, numBlocks * sizeof(float));
    int capB = (numBlocks / BLOCK_SIZE) + 2;
    if (capB < 1) capB = 1;
    hipMalloc(&d_bufB, capB * sizeof(float));

    float* outBuf = d_bufA;
    float* nextBuf = d_bufB;

    while (true) {
        dim3 grid(numBlocks);
        dim3 block(BLOCK_SIZE);
        hipLaunchKernelGGL(reduceMaxKernel, grid, block, 0, 0, currIn, outBuf, currN);
        hipDeviceSynchronize();

        if (numBlocks == 1) break;

        currIn = outBuf;
        currN = numBlocks;
        numBlocks = (currN + BLOCK_SIZE - 1) / BLOCK_SIZE;
        float* tmp = outBuf;
        outBuf = nextBuf;
        nextBuf = tmp;
        // ensure nextBuf has sufficient capacity: allocated conservatively above
    }

    float h_max;
    hipMemcpy(&h_max, outBuf, sizeof(float), hipMemcpyDeviceToHost);
    hipFree(d_bufA);
    hipFree(d_bufB);
    return h_max;
}

static float deviceReduceSum(const float* d_in, int N) {
    int currN = N;
    const float* currIn = d_in;
    float* d_bufA = nullptr;
    float* d_bufB = nullptr;

    int numBlocks = (currN + BLOCK_SIZE - 1) / BLOCK_SIZE;
    hipMalloc(&d_bufA, numBlocks * sizeof(float));
    int capB = (numBlocks / BLOCK_SIZE) + 2;
    if (capB < 1) capB = 1;
    hipMalloc(&d_bufB, capB * sizeof(float));

    float* outBuf = d_bufA;
    float* nextBuf = d_bufB;

    while (true) {
        dim3 grid(numBlocks);
        dim3 block(BLOCK_SIZE);
        hipLaunchKernelGGL(reduceSumKernel, grid, block, 0, 0, currIn, outBuf, currN);
        hipDeviceSynchronize();

        if (numBlocks == 1) break;

        currIn = outBuf;
        currN = numBlocks;
        numBlocks = (currN + BLOCK_SIZE - 1) / BLOCK_SIZE;
        float* tmp = outBuf;
        outBuf = nextBuf;
        nextBuf = tmp;
    }

    float h_sum;
    hipMemcpy(&h_sum, outBuf, sizeof(float), hipMemcpyDeviceToHost);
    hipFree(d_bufA);
    hipFree(d_bufB);
    return h_sum;
}

extern "C" void solve(const float* input, float* output, int N) {
    if (N <= 0) return;

    int numBlocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    float* d_input = nullptr;
    float* d_tmpExp = nullptr; // 用作 t_i = exp(x_i - m)
    float* d_output = nullptr;

    hipMalloc(&d_input, N * sizeof(float));
    hipMalloc(&d_tmpExp, N * sizeof(float));
    hipMalloc(&d_output, N * sizeof(float));

    hipMemcpy(d_input, input, N * sizeof(float), hipMemcpyHostToDevice);

    float maxVal = deviceReduceMax(d_input, N);

    hipLaunchKernelGGL(computeExpShiftedKernel, dim3(numBlocks), dim3(BLOCK_SIZE), 0, 0, d_input, d_tmpExp, N, maxVal);
    hipDeviceSynchronize();

    float sumVal = deviceReduceSum(d_tmpExp, N);

    hipLaunchKernelGGL(normalizeKernel, dim3(numBlocks), dim3(BLOCK_SIZE), 0, 0, d_tmpExp, d_output, N, sumVal);
    hipDeviceSynchronize();

    hipMemcpy(output, d_output, N * sizeof(float), hipMemcpyDeviceToHost);

    hipFree(d_tmpExp);
    hipFree(d_input);
    hipFree(d_output);
}