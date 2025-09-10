#include "main.h"
#include <hip/hip_runtime.h>

// 块内前缀和kernel
__global__ void blockPrefixSumKernel(const int* input, int* output, int N) {
    extern __shared__ int sdata[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = blockDim.x * bid + tid;
    
    // 加载数据到共享内存
    if (gid < N) {
        sdata[tid] = input[gid];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();

    // 上扫描阶段
    for (int offset = 1; offset < blockDim.x; offset *= 2) {
        int temp;
        if (tid >= offset) {
            temp = sdata[tid - offset];
        }
        __syncthreads();
        if (tid >= offset) {
            sdata[tid] += temp;
        }
        __syncthreads();
    }

    // 写回结果
    if (gid < N) {
        output[gid] = sdata[tid];
    }
}

// 块间求和kernel
__global__ void blockSumKernel(int* output, int* blockSums, int N, int blockSize) {
    int bid = blockIdx.x;
    int lastElement = min((bid + 1) * blockSize - 1, N - 1);
    if (threadIdx.x == 0) {
        blockSums[bid] = output[lastElement];
    }
}

// 添加块和kernel
__global__ void addBlockSumsKernel(int* output, const int* blockSums, int N, int blockSize) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = blockDim.x * bid + tid;
    
    if (gid < N && bid > 0) {
        output[gid] += blockSums[bid - 1];
    }
}

extern "C" void solve(const int* input, int* output, int N) {
    const int blockSize = 512;
    const int numBlocks = (N + blockSize - 1) / blockSize;
    
    // 分配设备内存
    int *d_input, *d_output, *d_blockSums;
    hipMalloc(&d_input, N * sizeof(int));
    hipMalloc(&d_output, N * sizeof(int));
    hipMalloc(&d_blockSums, numBlocks * sizeof(int));
    
    // 复制输入数据到设备
    hipMemcpy(d_input, input, N * sizeof(int), hipMemcpyHostToDevice);
    
    // 第一步：计算每个块的前缀和
    blockPrefixSumKernel<<<numBlocks, blockSize, blockSize * sizeof(int)>>>(
        d_input, d_output, N);
    
    if (numBlocks > 1) {
        // 第二步：收集每个块的最后一个元素
        blockSumKernel<<<numBlocks, blockSize>>>(
            d_output, d_blockSums, N, blockSize);
        
        // 第三步：对块和数组进行前缀和
        if (numBlocks > blockSize) {
            // 如果块数太多，递归处理
            solve(d_blockSums, d_blockSums, numBlocks);
        } else {
            // 否则直接在GPU上处理
            blockPrefixSumKernel<<<1, numBlocks, numBlocks * sizeof(int)>>>(
                d_blockSums, d_blockSums, numBlocks);
        }
        
        // 第四步：将块和加回到原数组
        addBlockSumsKernel<<<numBlocks, blockSize>>>(
            d_output, d_blockSums, N, blockSize);
    }
    
    // 复制结果回主机
    hipMemcpy(output, d_output, N * sizeof(int), hipMemcpyDeviceToHost);
    
    // 释放设备内存
    hipFree(d_input);
    hipFree(d_output);
    hipFree(d_blockSums);
}