#include "main.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <vector>
#include <iostream>

// 定义块大小，通常设置为16或32以匹配GPU warp大小
#define TILE_SIZE 16
#define INF 1073741823 // 2^30 - 1

// Phase 1: 处理主对角线块
__global__ void phase1_kernel(int* matrix, int V, int round) {
    __shared__ int tile[TILE_SIZE][TILE_SIZE];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int base_i = round * TILE_SIZE;
    int base_j = round * TILE_SIZE;
    
    // 将块加载到共享内存
    int i = base_i + ty;
    int j = base_j + tx;
    
    if (i < V && j < V) {
        tile[ty][tx] = matrix[i * V + j];
    } else {
        tile[ty][tx] = INF;
    }
    
    __syncthreads();
    
    // 在共享内存中执行Floyd-Warshall计算
    for (int k = 0; k < TILE_SIZE && (base_i + k) < V; k++) {
        __syncthreads();
        
        if (i < V && j < V) {  // 确保只有有效的线程参与计算
            int ik_dist = tile[ty][k];
            int kj_dist = tile[k][tx];
            int curr_dist = tile[ty][tx];
            
            if (ik_dist != INF && kj_dist != INF) {
                int new_dist = ik_dist + kj_dist;
                if (new_dist < curr_dist) {
                    tile[ty][tx] = new_dist;
                }
            }
        }
        __syncthreads();
    }
    
    // 将结果写回全局内存
    if (i < V && j < V) {
        matrix[i * V + j] = tile[ty][tx];
    }
}

// Phase 2: 处理与主块同行或同列的块
__global__ void phase2_kernel(int* matrix, int V, int round, bool is_row) {
    __shared__ int pivot_tile[TILE_SIZE][TILE_SIZE];
    __shared__ int tile[TILE_SIZE][TILE_SIZE];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // 加载主块（pivot block）
    int pivot_i = round * TILE_SIZE + ty;
    int pivot_j = round * TILE_SIZE + tx;
    
    if (pivot_i < V && pivot_j < V) {
        pivot_tile[ty][tx] = matrix[pivot_i * V + pivot_j];
    } else {
        pivot_tile[ty][tx] = INF;
    }
    
    __syncthreads();
    
    // 处理行或列
    if (is_row) {
        int block_id = blockIdx.x;
        if (block_id == round) return; // 跳过主块
        
        int base_i = round * TILE_SIZE;
        int base_j = block_id * TILE_SIZE;
        
        // 加载当前块
        int i = base_i + ty;
        int j = base_j + tx;
        
        if (i < V && j < V) {
            tile[ty][tx] = matrix[i * V + j];
        } else {
            tile[ty][tx] = INF;
        }
        
        __syncthreads();
        
        // 使用主块更新当前块
        for (int k = 0; k < TILE_SIZE; k++) {
            if (pivot_tile[ty][k] != INF && tile[k][tx] != INF) {
                int new_dist = pivot_tile[ty][k] + tile[k][tx];
                if (tile[ty][tx] > new_dist) {
                    tile[ty][tx] = new_dist;
                }
            }
            __syncthreads();
        }
        
        // 写回结果
        if (i < V && j < V) {
            matrix[i * V + j] = tile[ty][tx];
        }
    } else {
        int block_id = blockIdx.x;
        if (block_id == round) return; // 跳过主块
        
        int base_i = block_id * TILE_SIZE;
        int base_j = round * TILE_SIZE;
        
        // 加载当前块
        int i = base_i + ty;
        int j = base_j + tx;
        
        if (i < V && j < V) {
            tile[ty][tx] = matrix[i * V + j];
        } else {
            tile[ty][tx] = INF;
        }
        
        __syncthreads();
        
        // 使用主块更新当前块
        for (int k = 0; k < TILE_SIZE; k++) {
            if (tile[ty][k] != INF && pivot_tile[k][tx] != INF) {
                int new_dist = tile[ty][k] + pivot_tile[k][tx];
                if (tile[ty][tx] > new_dist) {
                    tile[ty][tx] = new_dist;
                }
            }
            __syncthreads();
        }
        
        // 写回结果
        if (i < V && j < V) {
            matrix[i * V + j] = tile[ty][tx];
        }
    }
}

// Phase 3: 处理剩余的块
__global__ void phase3_kernel(int* matrix, int V, int round) {
    __shared__ int row_tile[TILE_SIZE][TILE_SIZE];
    __shared__ int col_tile[TILE_SIZE][TILE_SIZE];
    __shared__ int tile[TILE_SIZE][TILE_SIZE];
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int block_i = blockIdx.y;
    int block_j = blockIdx.x;
    
    // 跳过主块行和列
    if (block_i == round || block_j == round) return;
    
    int base_i = block_i * TILE_SIZE;
    int base_j = block_j * TILE_SIZE;
    
    // 加载当前块
    int i = base_i + ty;
    int j = base_j + tx;
    
    if (i < V && j < V) {
        tile[ty][tx] = matrix[i * V + j];
    } else {
        tile[ty][tx] = INF;
    }
    
    // 加载行块
    int row_i = block_i * TILE_SIZE + ty;
    int row_j = round * TILE_SIZE + tx;
    
    if (row_i < V && row_j < V) {
        row_tile[ty][tx] = matrix[row_i * V + row_j];
    } else {
        row_tile[ty][tx] = INF;
    }
    
    // 加载列块
    int col_i = round * TILE_SIZE + ty;
    int col_j = block_j * TILE_SIZE + tx;
    
    if (col_i < V && col_j < V) {
        col_tile[ty][tx] = matrix[col_i * V + col_j];
    } else {
        col_tile[ty][tx] = INF;
    }
    
    __syncthreads();
    
    // 使用行块和列块更新当前块
    for (int k = 0; k < TILE_SIZE; k++) {
        if (row_tile[ty][k] != INF && col_tile[k][tx] != INF) {
            int new_dist = row_tile[ty][k] + col_tile[k][tx];
            if (tile[ty][tx] > new_dist) {
                tile[ty][tx] = new_dist;
            }
        }
        __syncthreads();
    }
    
    // 写回结果
    if (i < V && j < V) {
        matrix[i * V + j] = tile[ty][tx];
    }
}

extern "C" void solve(const std::vector<std::vector<int>>& G, std::vector<std::vector<int>>& output, int V, int E) {
    // 将2D矩阵转换为1D数组
    std::vector<int> matrix_1d(V * V);
    for (int i = 0; i < V; i++) {
        for (int j = 0; j < V; j++) {
            matrix_1d[i * V + j] = G[i][j];
        }
    }
    
    // 分配设备内存
    int* d_matrix;
    hipMalloc(&d_matrix, V * V * sizeof(int));
    hipMemcpy(d_matrix, matrix_1d.data(), V * V * sizeof(int), hipMemcpyHostToDevice);
    
    // 计算块的数量
    int num_tiles = (V + TILE_SIZE - 1) / TILE_SIZE;
    
    // 定义线程块和网格维度
    dim3 block_dim(TILE_SIZE, TILE_SIZE);
    dim3 grid_dim_phase1(1, 1); // Phase 1只处理当前轮次的主块
    dim3 grid_dim_phase2(num_tiles, 1); // Phase 2处理一行或一列的所有块
    dim3 grid_dim_phase3(num_tiles, num_tiles); // Phase 3处理剩余块
    
    // 执行分块Floyd-Warshall算法
    for (int round = 0; round < num_tiles; round++) {
        // Phase 1: 处理主对角线块
        hipLaunchKernelGGL(phase1_kernel, grid_dim_phase1, block_dim, 0, 0, d_matrix, V, round);
        hipDeviceSynchronize();
        
        // Phase 2: 处理与主块同行的块
        hipLaunchKernelGGL(phase2_kernel, grid_dim_phase2, block_dim, 0, 0, d_matrix, V, round, true);
        hipDeviceSynchronize();
        
        // Phase 2: 处理与主块同列的块
        hipLaunchKernelGGL(phase2_kernel, grid_dim_phase2, block_dim, 0, 0, d_matrix, V, round, false);
        hipDeviceSynchronize();
        
        // Phase 3: 处理剩余的块
        hipLaunchKernelGGL(phase3_kernel, grid_dim_phase3, block_dim, 0, 0, d_matrix, V, round);
        hipDeviceSynchronize();
    }
    
    // 将结果复制回主机
    hipMemcpy(matrix_1d.data(), d_matrix, V * V * sizeof(int), hipMemcpyDeviceToHost);
    hipFree(d_matrix);
    
    // 将1D数组转换回2D输出
    for (int i = 0; i < V; i++) {
        for (int j = 0; j < V; j++) {
            output[i][j] = matrix_1d[i * V + j];
        }
    }
}