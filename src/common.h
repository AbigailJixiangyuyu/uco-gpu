#pragma once
#include <iostream>
#include <cuda_runtime.h>

// #define CHECK_RESULT
// #define ONCE_POP4
// #define TEST_TIME
#define CLOCK_RATE 1455000.0f

// If replace float with double, be cautious about places using atomicMin
#define Float float
#define F_ZERO 0.0f
#define F_ONE 1.0f
#define F_MIN_AS_ZERO 1e-6f
#define ll long long

#define Fma fmaf
#define Fmin fminf

// #define BLOCK_NUM 64
#define BLOCK_SIZE 128 // 修改时注意共享内存容量

#define WARP_SIZE 32

#define MAX_K 512
#define MIN_K 1

#define POP4 4

#define SHFL_MASK 0xFFFFFFFF

#define pr printf
#define sc scanf

#define CUDA_CHECK(call)                                                                                                                  \
    do                                                                                                                                    \
    {                                                                                                                                     \
        cudaError_t err = call;                                                                                                           \
        if (err != cudaSuccess)                                                                                                           \
        {                                                                                                                                 \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " code=" << err << " (" << cudaGetErrorString(err) << ") \n"; \
            exit(EXIT_FAILURE);                                                                                                           \
        }                                                                                                                                 \
    } while (0)

#define CUDA_INFO(fmt, ...)                    \
    do                                         \
    {                                          \
        printf("[CUDA_INFO] %s:%d: " fmt "\n", \
               __FILE__, __LINE__,             \
               ##__VA_ARGS__);                 \
    } while (0)
