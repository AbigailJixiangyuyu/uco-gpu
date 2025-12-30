#pragma once

#include "common.h"
// #include "buffer.cuh"
#include <device_launch_parameters.h>
#include <cooperative_groups.h>
#include "refactor.cuh"

// buffer
#define BUFFER_SIZE_SHARED (1 << 3)
#define BUFFER_MASK_SHARED (BUFFER_SIZE_SHARED - 1)

// �����ڴ�ռ��ϵĻ�����
struct SharedBuffer
{
	__align__(16) int buffer[BUFFER_SIZE_SHARED];
	int head, tail;
};

__device__ void InitSharedBuffer(SharedBuffer *buffer);
__device__ int GetSharedBufferSize(SharedBuffer *buffer);

__device__ bool SharedBufferPush(SharedBuffer *buffer, int value);
__device__ int SharedBufferPop(SharedBuffer *buffer, int *value);
__device__ int SharedBufferPop4(SharedBuffer *buffer, int4 *value);

__global__ void TestBuffer();

#define BUFFER_SIZE_GLOBAL (1 << 25)
#define BUFFER_MASK_GLOBAL (BUFFER_SIZE_GLOBAL - 1)

struct GlobalBuffer
{
	__align__(16) int buffer[BUFFER_SIZE_GLOBAL]; // 队列空间
	// int *buffer;
	// int *size;
	int tail; // 尾指针
};

// void MallocGlobalBuffer(GlobalBuffer &buffer, int size);

__device__ void InitGlobalBuffer(GlobalBuffer *buffer);
__device__ int GetGlobalBufferSize(GlobalBuffer *buffer);
__device__ bool GlobalBufferPush(GlobalBuffer *buffer, int value);
__device__ int GlobalBufferPop(GlobalBuffer *buffer, int *value);
__device__ int GlobalBufferPop4(GlobalBuffer *buffer, int4 *value);

struct HybridBuffer
{
	SharedBuffer sb;
	GlobalBuffer *gb;
};

__device__ void InitHybridBuffer(HybridBuffer *buffer);
__device__ int GetHybridBufferSize(HybridBuffer *buffer);

__device__ bool HybridBufferPush(HybridBuffer *buffer, int value);
__device__ int HybridBufferPop(HybridBuffer *buffer, int *value);
__device__ int HybridBufferPop4(HybridBuffer *buffer, int4 *value);

__device__ void pushUnique2GlobalBuffer(GlobalBuffer *buffer, int *inQueue, int value);

__device__ Float computeKprob(int u, int k,
							  int *__restrict__ adj,
							  int *__restrict__ offs,
							  Float *__restrict__ probs,
							  int *__restrict__ coreDegs,
							  bool *__restrict__ deleted,
							  Float *sharedDp);

__device__ Float computeKprob16(int u, int k,
								int *__restrict__ adj,
								int *__restrict__ offs,
								Float *__restrict__ probs,
								int *__restrict__ coreDegs,
								bool *__restrict__ deleted,
								Float *sharedDp,
								int groups);

__device__ void computeIntermediateKprob(int u, int k,
										 int *__restrict__ adj,
										 Float *__restrict__ probs,
										 int begin,
										 int end,
										 int index,
										 bool *__restrict__ deleted,
										 Float *sharedDp,
										 StoreBuffer *buffer,
										 int *storeBufferTail,
										 IndexTable *indexTable);

__device__ Float mergeInermediareKprob(int u, int k, StoreBuffer *storeBuffer, IndexTable *indexTable, Float *sharedDp);

__global__ void ComputeAllKprobs(int num, int k,
								 int *__restrict__ adj,
								 int *__restrict__ offs,
								 Float *__restrict__ probs,
								 int *__restrict__ coreDegs,
								 int *__restrict__ nodes,
								 bool *__restrict__ deleted,
								 Float *__restrict__ kprobs,
								 int groups);

__global__ void ComputeCurthresByPilling(int num, int k,
										 int *__restrict__ adj,
										 int *__restrict__ offs,
										 Float *__restrict__ probs,
										 int *__restrict__ coreDegs,
										 int *__restrict__ nodes,
										 bool *__restrict__ deleted,
										 int *__restrict__ inQueue,
										 Float *__restrict__ kprobs,
										 Float *__restrict__ result,
										 Float *__restrict__ lb,
										 bool *__restrict__ dirty,
										 Float *minCurthres,
										 int *remain,
										 int *flag,
										 GlobalBuffer *globalBuffer1,
										 GlobalBuffer *globalBuffer2,
										 GlobalBuffer *fastBuffer,
										 GlobalBuffer *slowBuffer,
										 RefactorBuffer *refactorBuffer,
										 StoreBuffer *storeBuffer,
										 IndexTable *indexTable,
										 int splitSize,
										 int groups);

__global__ void ComputeCurthresByPilling16(int num, int k,
										   int *__restrict__ adj,
										   int *__restrict__ offs,
										   Float *__restrict__ probs,
										   int *__restrict__ coreDegs,
										   int *__restrict__ nodes,
										   bool *__restrict__ deleted,
										   int *__restrict__ inQueue,
										   Float *__restrict__ kprobs,
										   Float *__restrict__ result,
										   Float *__restrict__ lb,
										   bool *__restrict__ dirty,
										   Float *minCurthres,
										   int *remain,
										   int *flag,
										   GlobalBuffer *globalBuffer1,
										   GlobalBuffer *globalBuffer2,
										   GlobalBuffer *fastBuffer,
										   GlobalBuffer *slowBuffer,
										   RefactorBuffer *refactorBuffer,
										   StoreBuffer *storeBuffer,
										   IndexTable *indexTable,
										   int splitSize,
										   int groups);
