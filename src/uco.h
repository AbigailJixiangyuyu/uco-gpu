#pragma once

#include "common.h"
#include <device_launch_parameters.h>
#include <cooperative_groups.h>
#include "global_buffer.cuh"
#include "partitioned_buffer.cuh"
#include "refactor.cuh"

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
										 StoreBuffer &buffer,
										 int *storeBufferTail,
										 IndexTable &indexTable);

__device__ Float mergeInermediareKprob(int u, int k, StoreBuffer &storeBuffer, IndexTable &indexTable, Float *sharedDp);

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
										 GlobalBuffer globalBuffer1,
										 PartitionedBuffer globalBuffer2,
										 GlobalBuffer fastBuffer,
										 GlobalBuffer slowBuffer,
										 RefactorBuffer refactorBuffer,
										 StoreBuffer storeBuffer,
										 IndexTable indexTable,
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
										   GlobalBuffer globalBuffer1,
										   PartitionedBuffer globalBuffer2,
										   GlobalBuffer fastBuffer,
										   GlobalBuffer slowBuffer,
										   RefactorBuffer refactorBuffer,
										   StoreBuffer storeBuffer,
										   IndexTable indexTable,
										   int splitSize,
										   int groups);
