#pragma once

#include "common.h"

struct PartitionedBuffer
{
	int *buffer;
	int *highTail;
	int *lowTail;
	int *readIdx;
	int capacity;
};

__device__ void InitPartitionedBuffer(PartitionedBuffer *buf);
__device__ int GetPartitionedBufferSize(PartitionedBuffer *buf);
__device__ void PartitionedBufferPush(PartitionedBuffer *buf, int *coreDegs, int value, int threshold);
__device__ void PartitionedBufferPushUnique(PartitionedBuffer *buf, int *inQueue, int *coreDegs, int value, int threshold);
__device__ void InitPartitionedBufferRead(PartitionedBuffer *buf);
__device__ int PartitionedBufferRead(PartitionedBuffer *buf, int *value);
__device__ int PartitionedBufferGet(PartitionedBuffer *buf, int idx);
