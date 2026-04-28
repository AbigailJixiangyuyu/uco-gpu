#pragma once

#include "common.h"

struct GlobalBuffer
{
	int *buffer;
	int *tail;
	int size;
};

__device__ void InitGlobalBuffer(GlobalBuffer *buffer);
__device__ int GetGlobalBufferSize(GlobalBuffer *buffer);
__device__ bool GlobalBufferPush(GlobalBuffer *buffer, int value);
__device__ int GlobalBufferPop(GlobalBuffer *buffer, int *value, int threshold);
__device__ void pushUnique2GlobalBuffer(GlobalBuffer *buffer, int *inQueue, int value);
