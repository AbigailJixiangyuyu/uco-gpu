#include "partitioned_buffer.cuh"

__device__ void InitPartitionedBuffer(PartitionedBuffer *buf)
{
	*(buf->highTail) = 0;
	*(buf->lowTail) = buf->capacity;
	*(buf->readIdx) = 0;
}

__device__ int GetPartitionedBufferSize(PartitionedBuffer *buf)
{
	return *(buf->highTail) + (buf->capacity - *(buf->lowTail));
}

__device__ void PartitionedBufferPush(PartitionedBuffer *buf, int *coreDegs, int value, int threshold)
{
	if (coreDegs[value] > threshold)
	{
		int pos = atomicAdd(buf->highTail, 1);
		buf->buffer[pos] = value;
	}
	else
	{
		int pos = atomicSub(buf->lowTail, 1) - 1;
		buf->buffer[pos] = value;
	}
}

__device__ void PartitionedBufferPushUnique(PartitionedBuffer *buf, int *inQueue, int *coreDegs, int value, int threshold)
{
	int flag;
	do
	{
		flag = inQueue[value];
		if (flag == 1)
			return;
	} while (flag != atomicCAS(&inQueue[value], flag, 1));
	PartitionedBufferPush(buf, coreDegs, value, threshold);
}

__device__ void InitPartitionedBufferRead(PartitionedBuffer *buf)
{
	*(buf->readIdx) = 0;
}

__device__ int PartitionedBufferRead(PartitionedBuffer *buf, int *value)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	int num = 0;
	if (laneId == 0)
	{
		int idx = atomicAdd(buf->readIdx, 1);
		int highSize = *(buf->highTail);
		int totalSize = highSize + (buf->capacity - *(buf->lowTail));
		if (idx < totalSize)
		{
			num = 1;
			if (idx < highSize)
				*value = buf->buffer[idx];
			else
				*value = buf->buffer[*(buf->lowTail) + idx - highSize];
		}
	}
	__syncwarp();
	num = __shfl_sync(SHFL_MASK, num, 0);
	if (num > 0)
		*value = __shfl_sync(SHFL_MASK, *value, 0);
	return num;
}

__device__ int PartitionedBufferGet(PartitionedBuffer *buf, int idx)
{
	int highSize = *(buf->highTail);
	if (idx < highSize)
		return buf->buffer[idx];
	else
		return buf->buffer[*(buf->lowTail) + idx - highSize];
}
