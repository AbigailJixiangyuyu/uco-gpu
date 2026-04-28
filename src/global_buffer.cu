#include "global_buffer.cuh"

__device__ void InitGlobalBuffer(GlobalBuffer *buffer)
{
	*(buffer->tail) = 0;
}

__device__ int GetGlobalBufferSize(GlobalBuffer *buffer)
{
	return *(buffer->tail);
}

__device__ bool GlobalBufferPush(GlobalBuffer *buffer, int value)
{
	int tail = atomicAdd(buffer->tail, 1);
	if (tail >= buffer->size)
	{
		CUDA_INFO("Error out of range GlobalBuffer");
		return false;
	}
	buffer->buffer[tail] = value;
	return true;
}

__device__ int GlobalBufferPop(GlobalBuffer *buffer, int *value, int threshold)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	int num = 0;
	if (laneId == 0)
	{
		if (*(buffer->tail) > threshold)
		{
			int old = atomicAdd(buffer->tail, -1);
			if (old > 0)
			{
				num = 1;
				*value = buffer->buffer[old - 1];
			}
			else
			{
				atomicAdd(buffer->tail, 1);
			}
		}
		else
		{
			int tail;
			num = 1;
			do
			{
				tail = *(buffer->tail);
				if (tail <= 0)
				{
					num = 0;
					break;
				}
			} while (tail != atomicCAS(buffer->tail, tail, tail - 1));
			if (num > 0)
				*value = buffer->buffer[tail - 1];
		}
	}
	__syncwarp();

	num = __shfl_sync(SHFL_MASK, num, 0);
	if (num > 0)
	{
		*value = __shfl_sync(SHFL_MASK, *value, 0);
	}

	return num;
}

__device__ void pushUnique2GlobalBuffer(GlobalBuffer *buffer, int *inQueue, int value)
{
	int flag;
	do
	{
		flag = inQueue[value];
		if (flag == 1)
		{
			return;
		}
	} while (flag != atomicCAS(&inQueue[value], flag, 1));
	GlobalBufferPush(buffer, value);
}
