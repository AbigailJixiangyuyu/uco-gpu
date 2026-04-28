#include "uco.h"

namespace cg = cooperative_groups;

__device__ void blockMergeKprob(int k, Float *sharedDp)
{
	const int warpId = threadIdx.x / WARP_SIZE;
	Float *dp1, *dp2, *temp, p;

	int groupId = warpId / 2;
	int threadNum = BLOCK_SIZE / 2;
	int threadId = threadIdx.x % threadNum;
	dp1 = sharedDp + groupId * k * 4;
	dp2 = dp1 + k * 2;
	temp = dp1 + k;
	for (int i = threadId; i < k; i += threadNum)
	{
		temp[i] = F_ZERO;
	}
	__syncthreads();
	// merge
	for (int k1 = threadId; k1 < k; k1 += threadNum)
	{
		p = dp2[k1];
		for (int k2 = 0; k2 < k - k1; ++k2)
		{
			atomicAdd(&temp[k1 + k2], p * dp1[k2]);
		}
	}
	__syncthreads();
	dp1 = sharedDp + k;
	dp2 = sharedDp + 5 * k;
	temp = sharedDp;
	for (int i = threadIdx.x; i < k; i += blockDim.x)
	{
		temp[i] = F_ZERO;
	}
	__syncthreads();
	for (int k1 = threadIdx.x; k1 < k; k1 += blockDim.x)
	{
		p = dp2[k1];
		for (int k2 = 0; k2 < k - k1; ++k2)
		{
			atomicAdd(&temp[k1 + k2], p * dp1[k2]);
		}
	}
	__syncthreads();
}

__device__ void blockMergeKprob16(int k, Float *sharedDp, int groups)
{
	const int warpId = threadIdx.x / WARP_SIZE;
	Float *dp1, *dp2, *temp, p;

	int groupId = warpId / 2;
	int threadNum = BLOCK_SIZE / 2;
	int threadId = threadIdx.x % threadNum;
	dp1 = sharedDp + groupId * k * 4 * groups;
	dp2 = dp1 + k * 2 * groups;
	temp = dp1 + k;
	for (int i = threadId; i < k; i += threadNum)
	{
		temp[i] = F_ZERO;
	}
	__syncthreads();
	// merge
	for (int k1 = threadId; k1 < k; k1 += threadNum)
	{
		p = dp2[k1];
		for (int k2 = 0; k2 < k - k1; ++k2)
		{
			atomicAdd(&temp[k1 + k2], p * dp1[k2]);
		}
	}
	__syncthreads();
	dp1 = sharedDp + k * 2 * groups;
	dp2 = sharedDp + k * 6 * groups;
	temp = sharedDp;
	for (int i = threadIdx.x; i < k; i += blockDim.x)
	{
		temp[i] = F_ZERO;
	}
	__syncthreads();
	for (int k1 = threadIdx.x; k1 < k; k1 += blockDim.x)
	{
		p = dp2[k1];
		for (int k2 = 0; k2 < k - k1; ++k2)
		{
			atomicAdd(&temp[k1 + k2], p * dp1[k2]);
		}
	}
	__syncthreads();
}
__device__ void warpMergeKprob(int k, Float *warpSharedDp, int groups)
{

	const int laneId = threadIdx.x % WARP_SIZE;

	Float *dp1, *dp2, *temp;

	int taskGroupId, taskIdx;

	for (int s = WARP_SIZE / groups; s < WARP_SIZE; s *= 2)
	{
		taskGroupId = laneId / s;
		taskIdx = laneId % s;
		if (taskGroupId < WARP_SIZE / s)
		{
			dp1 = warpSharedDp + taskGroupId * 2 * k;
			dp2 = dp1 + WARP_SIZE / s * k;
			temp = dp1 + k;
			if (taskIdx < k)
			{
				temp[taskIdx] = F_ZERO;
				for (int k2 = 0; k2 < k - taskIdx; ++k2)
				{
					atomicAdd(&temp[taskIdx + k2], dp1[taskIdx] * dp2[k2]);
				}
				dp1[taskIdx] = temp[taskIdx];
			}
		}
	}
	__syncwarp();
}

__device__ Float computeKprob(int u, int k,
							  int *__restrict__ adj,
							  int *__restrict__ offs,
							  Float *__restrict__ probs,
							  int *__restrict__ coreDegs,
							  bool *__restrict__ deleted,
							  Float *sharedDp)
{

	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;

	Float *dp1 = sharedDp + warpId * 2 * k;
	Float *dp2 = dp1 + k;

	if (laneId == 0)
		dp1[0] = F_ONE;
	for (int i = laneId + 1; i < k; i += WARP_SIZE)
	{
		dp1[i] = F_ZERO;
	}
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = F_ZERO;
	}
	__syncwarp();

	Float p, pl, *temp;
	int right;
	const int deg = coreDegs[u], off = offs[u];

	for (int i = 0; i < deg; ++i)
	{
		if (deleted[adj[off + i]])
		{
			continue;
		}
		p = probs[off + i];
		pl = F_ONE - p;
		right = min(i + 1, k - 1);
		for (int j = laneId + 1; j <= right; j += WARP_SIZE)
		{
			dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
		}
		if (laneId == 0)
		{
			dp2[0] = dp1[0] * pl;
		}

		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}

	Float sum = F_ZERO;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		sum += dp1[i];
	}

	for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
	{
		sum += __shfl_down_sync(SHFL_MASK, sum, offset);
	}
	sum = F_ONE - sum;
	if (sum < F_ZERO)
		sum = F_ZERO;
	sum = roundf(sum * 1e6f) / 1e6f;
	return sum;
}

__device__ Float computeKprob16(int u, int k,
								int *__restrict__ adj,
								int *__restrict__ offs,
								Float *__restrict__ probs,
								int *__restrict__ coreDegs,
								bool *__restrict__ deleted,
								Float *sharedDp,
								int groups)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int groupSize = WARP_SIZE / groups;

	const int workId = laneId % groupSize;
	const int groupId = laneId / groupSize;

	Float *warpSharedDp = sharedDp + warpId * (2 * groups) * k;

	Float *dp1 = warpSharedDp + groupId * 2 * k;
	Float *dp2 = dp1 + k;

	if (workId == 0)
		dp1[0] = F_ONE;
	for (int i = workId + 1; i < k; i += groupSize)
	{
		dp1[i] = F_ZERO;
	}
	for (int i = workId; i < k; i += groupSize)
	{
		dp2[i] = F_ZERO;
	}
	__syncwarp();

	Float p, pl, *temp;
	int right;
	const int deg = coreDegs[u], off = offs[u];

	for (int i = groupId; i < deg; i += groups)
	{
		if (!deleted[adj[off + i]])
		{
			p = probs[off + i];
			pl = F_ONE - p;
			right = min(i + 1, k - 1);
			for (int j = workId + 1; j <= right; j += groupSize)
			{
				dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
			}
			if (workId == 0)
			{
				dp2[0] = dp1[0] * pl;
			}

			temp = dp1;
			dp1 = dp2;
			dp2 = temp;
		}
	}
	__syncwarp();
	dp2 = warpSharedDp + groupId * 2 * k;
	for (int i = workId; i < k; i += groupSize)
		dp2[i] = dp1[i];
	__syncwarp();
	warpMergeKprob(k, warpSharedDp, groups);
	dp1 = dp2;

	Float sum = F_ZERO;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		sum += dp1[i];
	}

	for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
	{
		sum += __shfl_down_sync(SHFL_MASK, sum, offset);
	}
	sum = F_ONE - sum;
	if (sum < F_ZERO)
		sum = F_ZERO;
	sum = roundf(sum * 1e6f) / 1e6f;
	return sum;
}

__device__ Float computeKprobBlock(int u, int k,
								   int *__restrict__ adj,
								   int *__restrict__ offs,
								   Float *__restrict__ probs,
								   int *__restrict__ coreDegs,
								   bool *__restrict__ deleted,
								   Float *sharedDp)
{

	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int warpNum = blockDim.x / WARP_SIZE;

	Float *dp1 = sharedDp + warpId * 2 * k;
	Float *dp2 = dp1 + k;

	if (laneId == 0)
		dp1[0] = F_ONE;

	for (int i = laneId + 1; i < k; i += WARP_SIZE)
	{
		dp1[i] = F_ZERO;
	}
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = F_ZERO;
	}
	__syncwarp();

	Float p, pl, *temp;
	int right;
	const int deg = coreDegs[u], off = offs[u];

	for (int i = warpId; i < deg; i += warpNum)
	{
		if (deleted[adj[off + i]])
		{
			continue;
		}
		p = probs[off + i];
		pl = F_ONE - p;
		right = min(i + 1, k - 1);
		for (int j = laneId + 1; j <= right; j += WARP_SIZE)
		{
			dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
		}
		if (laneId == 0)
		{
			dp2[0] = dp1[0] * pl;
		}

		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}
	dp2 = sharedDp + warpId * 2 * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = dp1[i];
	}
	__syncthreads();

	blockMergeKprob(k, sharedDp);
	dp1 = sharedDp;

	Float sum = F_ZERO;
	if (warpId == 0)
	{
		for (int i = laneId; i < k; i += WARP_SIZE)
		{
			sum += dp1[i];
		}

		for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
		{
			sum += __shfl_down_sync(SHFL_MASK, sum, offset);
		}
		sum = F_ONE - sum;
		if (sum < F_ZERO)
			sum = F_ZERO;
		sum = roundf(sum * 1e6f) / 1e6f;
	}
	return sum;
}

__device__ Float computeKprobBlock16(int u, int k,
									 int *__restrict__ adj,
									 int *__restrict__ offs,
									 Float *__restrict__ probs,
									 int *__restrict__ coreDegs,
									 bool *__restrict__ deleted,
									 Float *sharedDp,
									 int groups)
{

	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;

	const int groupSize = WARP_SIZE / groups;

	const int workId = threadIdx.x % groupSize;
	const int groupId = threadIdx.x / groupSize;
	const int totalGroups = blockDim.x / groupSize;

	Float *dp1 = sharedDp + groupId * 2 * k;
	Float *dp2 = dp1 + k;

	if (workId == 0)
		dp1[0] = F_ONE;
	if (workId + 1 < k)
		dp1[workId + 1] = F_ZERO;
	if (workId < k)
		dp2[workId] = F_ZERO;
	__syncwarp();

	Float p, pl, *temp;
	int right;
	const int deg = coreDegs[u], off = offs[u];

	for (int i = groupId; i < deg; i += totalGroups)
	{
		if (!deleted[adj[off + i]])
		{
			p = probs[off + i];
			pl = F_ONE - p;
			right = min(i + 1, k - 1);
			for (int j = workId + 1; j <= right; j += groupSize)
			{
				dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
			}
			if (workId == 0)
			{
				dp2[0] = dp1[0] * pl;
			}

			temp = dp1;
			dp1 = dp2;
			dp2 = temp;
		}
	}
	dp2 = sharedDp + groupId * 2 * k;
	for (int i = workId; i < k; i += groupSize)
	{
		dp2[i] = dp1[i];
	}
	__syncwarp();
	warpMergeKprob(k, sharedDp + warpId * (2 * groups) * k, groups);
	__syncthreads();
	blockMergeKprob16(k, sharedDp, groups);
	dp1 = sharedDp;

	Float sum = F_ZERO;
	if (warpId == 0)
	{
		for (int i = laneId; i < k; i += WARP_SIZE)
		{
			sum += dp1[i];
		}

		for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
		{
			sum += __shfl_down_sync(SHFL_MASK, sum, offset);
		}
		sum = F_ONE - sum;
		if (sum < F_ZERO)
			sum = F_ZERO;
		sum = roundf(sum * 1e6f) / 1e6f;
	}
	return sum;
}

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
										 IndexTable &indexTable)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int warpNum = BLOCK_SIZE / WARP_SIZE;
	const int size = (end - begin + warpNum - 1) / warpNum;
	begin += size * warpId;
	end = min(end, begin + size);

	Float *dp1 = sharedDp + warpId * 2 * k;
	Float *dp2 = dp1 + k;

	if (laneId == 0)
		dp1[0] = F_ONE;
	for (int i = laneId + 1; i < k; i += WARP_SIZE)
	{
		dp1[i] = F_ZERO;
	}
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = F_ZERO;
	}
	__syncwarp();

	Float p, pl, *temp;
	int right;

	for (int i = begin; i < end; ++i)
	{
		if (deleted[adj[i]])
			continue;
		p = probs[i];
		pl = F_ONE - p;
		right = min(i + 1, k - 1);
		for (int j = laneId + 1; j <= right; j += WARP_SIZE)
		{
			dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
		}
		if (laneId == 0)
		{
			dp2[0] = dp1[0] * pl;
		}

		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}
	dp2 = sharedDp + warpId * 2 * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = dp1[i];
	}
	__syncthreads();

	blockMergeKprob(k, sharedDp);

	StoreIntermediateResult(sharedDp, k, buffer, storeBufferTail, indexTable, u, index);
}

// TODO Wrong code
__device__ void computeIntermediateKprob16(int u, int k,
										   int *__restrict__ adj,
										   Float *__restrict__ probs,
										   int begin,
										   int end,
										   int index,
										   bool *__restrict__ deleted,
										   Float *sharedDp,
										   StoreBuffer &buffer,
										   int *storeBufferTail,
										   IndexTable &indexTable,
										   int groups)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int groupSize = WARP_SIZE / groups;

	const int groupId = laneId / groupSize;

	Float *warpSharedDp = sharedDp + warpId * (2 * groups) * k;

	Float *dp1 = warpSharedDp + groupId * 2 * k;
	Float *dp2 = dp1 + k;

	const int totalGroups = BLOCK_SIZE / groupSize;
	const int size = (end - begin + totalGroups - 1) / totalGroups;
	begin += size * groupId;
	end = min(end, begin + size);

	if (laneId == 0)
		dp1[0] = F_ONE;
	for (int i = laneId + 1; i < k; i += WARP_SIZE)
	{
		dp1[i] = F_ZERO;
	}
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = F_ZERO;
	}
	__syncwarp();

	Float p, pl, *temp;
	int right;

	for (int i = begin; i < end; ++i)
	{
		if (deleted[adj[i]])
			continue;
		p = probs[i];
		pl = F_ONE - p;
		right = min(i + 1, k - 1);
		for (int j = laneId + 1; j <= right; j += WARP_SIZE)
		{
			dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
		}
		if (laneId == 0)
		{
			dp2[0] = dp1[0] * pl;
		}

		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}
	dp2 = sharedDp + warpId * 2 * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = dp1[i];
	}
	__syncthreads();

	blockMergeKprob(k, sharedDp);

	StoreIntermediateResult(sharedDp, k, buffer, storeBufferTail, indexTable, u, index);
}

__device__ Float mergeInermediareKprob(int u, int k, StoreBuffer &storeBuffer, IndexTable &indexTable, Float *sharedDp)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int warpNum = blockDim.x / WARP_SIZE;

	Float *dp1 = sharedDp + warpId * 2 * k;
	Float *dp2 = dp1 + k;
	Float *temp;

	int index = indexTable.indexes[indexTable.offsets[u] + warpId];
	Float *data = storeBuffer.buffer + index * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp1[i] = data[i];
	}
	__syncwarp();

	Float p;
	for (int i = indexTable.offsets[u] + warpId + warpNum; i < indexTable.offsets[u + 1]; i += warpNum)
	{
		index = indexTable.indexes[i];
		data = storeBuffer.buffer + index * k;
		for (int j = laneId; j < k; j += WARP_SIZE)
		{
			dp2[j] = F_ZERO;
		}
		__syncwarp();
		// merge
		for (int k1 = laneId; k1 < k; k1 += WARP_SIZE)
		{
			p = data[k1];
			for (int k2 = 0; k2 < k - k1; ++k2)
			{
				atomicAdd(&dp2[k1 + k2], p * dp1[k2]);
			}
		}
		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}
	dp2 = sharedDp + warpId * 2 * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = dp1[i];
	}
	__syncthreads();

	blockMergeKprob(k, sharedDp);

	dp1 = sharedDp;
	Float sum = F_ZERO;
	if (warpId == 0)
	{
		for (int i = laneId; i < k; i += WARP_SIZE)
		{
			sum += dp1[i];
		}

		for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
		{
			sum += __shfl_down_sync(SHFL_MASK, sum, offset);
		}
		sum = F_ONE - sum;
		if (sum < F_ZERO)
			sum = F_ZERO;
		sum = roundf(sum * 1e6f) / 1e6f;
	}
	return sum;
}

__global__ void ComputeAllKprobs(int num, int k,
								 int *__restrict__ adj,
								 int *__restrict__ offs,
								 Float *__restrict__ probs,
								 int *__restrict__ coreDegs,
								 int *__restrict__ nodes,
								 bool *__restrict__ deleted,
								 Float *__restrict__ kprobs,
								 int groups)
{

	extern __shared__ Float sharedDp[];

	const int warpId = threadIdx.x / WARP_SIZE;
	const int warpNum = blockDim.x / WARP_SIZE;
	const int laneId = threadIdx.x % WARP_SIZE;

	const int blockSize = (num + gridDim.x - 1) / gridDim.x;
	const int left = blockIdx.x * blockSize;
	const int right = min(left + blockSize, num);

	int u;
	Float p;
	for (int i = left + warpId; i < right; i += warpNum)
	{
		u = nodes[i];
		p = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
		if (laneId == 0)
		{
			kprobs[u] = p;
		}
	}
}

__global__ void InitVirtual2RealMap(int n,
									int *__restrict__ real2VirtualMap,
									int *__restrict__ virtual2RealMap)
{
	const int warpNum = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int laneId = threadIdx.x % WARP_SIZE;

	const int blockSizeN = (n + gridDim.x - 1) / gridDim.x;
	const int blockLeftN = blockIdx.x * blockSizeN;
	const int blockRightN = min(blockLeftN + blockSizeN, n);

	const int warpSizeN = (blockRightN - blockLeftN + warpNum - 1) / warpNum;
	const int warpLeftN = blockLeftN + warpId * warpSizeN;
	const int warpRightN = min(warpLeftN + warpSizeN, blockRightN);
	for (int i = warpLeftN + laneId; i < warpRightN; i += WARP_SIZE)
	{
		real2VirtualMap[i] = i;
		virtual2RealMap[i] = i;
	}
}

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
										 int groups)
{

	cg::grid_group grid = cg::this_grid();

	extern __shared__ Float sharedDp[];
	__shared__ Float minCurthresWarps[BLOCK_SIZE / WARP_SIZE];
	__shared__ Float minCurthresBlock;
	__shared__ GlobalBuffer *currentBuffer;
	__shared__ int deletedNum;
	__shared__ int storeBufferTail;

	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		*minCurthres = F_ONE;
	}
	if (threadIdx.x == 0)
	{
		currentBuffer = &globalBuffer1;
	}
	grid.sync();

	const int blockSize = (num + gridDim.x - 1) / gridDim.x;
	const int blockLeft = blockIdx.x * blockSize;
	const int blockRight = min(blockLeft + blockSize, num);

	const int warpNum = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int laneId = threadIdx.x % WARP_SIZE;

	const int globalWarpNum = gridDim.x * (blockDim.x / WARP_SIZE);
	const int globalWarpId = blockIdx.x * (blockDim.x / WARP_SIZE) + warpId;

	const int warpSize = (blockRight - blockLeft + warpNum - 1) / warpNum;
	const int warpLeft = blockLeft + warpId * warpSize;
	const int warpRight = min(warpLeft + warpSize, blockRight);

	Float minCurthresThread = F_ONE, temp;
	Float curThres = F_ZERO;
	int u, v, valNum, value;

	const int degreeThreshold = splitSize * (BLOCK_SIZE / WARP_SIZE);
	while (*remain > 0)
	{
		{

			minCurthresThread = F_ONE;
			if (laneId == 0)
			{
				minCurthresWarps[warpId] = F_ONE;
			}
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				*minCurthres = F_ONE;
InitGlobalBuffer(&globalBuffer1);
		InitPartitionedBuffer(&globalBuffer2);
			}

			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (deleted[u])
					continue;
				minCurthresThread = Fmin(minCurthresThread, kprobs[u]);
			}
			__syncwarp();

			for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
			{
				minCurthresThread = Fmin(minCurthresThread, __shfl_down_sync(SHFL_MASK, minCurthresThread, offset));
			}
			if (laneId == 0)
			{
				minCurthresWarps[warpId] = minCurthresThread;
			}
			__syncthreads();

			if (warpId == 0)
			{
				temp = laneId < warpNum ? minCurthresWarps[laneId] : F_ONE;
				for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
				{
					temp = Fmin(temp, __shfl_down_sync(SHFL_MASK, temp, offset));
				}
				if (laneId == 0)
				{
					minCurthresBlock = temp;
				}
			}
			__syncthreads();

			if (threadIdx.x == 0)
			{
				atomicMin((int *)minCurthres, __float_as_int(minCurthresBlock));
			}
			grid.sync();
		}

		{
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (!deleted[u] && dirty[u] && lb[u] <= *minCurthres)
				{
					GlobalBufferPush(&globalBuffer1, u);
				}
			}
			grid.sync();

			for (int i = blockIdx.x; i < GetGlobalBufferSize(&globalBuffer1); i += gridDim.x)
			{
				u = globalBuffer1.buffer[i];
				temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
				if (threadIdx.x == 0)
				{
					kprobs[u] = temp;
					dirty[u] = false;
					minCurthresBlock = min(*minCurthres, temp);
				}
			}
			grid.sync();

			if (threadIdx.x == 0)
			{
				if (blockIdx.x == 0)
					InitGlobalBuffer(&globalBuffer1);
				atomicMin((int *)minCurthres, __float_as_int(minCurthresBlock));
			}
			grid.sync();
		}

		{
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				*flag = 0;
			}
			curThres = fmaxf(curThres, *minCurthres);
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (deleted[u] || kprobs[u] > *minCurthres)
					continue;
				GlobalBufferPush(currentBuffer, u);

				inQueue[u] = 1;
			}
			grid.sync();

			if (threadIdx.x == 0 && GetGlobalBufferSize(currentBuffer) > 0)
			{
				atomicExch(flag, 1);
			}
			grid.sync();
		}
		{
			if (threadIdx.x == 0)
			{
				deletedNum = 0;
			}
			__syncthreads();
			while (*flag != 0)
			{
				while (GetGlobalBufferSize(currentBuffer) > 0)
				{
					valNum = GlobalBufferPop(currentBuffer, &value, globalWarpNum);
					if (valNum > 0 && !deleted[value])
					{
						u = value;
						if (laneId == 0)
						{
							result[u] = curThres;
							deleted[u] = true;
							atomicAdd(&deletedNum, valNum);
						}
						__syncwarp();
						for (int j = laneId; j < coreDegs[u]; j += WARP_SIZE)
						{
							v = adj[offs[u] + j];
							if (!deleted[v] && !inQueue[v])
							{
								if (lb[v] > *minCurthres)
									dirty[v] = true;
								else
									PartitionedBufferPushUnique(&globalBuffer2, inQueue, coreDegs, v, degreeThreshold);
							}
						}
					}
				}
				grid.sync();
				int s2 = GetPartitionedBufferSize(&globalBuffer2);

				grid.sync();
				if (s2 <= gridDim.x && s2 >= (gridDim.x >> 6))
				{
					if (blockIdx.x < s2)
					{
						u = PartitionedBufferGet(&globalBuffer2, blockIdx.x);
						if (!deleted[u])
						{
							temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
							if (threadIdx.x == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(&globalBuffer1, u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
						}
					}
					grid.sync();
					if (blockIdx.x == 0 && threadIdx.x == 0)
					{
						InitPartitionedBuffer(&globalBuffer2);
					}
				}
				else if (s2 > globalWarpNum)
				{
					while (true)
					{
						valNum = PartitionedBufferRead(&globalBuffer2, &value);
						if (valNum == 0)
							break;
						u = value;
						if (!deleted[u])
						{
							temp = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
							if (laneId == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(&globalBuffer1, u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
						}
						__syncwarp();
					}
				}
				else
				{
					if (threadIdx.x == 0 && blockIdx.x == 0)
					{
						InitRefactorBuffer(&refactorBuffer);
						InitStoreBuffer(&storeBuffer);
						InitGlobalBuffer(&slowBuffer);
						InitGlobalBuffer(&fastBuffer);
					}
					grid.sync();
					for (int i = globalWarpId; i < s2; i += globalWarpNum)
					{
						u = PartitionedBufferGet(&globalBuffer2, i);
						if (laneId == 0 && !deleted[u])
						{
							if (coreDegs[u] <= splitSize * (BLOCK_SIZE / WARP_SIZE))
							{
								GlobalBufferPush(&fastBuffer, u);
							}
							else
							{
								GlobalBufferPush(&slowBuffer, u);
							}
						}
						__syncwarp();
					}
					grid.sync();
					int ss = GetGlobalBufferSize(&slowBuffer);
					int sf = GetGlobalBufferSize(&fastBuffer);
					grid.sync();
					for (int t = globalWarpId; t < ss; t += globalWarpNum)
					{
						u = slowBuffer.buffer[t];
						SplitNeighbors(u, offs, coreDegs, refactorBuffer, splitSize);
					}
					grid.sync();
					for (int i = blockIdx.x; i < GetGlobalBufferSize(&fastBuffer); i += gridDim.x)
					{
						u = fastBuffer.buffer[i];
						if (!deleted[u])
						{
							temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
							if (threadIdx.x == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(&globalBuffer1, u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
						}
						__syncthreads();
					}
					for (int i = blockIdx.x; i < *(refactorBuffer.tail); i += gridDim.x)
					{
						computeIntermediateKprob(refactorBuffer.nodes[i], k, adj, probs, refactorBuffer.begins[i],
												 refactorBuffer.ends[i], refactorBuffer.indexes[i], deleted, sharedDp, storeBuffer, &storeBufferTail, indexTable);
						__syncthreads();
					}
					grid.sync();
					for (int t = blockIdx.x; t < ss; t += gridDim.x)
					{
						u = slowBuffer.buffer[t];
						temp = mergeInermediareKprob(u, k, storeBuffer, indexTable, sharedDp);
						if (threadIdx.x == 0)
						{
							kprobs[u] = temp;
							if (temp <= *minCurthres)
							{
								GlobalBufferPush(&globalBuffer1, u);
							}
							else
							{
								inQueue[u] = 0;
							}
						}
						__syncthreads();
					}
				}

				grid.sync();

				if (threadIdx.x == 0)
				{
					currentBuffer = &globalBuffer1;
				}

				if (blockIdx.x == 0 && threadIdx.x == 0)
				{
					*flag = GetGlobalBufferSize(&globalBuffer1) > 0;
					InitPartitionedBuffer(&globalBuffer2);
				}
				grid.sync();
			}
			grid.sync();

			if (threadIdx.x == 0 && deletedNum > 0)
			{
				atomicAdd(remain, -deletedNum);
				deletedNum = 0;
			}
			grid.sync();
		}
	}
}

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
										   int groups)
{

	cg::grid_group grid = cg::this_grid();

	extern __shared__ Float sharedDp[];
	__shared__ Float minCurthresWarps[BLOCK_SIZE / WARP_SIZE];
	__shared__ Float minCurthresBlock;
	__shared__ GlobalBuffer *currentBuffer;
	__shared__ int deletedNum;
	__shared__ int storeBufferTail;

	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		*minCurthres = F_ONE;
	}
	if (threadIdx.x == 0)
	{
		currentBuffer = &globalBuffer1;
	}
	grid.sync();

	const int blockSize = (num + gridDim.x - 1) / gridDim.x;
	const int blockLeft = blockIdx.x * blockSize;
	const int blockRight = min(blockLeft + blockSize, num);

	const int warpNum = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int laneId = threadIdx.x % WARP_SIZE;

	const int globalWarpNum = gridDim.x * (blockDim.x / WARP_SIZE);
	const int globalWarpId = blockIdx.x * (blockDim.x / WARP_SIZE) + warpId;

	const int warpSize = (blockRight - blockLeft + warpNum - 1) / warpNum;
	const int warpLeft = blockLeft + warpId * warpSize;
	const int warpRight = min(warpLeft + warpSize, blockRight);

	Float minCurthresThread = F_ONE, temp;
	Float curThres = F_ZERO;
	int u, v, valNum, value;
	const int degreeThreshold = splitSize * (BLOCK_SIZE / WARP_SIZE);

	while (*remain > 0)
	{
		{

			minCurthresThread = F_ONE;
			if (laneId == 0)
			{
				minCurthresWarps[warpId] = F_ONE;
			}
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				*minCurthres = F_ONE;
InitGlobalBuffer(&globalBuffer1);
		InitPartitionedBuffer(&globalBuffer2);
			}

			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (deleted[u])
					continue;
				minCurthresThread = Fmin(minCurthresThread, kprobs[u]);
			}
			__syncwarp();

			for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
			{
				minCurthresThread = Fmin(minCurthresThread, __shfl_down_sync(SHFL_MASK, minCurthresThread, offset));
			}
			if (laneId == 0)
			{
				minCurthresWarps[warpId] = minCurthresThread;
			}
			__syncthreads();

			if (warpId == 0)
			{
				temp = laneId < warpNum ? minCurthresWarps[laneId] : F_ONE;
				for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
				{
					temp = Fmin(temp, __shfl_down_sync(SHFL_MASK, temp, offset));
				}
				if (laneId == 0)
				{
					minCurthresBlock = temp;
				}
			}
			__syncthreads();

			if (threadIdx.x == 0)
			{
				atomicMin((int *)minCurthres, __float_as_int(minCurthresBlock));
			}
			grid.sync();
		}

		{
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (!deleted[u] && dirty[u] && lb[u] <= *minCurthres)
				{
					GlobalBufferPush(&globalBuffer1, u);
				}
			}
			grid.sync();

			for (int i = blockIdx.x; i < GetGlobalBufferSize(&globalBuffer1); i += gridDim.x)
			{
				u = globalBuffer1.buffer[i];
				temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
				if (threadIdx.x == 0)
				{
					kprobs[u] = temp;
					dirty[u] = false;
					minCurthresBlock = min(*minCurthres, temp);
				}
			}
			grid.sync();

			if (threadIdx.x == 0)
			{
				if (blockIdx.x == 0)
					InitGlobalBuffer(&globalBuffer1);
				atomicMin((int *)minCurthres, __float_as_int(minCurthresBlock));
			}
			grid.sync();
		}

		{
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				*flag = 0;
			}
			curThres = fmaxf(curThres, *minCurthres);
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (deleted[u] || kprobs[u] > *minCurthres)
					continue;
				GlobalBufferPush(currentBuffer, u);

				inQueue[u] = 1;
			}
			grid.sync();

			if (threadIdx.x == 0 && GetGlobalBufferSize(currentBuffer) > 0)
			{
				atomicExch(flag, 1);
			}
			grid.sync();
		}
		{
			if (threadIdx.x == 0)
			{
				deletedNum = 0;
			}
			__syncthreads();
			while (*flag != 0)
			{
				while (GetGlobalBufferSize(currentBuffer) > 0)
				{
					valNum = GlobalBufferPop(currentBuffer, &value, globalWarpNum);
					if (valNum > 0 && !deleted[value])
					{
						u = value;
						if (laneId == 0)
						{
							result[u] = curThres;
							deleted[u] = true;
							atomicAdd(&deletedNum, valNum);
						}
						__syncwarp();
						for (int j = laneId; j < coreDegs[u]; j += WARP_SIZE)
						{
							v = adj[offs[u] + j];
							if (!deleted[v] && !inQueue[v])
							{
								if (lb[v] > *minCurthres)
									dirty[v] = true;
								else
									PartitionedBufferPushUnique(&globalBuffer2, inQueue, coreDegs, v, degreeThreshold);
							}
						}
					}
				}
				grid.sync();
				int s2 = GetPartitionedBufferSize(&globalBuffer2);

				grid.sync();
				if (s2 <= gridDim.x && s2 >= (gridDim.x >> 6))
				{
					if (blockIdx.x < s2)
					{
						u = PartitionedBufferGet(&globalBuffer2, blockIdx.x);
						if (!deleted[u])
						{
							temp = computeKprobBlock16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
							if (threadIdx.x == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(&globalBuffer1, u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
						}
					}
					grid.sync();
					if (blockIdx.x == 0 && threadIdx.x == 0)
					{
						InitPartitionedBuffer(&globalBuffer2);
					}
				}
				else if (s2 > globalWarpNum)
				{
					while (true)
					{
						valNum = PartitionedBufferRead(&globalBuffer2, &value);
						if (valNum == 0)
							break;
						u = value;
						if (!deleted[u])
						{
							temp = computeKprob16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
							if (laneId == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(&globalBuffer1, u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
						}
						__syncwarp();
					}
				}
				else
				{
					if (threadIdx.x == 0 && blockIdx.x == 0)
					{
						InitRefactorBuffer(&refactorBuffer);
						InitStoreBuffer(&storeBuffer);
						InitGlobalBuffer(&slowBuffer);
						InitGlobalBuffer(&fastBuffer);
					}
					grid.sync();
					for (int i = globalWarpId; i < s2; i += globalWarpNum)
					{
						u = PartitionedBufferGet(&globalBuffer2, i);
						if (laneId == 0 && !deleted[u])
						{
							if (coreDegs[u] <= splitSize * (BLOCK_SIZE / WARP_SIZE))
							{
								GlobalBufferPush(&fastBuffer, u);
							}
							else
							{
								GlobalBufferPush(&slowBuffer, u);
							}
						}
						__syncwarp();
					}
					grid.sync();
					int ss = GetGlobalBufferSize(&slowBuffer);
					int sf = GetGlobalBufferSize(&fastBuffer);
					grid.sync();
					for (int t = globalWarpId; t < ss; t += globalWarpNum)
					{
						u = slowBuffer.buffer[t];
						SplitNeighbors(u, offs, coreDegs, refactorBuffer, splitSize);
					}
					grid.sync();
					for (int i = blockIdx.x; i < GetGlobalBufferSize(&fastBuffer); i += gridDim.x)
					{
						u = fastBuffer.buffer[i];
						if (!deleted[u])
						{
							temp = computeKprobBlock16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
							if (threadIdx.x == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(&globalBuffer1, u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
						}
						__syncthreads();
					}
					for (int i = blockIdx.x; i < *(refactorBuffer.tail); i += gridDim.x)
					{
						computeIntermediateKprob(refactorBuffer.nodes[i], k, adj, probs, refactorBuffer.begins[i],
												 refactorBuffer.ends[i], refactorBuffer.indexes[i], deleted, sharedDp, storeBuffer, &storeBufferTail, indexTable);
						__syncthreads();
					}
					grid.sync();
					for (int t = blockIdx.x; t < ss; t += gridDim.x)
					{
						u = slowBuffer.buffer[t];
						temp = mergeInermediareKprob(u, k, storeBuffer, indexTable, sharedDp);
						if (threadIdx.x == 0)
						{
							kprobs[u] = temp;
							if (temp <= *minCurthres)
							{
								GlobalBufferPush(&globalBuffer1, u);
							}
							else
							{
								inQueue[u] = 0;
							}
						}
						__syncthreads();
					}
				}

				grid.sync();

				if (threadIdx.x == 0)
				{
					currentBuffer = &globalBuffer1;
				}

				if (blockIdx.x == 0 && threadIdx.x == 0)
				{
					*flag = GetGlobalBufferSize(&globalBuffer1) > 0;
					InitPartitionedBuffer(&globalBuffer2);
				}
				grid.sync();
			}
			grid.sync();

			if (threadIdx.x == 0 && deletedNum > 0)
			{
				atomicAdd(remain, -deletedNum);
				deletedNum = 0;
			}
			grid.sync();
		}
	}
}

