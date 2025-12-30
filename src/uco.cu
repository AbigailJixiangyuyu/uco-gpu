#include "uco.h"

namespace cg = cooperative_groups;

__device__ void blockMergeKprob(int k, Float *sharedDp)
{
	// const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	Float *dp1, *dp2, *temp, p;

	// 同一个 block 内部的合并
	// 2合1
	// pr("merge 2T1");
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
	// if (threadIdx.x == 0)
	// {
	// 	pr("Nodes[]: 2T1\n");
	// 	for (int i = 0; i < 2 * k * 4; ++i)
	// 	{
	// 		pr("%d = %.2f\n", i, sharedDp[i]);
	// 	}
	// 	pr("\n\n");
	// }
	// 四合一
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
	// const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	Float *dp1, *dp2, *temp, p;

	// 同一个 block 内部的合并
	// 2合1
	// pr("merge 2T1");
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
	// if (threadIdx.x == 0)
	// {
	// 	pr("Nodes[]: 2T1\n");
	// 	for (int i = 0; i < 2 * k * 4; ++i)
	// 	{
	// 		pr("%d = %.2f\n", i, sharedDp[i]);
	// 	}
	// 	pr("\n\n");
	// }
	// 四合一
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
	// const int warpId = threadIdx.x / WARP_SIZE;
	// const int groupSize = WARP_SIZE / groups;

	// const int workId = laneId % groupSize;
	// const int groupId = laneId / groupSize;
	// Float *warpSharedDp = sharedDp + warpId * (2 * groups) * k;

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
				// __syncwarp();
				for (int k2 = 0; k2 < k - taskIdx; ++k2)
				{
					atomicAdd(&temp[taskIdx + k2], dp1[taskIdx] * dp2[k2]);
				}
				// __syncwarp();
				dp1[taskIdx] = temp[taskIdx];
			}
		}

		// if (laneId == 0)
		// {
		// 	pr("s=%d:\n", s);
		// 	for (int i = 0; i < 2 * k * groups; ++i)
		// 		pr("wsdp[%d]=%.2f\n", i, warpSharedDp[i]);
		// 	pr("\n");
		// }
	}
	__syncwarp();

	// if (groups == 16)
	// {
	// 	taskGroupId = threadIdx.x / 2;
	// 	taskIdx = threadIdx.x % 2;
	// 	if (taskGroupId < 16)
	// 	{
	// 		dp1 = warpSharedDp + taskGroupId * 2 * k;
	// 		dp2 = dp1 + 8 * 2 * k;
	// 		temp = dp1 + k;
	// 		if (taskIdx < k)
	// 		{
	// 			temp[taskIdx] = F_ZERO;
	// 			__syncwarp(); // ?????
	// 			for (int k2 = 0; k2 < k - taskIdx; ++k2)
	// 			{
	// 				atomicAdd(&temp[taskIdx + k2], dp1[taskIdx] * dp2[k2]);
	// 			}
	// 			__syncwarp();
	// 			dp1[taskIdx] = temp[taskIdx];
	// 		}
	// 	}
	// }

	// 同一个 block 内部的合并
	// 2合1
	// pr("merge 2T1");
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

	// 拿到动态规划空间
	Float *dp1 = sharedDp + warpId * 2 * k;
	Float *dp2 = dp1 + k;

	// 初始化空间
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
	// 开始dp
	const int deg = coreDegs[u], off = offs[u];

	// if (laneId == 0) {
	//	CUDA_INFO("k=%d,u=%d,deg=%d", k, u, deg);
	// }

	for (int i = 0; i < deg; ++i)
	{
		// if (coreDegs[adj[off + i]] <= 0) continue;
		//  考虑点 adj[off+i]
		if (deleted[adj[off + i]])
		{
			// pr("deleted %d", i);
			continue;
		}
		p = probs[off + i];
		pl = F_ONE - p;
		// if (laneId == 0) {
		//	CUDA_INFO("consider k=%d,u=%d,v=%d,p=%.4f", k, u, adj[off+i], p);
		// }
		right = min(i + 1, k - 1);
		for (int j = laneId + 1; j <= right; j += WARP_SIZE)
		{
			dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
			// if (laneId == 0) {
			//	CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i,j,dp2[j]);
			// }
		}
		if (laneId == 0)
		{
			dp2[0] = dp1[0] * pl;
			// CUDA_INFO("dp2[0]=%.4f, dp1[0]=%.4f, pl=%.4f", dp2[0], dp1[0], pl);
			// CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i, 0, dp2[0]);
		}

		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}

	// 求和
	Float sum = F_ZERO;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		sum += dp1[i];
		// CUDA_INFO("k=%d,u=%d,dp[%d]=%.4f", k, u, i, dp1[i]);
	}

	// 规约求和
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

	// 拿到动态规划空间
	Float *dp1 = warpSharedDp + groupId * 2 * k;
	Float *dp2 = dp1 + k;

	// 初始化空间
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
	// 开始dp
	const int deg = coreDegs[u], off = offs[u];

	for (int i = groupId; i < deg; i += groups)
	{
		// if (coreDegs[adj[off + i]] <= 0) continue;
		//  考虑点 adj[off+i]
		if (!deleted[adj[off + i]])
		{
			p = probs[off + i];
			pl = F_ONE - p;
			// if (laneId == 0) {
			//	CUDA_INFO("consider k=%d,u=%d,v=%d,p=%.4f", k, u, adj[off+i], p);
			// }
			right = min(i + 1, k - 1);
			for (int j = workId + 1; j <= right; j += groupSize)
			{
				dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
				// if (laneId == 0) {
				//	CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i,j,dp2[j]);
				// }
			}
			if (workId == 0)
			{
				dp2[0] = dp1[0] * pl;
				// CUDA_INFO("dp2[0]=%.4f, dp1[0]=%.4f, pl=%.4f", dp2[0], dp1[0], pl);
				// CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i, 0, dp2[0]);
			}

			temp = dp1;
			dp1 = dp2;
			dp2 = temp;
		}
	}
	__syncwarp();
	// 移动到指定位置
	dp2 = warpSharedDp + groupId * 2 * k;
	for (int i = workId; i < k; i += groupSize)
		dp2[i] = dp1[i];
	__syncwarp();
	// if (laneId == 0)
	// {
	// 	pr("Node init=%d:\n", u);
	// 	for (int i = 0; i < 2 * k * groups; ++i)
	// 		pr("wsdp[%d]=%.2f\n", i, warpSharedDp[i]);
	// 	pr("\n");
	// }
	warpMergeKprob(k, warpSharedDp, groups);
	dp1 = dp2;

	// 求和
	Float sum = F_ZERO;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		sum += dp1[i];
		// CUDA_INFO("k=%d,u=%d,dp[%d]=%.4f", k, u, i, dp1[i]);
	}

	// 规约求和
	for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
	{
		sum += __shfl_down_sync(SHFL_MASK, sum, offset);
	}
	sum = F_ONE - sum;
	if (sum < F_ZERO)
		sum = F_ZERO;
	sum = roundf(sum * 1e6f) / 1e6f;
	// if (laneId == 0)
	// {
	// 	pr("kprobs[%d]=%.2f\n", u, sum);
	// }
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
	// pr("warp num =%d\n", warpNum);

	// 拿到动态规划空间
	Float *dp1 = sharedDp + warpId * 2 * k;
	Float *dp2 = dp1 + k;

	// 初始化空间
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
	// 开始dp
	const int deg = coreDegs[u], off = offs[u];

	// if (laneId == 0) {
	//	CUDA_INFO("k=%d,u=%d,deg=%d", k, u, deg);
	// }

	for (int i = warpId; i < deg; i += warpNum)
	{
		// if (coreDegs[adj[off + i]] <= 0) continue;
		//  考虑点 adj[off+i]
		if (deleted[adj[off + i]])
		{
			// pr("deleted %d", i);
			continue;
		}
		p = probs[off + i];
		pl = F_ONE - p;
		// if (laneId == 0) {
		//	CUDA_INFO("consider k=%d,u=%d,v=%d,p=%.4f", k, u, adj[off+i], p);
		// }
		right = min(i + 1, k - 1);
		for (int j = laneId + 1; j <= right; j += WARP_SIZE)
		{
			dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
			// if (laneId == 0) {
			//	CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i,j,dp2[j]);
			// }
		}
		if (laneId == 0)
		{
			dp2[0] = dp1[0] * pl;
			// CUDA_INFO("dp2[0]=%.4f, dp1[0]=%.4f, pl=%.4f", dp2[0], dp1[0], pl);
			// CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i, 0, dp2[0]);
		}

		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}
	// 将 dp1 放到指定位置
	dp2 = sharedDp + warpId * 2 * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = dp1[i];
	}
	__syncthreads();

	blockMergeKprob(k, sharedDp);
	dp1 = sharedDp;

	// 求和
	Float sum = F_ZERO;
	if (warpId == 0)
	{
		for (int i = laneId; i < k; i += WARP_SIZE)
		{
			sum += dp1[i];
			// CUDA_INFO("k=%d,u=%d,dp[%d]=%.4f", k, u, i, dp1[i]);
		}

		// 规约求和
		for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
		{
			sum += __shfl_down_sync(SHFL_MASK, sum, offset);
		}
		sum = F_ONE - sum;
		if (sum < F_ZERO)
			sum = F_ZERO;
		sum = roundf(sum * 1e6f) / 1e6f;
	}
	// if (threadIdx.x == 0)
	// {
	// 	pr("kprobs[%d]=%.2f\n", u, sum);
	// }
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
	// const int warpNum = blockDim.x / WARP_SIZE;

	const int groupSize = WARP_SIZE / groups;

	const int workId = threadIdx.x % groupSize;
	const int groupId = threadIdx.x / groupSize;
	const int totalGroups = blockDim.x / groupSize;
	// pr("warp num =%d\n", warpNum);

	// 拿到动态规划空间

	// Float *warpSharedDp = sharedDp + groupId * (2 * groups) * k;
	Float *dp1 = sharedDp + groupId * 2 * k;
	Float *dp2 = dp1 + k;

	// 初始化空间
	if (workId == 0)
		dp1[0] = F_ONE;
	if (workId + 1 < k)
		dp1[workId + 1] = F_ZERO;
	if (workId < k)
		dp2[workId] = F_ZERO;
	__syncwarp();

	Float p, pl, *temp;
	int right;
	// 开始dp
	const int deg = coreDegs[u], off = offs[u];

	// if (laneId == 0) {
	//	CUDA_INFO("k=%d,u=%d,deg=%d", k, u, deg);
	// }

	for (int i = groupId; i < deg; i += totalGroups)
	{
		// if (coreDegs[adj[off + i]] <= 0) continue;
		//  考虑点 adj[off+i]
		if (!deleted[adj[off + i]])
		{
			p = probs[off + i];
			pl = F_ONE - p;
			// if (laneId == 0) {
			//	CUDA_INFO("consider k=%d,u=%d,v=%d,p=%.4f", k, u, adj[off+i], p);
			// }
			right = min(i + 1, k - 1);
			for (int j = workId + 1; j <= right; j += groupSize)
			{
				dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
				// if (laneId == 0) {
				//	CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i,j,dp2[j]);
				// }
			}
			if (workId == 0)
			{
				dp2[0] = dp1[0] * pl;
				// CUDA_INFO("dp2[0]=%.4f, dp1[0]=%.4f, pl=%.4f", dp2[0], dp1[0], pl);
				// CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i, 0, dp2[0]);
			}

			temp = dp1;
			dp1 = dp2;
			dp2 = temp;
		}

		// __syncwarp();
	}
	// 将 dp1 放到指定位置
	dp2 = sharedDp + groupId * 2 * k;
	for (int i = workId; i < k; i += groupSize)
	{
		dp2[i] = dp1[i];
	}
	__syncwarp();
	warpMergeKprob(k, sharedDp + warpId * (2 * groups) * k, groups);
	__syncthreads();
	// // 搬到指定位置
	// dp2 = sharedDp + warpId * 2 * k;
	// dp1 = sharedDp + warpId * (2 * groups) * k;
	// for (int i = laneId; i < k; i += WARP_SIZE)
	// {
	// 	dp2[i] = dp1[i];
	// }
	// __syncthreads();
	blockMergeKprob16(k, sharedDp, groups);
	dp1 = sharedDp;

	// 求和
	Float sum = F_ZERO;
	if (warpId == 0)
	{
		for (int i = laneId; i < k; i += WARP_SIZE)
		{
			sum += dp1[i];
			// CUDA_INFO("k=%d,u=%d,dp[%d]=%.4f", k, u, i, dp1[i]);
		}

		// 规约求和
		for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
		{
			sum += __shfl_down_sync(SHFL_MASK, sum, offset);
		}
		sum = F_ONE - sum;
		if (sum < F_ZERO)
			sum = F_ZERO;
		sum = roundf(sum * 1e6f) / 1e6f;
	}
	// if (threadIdx.x == 0)
	// {
	// 	pr("kprobs[%d]=%.2f\n", u, sum);
	// }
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
										 StoreBuffer *buffer,
										 int *storeBufferTail,
										 IndexTable *indexTable)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int warpNum = BLOCK_SIZE / WARP_SIZE;
	const int size = (end - begin + warpNum - 1) / warpNum;
	begin += size * warpId;
	end = min(end, begin + size);

	// 拿到动态规划空间
	Float *dp1 = sharedDp + warpId * 2 * k;
	Float *dp2 = dp1 + k;

	// 初始化空间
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
	// 开始dp

	for (int i = begin; i < end; ++i)
	{
		if (deleted[adj[i]])
			continue;
		// if (laneId == 0)
		// 	pr("k=%d u=%d v=%d p=%.2f\n", k, u, adj[i], probs[i]);
		p = probs[i];
		pl = F_ONE - p;
		right = min(i + 1, k - 1);
		for (int j = laneId + 1; j <= right; j += WARP_SIZE)
		{
			dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
			// if (laneId == 0) {
			//	CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i,j,dp2[j]);
			// }
		}
		if (laneId == 0)
		{
			dp2[0] = dp1[0] * pl;
			// CUDA_INFO("dp2[0]=%.4f, dp1[0]=%.4f, pl=%.4f", dp2[0], dp1[0], pl);
			// CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i, 0, dp2[0]);
		}

		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}
	// 将 dp1 放到指定位置
	dp2 = sharedDp + warpId * 2 * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = dp1[i];
	}
	__syncthreads();

	blockMergeKprob(k, sharedDp);

	// 此次中间运算完成，存储到全局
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
										   StoreBuffer *buffer,
										   int *storeBufferTail,
										   IndexTable *indexTable,
										   int groups)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int groupSize = WARP_SIZE / groups;

	// const int workId = laneId % groupSize;
	const int groupId = laneId / groupSize;

	Float *warpSharedDp = sharedDp + warpId * (2 * groups) * k;

	// 拿到动态规划空间
	Float *dp1 = warpSharedDp + groupId * 2 * k;
	Float *dp2 = dp1 + k;

	const int totalGroups = BLOCK_SIZE / groupSize;
	const int size = (end - begin + totalGroups - 1) / totalGroups;
	begin += size * groupId;
	end = min(end, begin + size);

	// 初始化空间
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
	// 开始dp

	for (int i = begin; i < end; ++i)
	{
		if (deleted[adj[i]])
			continue;
		// if (laneId == 0)
		// 	pr("k=%d u=%d v=%d p=%.2f\n", k, u, adj[i], probs[i]);
		p = probs[i];
		pl = F_ONE - p;
		right = min(i + 1, k - 1);
		for (int j = laneId + 1; j <= right; j += WARP_SIZE)
		{
			dp2[j] = Fma(dp1[j], pl, dp1[j - 1] * p);
			// if (laneId == 0) {
			//	CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i,j,dp2[j]);
			// }
		}
		if (laneId == 0)
		{
			dp2[0] = dp1[0] * pl;
			// CUDA_INFO("dp2[0]=%.4f, dp1[0]=%.4f, pl=%.4f", dp2[0], dp1[0], pl);
			// CUDA_INFO("consider k=%d,u=%d,v=%d,dp[%d][%d]=%.4f", k, u, adj[off + i], i, 0, dp2[0]);
		}

		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}
	// 将 dp1 放到指定位置
	dp2 = sharedDp + warpId * 2 * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = dp1[i];
	}
	__syncthreads();

	blockMergeKprob(k, sharedDp);

	// 此次中间运算完成，存储到全局
	StoreIntermediateResult(sharedDp, k, buffer, storeBufferTail, indexTable, u, index);
}

__device__ Float mergeInermediareKprob(int u, int k, StoreBuffer *storeBuffer, IndexTable *indexTable, Float *sharedDp)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int warpNum = blockDim.x / WARP_SIZE;

	// 拿到动态规划空间
	Float *dp1 = sharedDp + warpId * 2 * k;
	Float *dp2 = dp1 + k;
	Float *temp;

	// 先把第一块拿过来
	int index = indexTable->indexes[indexTable->offsets[u] + warpId];
	Float *data = storeBuffer->buffer + index * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp1[i] = data[i];
	}
	__syncwarp();

	Float p;
	for (int i = indexTable->offsets[u] + warpId + warpNum; i < indexTable->offsets[u + 1]; i += warpNum)
	{
		index = indexTable->indexes[i];
		data = storeBuffer->buffer + index * k;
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
				// pr("node:%d dp2[%d](%.2f) = %.2f * %.2f\n", u, k1 + k2, dp2[k1 + k2], p, dp1[k2]);
			}
		}
		temp = dp1;
		dp1 = dp2;
		dp2 = temp;
		__syncwarp();
	}
	// 移动到指定位置
	dp2 = sharedDp + warpId * 2 * k;
	for (int i = laneId; i < k; i += WARP_SIZE)
	{
		dp2[i] = dp1[i];
	}
	__syncthreads();

	blockMergeKprob(k, sharedDp);

	dp1 = sharedDp;
	// 求和
	Float sum = F_ZERO;
	if (warpId == 0)
	{
		for (int i = laneId; i < k; i += WARP_SIZE)
		{
			sum += dp1[i];
			// if(blockIdx.x == 0 && threadIdx.x / WARP_SIZE == 0)
			//	CUDA_INFO("k=%d,u=%d,dp[%d]=%.8f,%d", k, u, i, dp1[i], &dp1[i]);
		}

		// if (blockIdx.x == 0 && threadIdx.x / WARP_SIZE == 0) {
		//	pr("tid=%d, krpob[%d] = %.4f\n", threadIdx.x, u, sum);
		// }
		//  规约求和
		for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
		{
			sum += __shfl_down_sync(SHFL_MASK, sum, offset);
		}
		sum = F_ONE - sum;
		if (sum < F_ZERO)
			sum = F_ZERO;
		// if (blockIdx.x == 0 && threadIdx.x == 0) {
		//	CUDA_INFO("k=%d, kprobs[%d]=%.9f, deg=%d", k, u, sum, deg);
		// }
		sum = roundf(sum * 1e6f) / 1e6f;

		// if (laneId == 0)
		// {
		// 	// CUDA_INFO("consider k=%d,u=%d,v=%d,p=%.4f", k, u, adj[i], .1);
		// 	pr("merge %d: ", u);
		// 	Float ttt = 0.0;
		// 	for (int i = 0; i < k; ++i)
		// 	{
		// 		pr("%.2f ", dp1[i]);
		// 		ttt += dp1[i];
		// 	}
		// 	pr("  RES: %.2f  sum:%.2f", ttt, sum);
		// 	pr("\n");
		// }
	}
	// __syncthreads();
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
		// if (groups <= 1)
		p = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
		// else
		// p = computeKprob16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
		if (laneId == 0)
		{
			// CUDA_INFO("kprob[%d]=%.8f",u, p);
			// if (p < 1e-6) deleted[u] = true;
			// else
			kprobs[u] = p;
			// pr("inti kprobs[%d]=%.2f\n", u, p);
		}
		// if (laneId == 0) {
		//	CUDA_INFO("k=%d,kprobs[%d]=%.4f", k, u, p);
		// }
		// break;
	}
}

__global__ void InitVirtual2RealMap(int n,
									int *__restrict__ real2VirtualMap,
									int *__restrict__ virtual2RealMap)
{
	const int warpNum = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int laneId = threadIdx.x % WARP_SIZE;

	// 一个 block 要处理的节点数量
	const int blockSizeN = (n + gridDim.x - 1) / gridDim.x;
	const int blockLeftN = blockIdx.x * blockSizeN;
	const int blockRightN = min(blockLeftN + blockSizeN, n);

	// 一个 warp 要处理的节点数量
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
										 GlobalBuffer *globalBuffer1,
										 GlobalBuffer *globalBuffer2,
										 GlobalBuffer *fastBuffer,
										 GlobalBuffer *slowBuffer,
										 RefactorBuffer *refactorBuffer,
										 StoreBuffer *storeBuffer,
										 IndexTable *indexTable,
										 int splitSize,
										 int groups)
{

	cg::grid_group grid = cg::this_grid();

	extern __shared__ Float sharedDp[];
	__shared__ Float minCurthresWarps[BLOCK_SIZE / WARP_SIZE];
	__shared__ Float minCurthresBlock;
	__shared__ HybridBuffer buffer;
	__shared__ int deletedNum;
	__shared__ int storeBufferTail;
	//__shared__ int deletedNum;

	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		*minCurthres = F_ONE;
		// CUDA_INFO("remain=%d", *remain);
	}
	if (threadIdx.x == 0)
	{
		buffer.gb = globalBuffer1;
	}
	grid.sync();

	// 一个 block 要处理的节点数量
	const int blockSize = (num + gridDim.x - 1) / gridDim.x;
	const int blockLeft = blockIdx.x * blockSize;
	const int blockRight = min(blockLeft + blockSize, num);

	const int warpNum = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int laneId = threadIdx.x % WARP_SIZE;

	const int globalWarpNum = gridDim.x * (blockDim.x / WARP_SIZE);
	const int globalWarpId = blockIdx.x * (blockDim.x / WARP_SIZE) + warpId;

	// 一个 warp 要处理的节点数量
	const int warpSize = (blockRight - blockLeft + warpNum - 1) / warpNum;
	const int warpLeft = blockLeft + warpId * warpSize;
	const int warpRight = min(warpLeft + warpSize, blockRight);

	Float minCurthresThread = F_ONE, temp;
	int u, v, valNum, value;
	// int counter = 0;
#ifdef ONCE_POP4
	int4 value4;
	int *val4Ptr;
	val4Ptr = (int *)&value4;
#endif

	// 去掉过小的点
	{
		if (threadIdx.x == 0)
		{
			deletedNum = 0;
		}
		int deletedNumThread = 0;
		for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
		{
			u = nodes[i];
			if (kprobs[u] == F_ZERO)
			{
				deleted[u] = true;
				deletedNumThread++;
			}
			// CUDA_INFO("kprobs[%d]=%.4f %.4f", u, kprobs[u], minCurthresThread);
		}
		__syncwarp();

		// 当前 warp 内部的求和
		for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
		{
			deletedNumThread += __shfl_down_sync(SHFL_MASK, deletedNumThread, offset);
		}
		if (laneId == 0 && deletedNumThread > 0)
		{
			atomicSub(remain, deletedNumThread);
			// CUDA_INFO("delete num is %d", deletedNumThread);
		}
		grid.sync();
	}

	while (*remain > 0)
	{
		// if (blockIdx.x == 0 && threadIdx.x == 0)
		// 	CUDA_INFO("current remain is %d", *remain);
		// 找到最小的 curthres
		{

			// 初始化各个 thres
			minCurthresThread = F_ONE;
			if (laneId == 0)
			{
				minCurthresWarps[warpId] = F_ONE;
			}
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				*minCurthres = F_ONE;
				// InitHybridBuffer(&buffer);
				InitGlobalBuffer(globalBuffer1);
				InitGlobalBuffer(globalBuffer2);
			}
			if (threadIdx.x == 0)
			{
				InitSharedBuffer(&buffer.sb);
			}

			// 当前线程内部的
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (deleted[u])
					continue;
				minCurthresThread = Fmin(minCurthresThread, kprobs[u]);
				// CUDA_INFO("kprobs[%d]=%.4f %.4f", u, kprobs[u], minCurthresThread);
			}
			// CUDA_INFO("thread=%d, curthres=%.4f", threadIdx.x, minCurthresThread);
			__syncwarp();

			// 当前 warp 内部的 规约求解
			for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
			{
				minCurthresThread = Fmin(minCurthresThread, __shfl_down_sync(SHFL_MASK, minCurthresThread, offset));
			}
			if (laneId == 0)
			{
				minCurthresWarps[warpId] = minCurthresThread;
				// CUDA_INFO("warpId=%d curthres=%.4f", warpId, minCurthresThread);
			}
			__syncthreads();

			// 当前 block 内部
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

			// 找全局
			if (threadIdx.x == 0)
			{
				// 因为都为 +float 的数据，都为 IEEE754标准 直接转为 int 比较
				atomicMin((int *)minCurthres, __float_as_int(minCurthresBlock));
			}
			grid.sync();
			// if (threadIdx.x == 0 && blockIdx.x == 0)
			//	CUDA_INFO("min curthres = %.4f", *minCurthres);
		}

		// 根据 lb 找到需要更新的
		{
			// 取出来
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (!deleted[u] && dirty[u] && lb[u] <= *minCurthres)
				{
					// HybridBufferPush(&buffer, u);
					GlobalBufferPush(globalBuffer1, u);
				}
			}
			grid.sync();

			// 更新 kprob
			for (int i = blockIdx.x; i < GetGlobalBufferSize(globalBuffer1); i += gridDim.x)
			{
				u = globalBuffer1->buffer[i];
				temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
				if (threadIdx.x == 0)
				{
					kprobs[u] = temp;
					dirty[u] = false;
					minCurthresBlock = min(*minCurthres, temp);
				}
			}
			grid.sync();

			// int s1 = GetGlobalBufferSize(globalBuffer1);
			// grid.sync();
			// if (false && s1 <= gridDim.x && s1 >= (gridDim.x >> 6))
			// // if (s1 <= gridDim.x && s1 >= (gridDim.x >> 6))
			// {
			// 	if (blockIdx.x < s1)
			// 	{
			// 		u = globalBuffer2->buffer[blockIdx.x];
			// 		if (!deleted[u])
			// 		{
			// 			// if (threadIdx.x == 0)
			// 			// 	pr("compute %d\n", u);
			// 			temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
			// 			// temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
			// 			if (threadIdx.x == 0)
			// 			{
			// 				kprobs[u] = temp;
			// 				dirty[u] = false;
			// 				minCurthresBlock = min(*minCurthres, temp);
			// 			}
			// 		}
			// 	}
			// 	grid.sync();
			// 	if (blockIdx.x == 0 && threadIdx.x == 0)
			// 	{
			// 		InitGlobalBuffer(globalBuffer2);
			// 	}
			// }
			// else if (s1 > globalWarpNum)
			// {
			// 	while (GetGlobalBufferSize(globalBuffer1) > 0)
			// 	{
			// 		valNum = GlobalBufferPop(globalBuffer1, &value);
			// 		if (valNum > 0)
			// 		{
			// 			u = value;
			// 			if (!deleted[u])
			// 			{
			// 				temp = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
			// 				if (laneId == 0)
			// 				{
			// 					kprobs[u] = temp;
			// 					dirty[u] = false;
			// 					minCurthresBlock = min(*minCurthres, temp);
			// 				}
			// 			}
			// 		}
			// 		__syncwarp();
			// 	}
			// }
			// else
			// {
			// 	if (threadIdx.x == 0 && blockIdx.x == 0)
			// 	{
			// 		InitRefactorBuffer(refactorBuffer);
			// 		InitStoreBuffer(storeBuffer, k);
			// 		InitGlobalBuffer(slowBuffer);
			// 		InitGlobalBuffer(fastBuffer);
			// 	}
			// 	grid.sync();
			// 	for (int i = globalWarpId; i < s1; i += globalWarpNum)
			// 	{
			// 		u = globalBuffer1->buffer[i];
			// 		if (laneId == 0 && !deleted[u])
			// 		{
			// 			if (coreDegs[u] <= splitSize * (BLOCK_SIZE / WARP_SIZE))
			// 			{
			// 				GlobalBufferPush(fastBuffer, u);
			// 			}
			// 			else
			// 			{
			// 				GlobalBufferPush(slowBuffer, u);
			// 			}
			// 		}
			// 		__syncwarp();
			// 	}
			// 	grid.sync();
			// 	int ss = GetGlobalBufferSize(slowBuffer);
			// 	int sf = GetGlobalBufferSize(fastBuffer);
			// 	grid.sync();
			// 	// 取出Q2里的节点更新
			// 	for (int t = globalWarpId; t < ss; t += globalWarpNum)
			// 	{
			// 		u = slowBuffer->buffer[t];
			// 		SplitNeighbors(u, offs, coreDegs, refactorBuffer, splitSize);
			// 	}
			// 	grid.sync();
			// 	// 处理 fast buffer
			// 	for (int i = blockIdx.x; i < GetGlobalBufferSize(fastBuffer); i += gridDim.x)
			// 	{
			// 		u = fastBuffer->buffer[i];
			// 		if (!deleted[u])
			// 		{
			// 			temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
			// 			if (threadIdx.x == 0)
			// 			{
			// 				kprobs[u] = temp;
			// 				dirty[u] = false;
			// 				minCurthresBlock = min(*minCurthres, temp);
			// 			}
			// 		}
			// 		__syncthreads();
			// 	}
			// 	// grid.sync();
			// 	// Q2里的点被分配干净，下面开始运算，首先初始化运算
			// 	for (int i = blockIdx.x; i < refactorBuffer->tail; i += gridDim.x)
			// 	{
			// 		computeIntermediateKprob(refactorBuffer->nodes[i], k, adj, probs, refactorBuffer->begins[i],
			// 								 refactorBuffer->ends[i], refactorBuffer->indexes[i], deleted, sharedDp, storeBuffer, &storeBufferTail, indexTable);
			// 		__syncthreads();
			// 	}
			// 	grid.sync();
			// 	// ShowIndexTable(indexTable, 10);
			// 	// ShowStoreBuffer(storeBuffer);
			// 	// grid.sync();
			// 	// 然后开始合并操作
			// 	for (int t = blockIdx.x; t < ss; t += gridDim.x)
			// 	{
			// 		u = slowBuffer->buffer[t];
			// 		temp = mergeInermediareKprob(u, k, storeBuffer, indexTable, sharedDp);
			// 		if (threadIdx.x == 0)
			// 		{
			// 			kprobs[u] = temp;
			// 			dirty[u] = false;
			// 			minCurthresBlock = min(*minCurthres, temp);
			// 		}
			// 		__syncthreads();
			// 	}
			// }

			// grid.sync();

			// 更新 minCurthres
			// 当前 block 内部
			// if (warpId == 0)
			// {
			// 	temp = laneId < warpNum ? minCurthresWarps[laneId] : F_ONE;
			// 	for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
			// 	{
			// 		temp = Fmin(temp, __shfl_down_sync(SHFL_MASK, temp, offset));
			// 	}
			// 	if (laneId == 0)
			// 	{
			// 		minCurthresBlock = temp;
			// 	}
			// }
			// __syncthreads();

			// 找全局
			if (threadIdx.x == 0)
			{
				if (blockIdx.x == 0)
					InitGlobalBuffer(globalBuffer1);
				// 因为都为 +float 的数据，都为 IEEE754标准 直接转为 int 比较
				atomicMin((int *)minCurthres, __float_as_int(minCurthresBlock));
			}
			grid.sync();
		}

		// 初始化Q1
		{
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				*flag = 0;
				// CUDA_INFO("set");
			}
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (deleted[u] || kprobs[u] > *minCurthres)
					continue;
				HybridBufferPush(&buffer, u);

				inQueue[u] = 1;
				// CUDA_INFO("初始化Q1加入了 %d", u);
				//__syncwarp();
			}
			grid.sync();

			if (threadIdx.x == 0 && GetHybridBufferSize(&buffer) > 0)
			{
				atomicExch(flag, 1);
			}
			grid.sync();
		}
		// if (threadIdx.x == 0) {
		//	CUDA_INFO("queue size = %d", GetHybridBufferSize(&buffer));
		// }
		//  开始剥离
		{
			if (threadIdx.x == 0)
			{
				deletedNum = 0;
			}
			__syncthreads();
			while (*flag != 0)
			{
				while (GetHybridBufferSize(&buffer) > 0)
				{
					valNum = HybridBufferPop(&buffer, &value);
					if (valNum > 0 && !deleted[value])
					{
						// 处理点 u
						u = value;
						if (laneId == 0)
						{
							result[u] = *minCurthres;
							// pr("result[%d]=%.2f\n", u, *minCurthres);
							deleted[u] = true;
							// int oldIdx = atomicAdd(idx, 1);
							// real2VirtualMap[virtual2RealMap[u]] = oldIdx;
							atomicAdd(&deletedNum, valNum);
							// CUDA_INFO("result[%d]=%.4f", u, *minCurthres);
							// CUDA_INFO("delete result[%d]=%.4f", u, *minCurthres);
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
									pushUnique2GlobalBuffer(globalBuffer2, inQueue, v);
								// CUDA_INFO("将点%d的邻居点%d加入到Q2中", u, v);
							}
						}
					}
				}
				// __syncthreads();
				grid.sync();
				if (threadIdx.x == 0)
				{
					buffer.gb = globalBuffer2;
				}
				int s2 = GetGlobalBufferSize(globalBuffer2);

				// if (threadIdx.x == 0)
				// 	CUDA_INFO("s2=%d\n", s2);
				grid.sync();
				// if (false && s2 <= gridDim.x && s2 >= (gridDim.x >> 6))
				if (s2 <= gridDim.x && s2 >= (gridDim.x >> 6))
				{
					if (blockIdx.x < s2)
					{
						u = globalBuffer2->buffer[blockIdx.x];
						if (!deleted[u])
						{
							// if (threadIdx.x == 0)
							// 	pr("compute %d\n", u);
							temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
							if (threadIdx.x == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(globalBuffer1, u);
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
						InitGlobalBuffer(globalBuffer2);
					}
				}
				else if (s2 > globalWarpNum)
				{
					while (GetGlobalBufferSize(globalBuffer2) > 0)
					{
						valNum = GlobalBufferPop(globalBuffer2, &value);
						if (valNum > 0)
						{
							u = value;
							if (!deleted[u])
							{
								// if (groups > 1)
								// temp = computeKprob16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
								// else
								temp = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
								if (laneId == 0)
								{
									kprobs[u] = temp;
									if (temp <= *minCurthres)
									{
										GlobalBufferPush(globalBuffer1, u);
									}
									else
									{
										inQueue[u] = 0;
									}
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
						InitRefactorBuffer(refactorBuffer);
						InitStoreBuffer(storeBuffer, k);
						InitGlobalBuffer(slowBuffer);
						InitGlobalBuffer(fastBuffer);
					}
					grid.sync();
					for (int i = globalWarpId; i < s2; i += globalWarpNum)
					{
						u = globalBuffer2->buffer[i];
						if (laneId == 0 && !deleted[u])
						{
							if (coreDegs[u] <= splitSize * (BLOCK_SIZE / WARP_SIZE))
							{
								GlobalBufferPush(fastBuffer, u);
							}
							else
							{
								GlobalBufferPush(slowBuffer, u);
							}
						}
						__syncwarp();
					}
					grid.sync();
					int ss = GetGlobalBufferSize(slowBuffer);
					int sf = GetGlobalBufferSize(fastBuffer);
					grid.sync();
					// 取出Q2里的节点更新
					for (int t = globalWarpId; t < ss; t += globalWarpNum)
					{
						u = slowBuffer->buffer[t];
						SplitNeighbors(u, offs, coreDegs, refactorBuffer, splitSize);
					}
					grid.sync();
					// 处理 fast buffer
					for (int i = blockIdx.x; i < GetGlobalBufferSize(fastBuffer); i += gridDim.x)
					{
						u = fastBuffer->buffer[i];
						if (!deleted[u])
						{
							temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
							if (threadIdx.x == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(globalBuffer1, u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
						}
						__syncthreads();
					}
					// grid.sync();
					// Q2里的点被分配干净，下面开始运算，首先初始化运算
					for (int i = blockIdx.x; i < refactorBuffer->tail; i += gridDim.x)
					{
						computeIntermediateKprob(refactorBuffer->nodes[i], k, adj, probs, refactorBuffer->begins[i],
												 refactorBuffer->ends[i], refactorBuffer->indexes[i], deleted, sharedDp, storeBuffer, &storeBufferTail, indexTable);
						__syncthreads();
					}
					grid.sync();
					// ShowIndexTable(indexTable, 10);
					// ShowStoreBuffer(storeBuffer);
					// grid.sync();
					// 然后开始合并操作
					for (int t = blockIdx.x; t < ss; t += gridDim.x)
					{
						u = slowBuffer->buffer[t];
						temp = mergeInermediareKprob(u, k, storeBuffer, indexTable, sharedDp);
						if (threadIdx.x == 0)
						{
							kprobs[u] = temp;
							if (temp <= *minCurthres)
							{
								GlobalBufferPush(globalBuffer1, u);
							}
							else
							{
								inQueue[u] = 0;
							}
						}
						__syncthreads();
						// grid.sync();
					}
					// grid.sync();
				}

				grid.sync();

				if (threadIdx.x == 0)
				{
					buffer.gb = globalBuffer1;
				}

				if (blockIdx.x == 0 && threadIdx.x == 0)
				{
					*flag = GetGlobalBufferSize(globalBuffer1) > 0;
					InitGlobalBuffer(globalBuffer2);
				}
				grid.sync();

				// if (threadIdx.x == 0 && GetHybridBufferSize(&buffer) > 0)
				// {
				// 	atomicExch(flag, 1);
				// }
				// grid.sync();
			}
			grid.sync();

			if (threadIdx.x == 0 && deletedNum > 0)
			{
				atomicAdd(remain, -deletedNum);
				// CUDA_INFO("DELETE %d = %d", deletedNum, *remain);
				// if (*remain < 0)
				// 	CUDA_INFO("k=%d, delete %d nodes, after remain is %d", k, deletedNum, *remain);
				deletedNum = 0;
			}
			grid.sync();
		}
		// break;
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
										   GlobalBuffer *globalBuffer1,
										   GlobalBuffer *globalBuffer2,
										   GlobalBuffer *fastBuffer,
										   GlobalBuffer *slowBuffer,
										   RefactorBuffer *refactorBuffer,
										   StoreBuffer *storeBuffer,
										   IndexTable *indexTable,
										   int splitSize,
										   int groups)
{

	cg::grid_group grid = cg::this_grid();

	extern __shared__ Float sharedDp[];
	__shared__ Float minCurthresWarps[BLOCK_SIZE / WARP_SIZE];
	__shared__ Float minCurthresBlock;
	__shared__ HybridBuffer buffer;
	__shared__ int deletedNum;
	__shared__ int storeBufferTail;
	//__shared__ int deletedNum;

	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		*minCurthres = F_ONE;
		// CUDA_INFO("remain=%d", *remain);
	}
	if (threadIdx.x == 0)
	{
		buffer.gb = globalBuffer1;
	}
	grid.sync();

	// 一个 block 要处理的节点数量
	const int blockSize = (num + gridDim.x - 1) / gridDim.x;
	const int blockLeft = blockIdx.x * blockSize;
	const int blockRight = min(blockLeft + blockSize, num);

	const int warpNum = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
	const int warpId = threadIdx.x / WARP_SIZE;
	const int laneId = threadIdx.x % WARP_SIZE;

	const int globalWarpNum = gridDim.x * (blockDim.x / WARP_SIZE);
	const int globalWarpId = blockIdx.x * (blockDim.x / WARP_SIZE) + warpId;

	// 一个 warp 要处理的节点数量
	const int warpSize = (blockRight - blockLeft + warpNum - 1) / warpNum;
	const int warpLeft = blockLeft + warpId * warpSize;
	const int warpRight = min(warpLeft + warpSize, blockRight);

	Float minCurthresThread = F_ONE, temp;
	int u, v, valNum, value;
	// int counter = 0;
#ifdef ONCE_POP4
	int4 value4;
	int *val4Ptr;
	val4Ptr = (int *)&value4;
#endif

	// 去掉过小的点
	{
		if (threadIdx.x == 0)
		{
			deletedNum = 0;
		}
		int deletedNumThread = 0;
		for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
		{
			u = nodes[i];
			if (kprobs[u] == F_ZERO)
			{
				deleted[u] = true;
				deletedNumThread++;
			}
			// CUDA_INFO("kprobs[%d]=%.4f %.4f", u, kprobs[u], minCurthresThread);
		}
		__syncwarp();

		// 当前 warp 内部的求和
		for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
		{
			deletedNumThread += __shfl_down_sync(SHFL_MASK, deletedNumThread, offset);
		}
		if (laneId == 0 && deletedNumThread > 0)
		{
			atomicSub(remain, deletedNumThread);
			// CUDA_INFO("delete num is %d", deletedNumThread);
		}
		grid.sync();
	}

	while (*remain > 0)
	{
		// if (blockIdx.x == 0 && threadIdx.x == 0)
		// 	CUDA_INFO("current remain is %d", *remain);
		// 找到最小的 curthres
		{

			// 初始化各个 thres
			minCurthresThread = F_ONE;
			if (laneId == 0)
			{
				minCurthresWarps[warpId] = F_ONE;
			}
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				*minCurthres = F_ONE;
				// InitHybridBuffer(&buffer);
				InitGlobalBuffer(globalBuffer1);
				InitGlobalBuffer(globalBuffer2);
			}
			if (threadIdx.x == 0)
			{
				InitSharedBuffer(&buffer.sb);
			}

			// 当前线程内部的
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (deleted[u])
					continue;
				minCurthresThread = Fmin(minCurthresThread, kprobs[u]);
				// CUDA_INFO("kprobs[%d]=%.4f %.4f", u, kprobs[u], minCurthresThread);
			}
			// CUDA_INFO("thread=%d, curthres=%.4f", threadIdx.x, minCurthresThread);
			__syncwarp();

			// 当前 warp 内部的 规约求解
			for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
			{
				minCurthresThread = Fmin(minCurthresThread, __shfl_down_sync(SHFL_MASK, minCurthresThread, offset));
			}
			if (laneId == 0)
			{
				minCurthresWarps[warpId] = minCurthresThread;
				// CUDA_INFO("warpId=%d curthres=%.4f", warpId, minCurthresThread);
			}
			__syncthreads();

			// 当前 block 内部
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

			// 找全局
			if (threadIdx.x == 0)
			{
				// 因为都为 +float 的数据，都为 IEEE754标准 直接转为 int 比较
				atomicMin((int *)minCurthres, __float_as_int(minCurthresBlock));
			}
			grid.sync();
			// if (threadIdx.x == 0 && blockIdx.x == 0)
			//	CUDA_INFO("min curthres = %.4f", *minCurthres);
		}

		// 根据 lb 找到需要更新的
		{
			// 取出来
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (!deleted[u] && dirty[u] && lb[u] <= *minCurthres)
				{
					// HybridBufferPush(&buffer, u);
					GlobalBufferPush(globalBuffer1, u);
				}
			}
			grid.sync();

			// 更新 kprob
			for (int i = blockIdx.x; i < GetGlobalBufferSize(globalBuffer1); i += gridDim.x)
			{
				u = globalBuffer1->buffer[i];
				temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
				// temp = computeKprobBlock16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
				if (threadIdx.x == 0)
				{
					kprobs[u] = temp;
					dirty[u] = false;
					minCurthresBlock = min(*minCurthres, temp);
				}
			}
			grid.sync();

			// int s1 = GetGlobalBufferSize(globalBuffer1);
			// grid.sync();
			// if (false && s1 <= gridDim.x && s1 >= (gridDim.x >> 6))
			// // if (s1 <= gridDim.x && s1 >= (gridDim.x >> 6))
			// {
			// 	if (blockIdx.x < s1)
			// 	{
			// 		u = globalBuffer2->buffer[blockIdx.x];
			// 		if (!deleted[u])
			// 		{
			// 			// if (threadIdx.x == 0)
			// 			// 	pr("compute %d\n", u);
			// 			temp = computeKprobBlock16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
			// 			// temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
			// 			if (threadIdx.x == 0)
			// 			{
			// 				kprobs[u] = temp;
			// 				dirty[u] = false;
			// 				minCurthresBlock = min(*minCurthres, temp);
			// 			}
			// 		}
			// 	}
			// 	grid.sync();
			// 	if (blockIdx.x == 0 && threadIdx.x == 0)
			// 	{
			// 		InitGlobalBuffer(globalBuffer2);
			// 	}
			// }
			// else if (s1 > globalWarpNum)
			// {
			// 	while (GetGlobalBufferSize(globalBuffer1) > 0)
			// 	{
			// 		valNum = GlobalBufferPop(globalBuffer1, &value);
			// 		if (valNum > 0)
			// 		{
			// 			u = value;
			// 			if (!deleted[u])
			// 			{
			// 				temp = computeKprob16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
			// 				if (laneId == 0)
			// 				{
			// 					kprobs[u] = temp;
			// 					dirty[u] = false;
			// 					minCurthresBlock = min(*minCurthres, temp);
			// 				}
			// 			}
			// 		}
			// 		__syncwarp();
			// 	}
			// }
			// else
			// {
			// 	if (threadIdx.x == 0 && blockIdx.x == 0)
			// 	{
			// 		InitRefactorBuffer(refactorBuffer);
			// 		InitStoreBuffer(storeBuffer, k);
			// 		InitGlobalBuffer(slowBuffer);
			// 		InitGlobalBuffer(fastBuffer);
			// 	}
			// 	grid.sync();
			// 	for (int i = globalWarpId; i < s1; i += globalWarpNum)
			// 	{
			// 		u = globalBuffer1->buffer[i];
			// 		if (laneId == 0 && !deleted[u])
			// 		{
			// 			if (coreDegs[u] <= splitSize * (BLOCK_SIZE / WARP_SIZE))
			// 			{
			// 				GlobalBufferPush(fastBuffer, u);
			// 			}
			// 			else
			// 			{
			// 				GlobalBufferPush(slowBuffer, u);
			// 			}
			// 		}
			// 		__syncwarp();
			// 	}
			// 	grid.sync();
			// 	int ss = GetGlobalBufferSize(slowBuffer);
			// 	int sf = GetGlobalBufferSize(fastBuffer);
			// 	grid.sync();
			// 	// 取出Q2里的节点更新
			// 	for (int t = globalWarpId; t < ss; t += globalWarpNum)
			// 	{
			// 		u = slowBuffer->buffer[t];
			// 		SplitNeighbors(u, offs, coreDegs, refactorBuffer, splitSize);
			// 	}
			// 	grid.sync();
			// 	// 处理 fast buffer
			// 	for (int i = blockIdx.x; i < GetGlobalBufferSize(fastBuffer); i += gridDim.x)
			// 	{
			// 		u = fastBuffer->buffer[i];
			// 		if (!deleted[u])
			// 		{
			// 			temp = computeKprobBlock16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
			// 			if (threadIdx.x == 0)
			// 			{
			// 				kprobs[u] = temp;
			// 				dirty[u] = false;
			// 				minCurthresBlock = min(*minCurthres, temp);
			// 			}
			// 		}
			// 		__syncthreads();
			// 	}
			// 	// grid.sync();
			// 	// Q2里的点被分配干净，下面开始运算，首先初始化运算
			// 	for (int i = blockIdx.x; i < refactorBuffer->tail; i += gridDim.x)
			// 	{
			// 		computeIntermediateKprob(refactorBuffer->nodes[i], k, adj, probs, refactorBuffer->begins[i],
			// 								 refactorBuffer->ends[i], refactorBuffer->indexes[i], deleted, sharedDp, storeBuffer, &storeBufferTail, indexTable);
			// 		__syncthreads();
			// 	}
			// 	grid.sync();
			// 	// ShowIndexTable(indexTable, 10);
			// 	// ShowStoreBuffer(storeBuffer);
			// 	// grid.sync();
			// 	// 然后开始合并操作
			// 	for (int t = blockIdx.x; t < ss; t += gridDim.x)
			// 	{
			// 		u = slowBuffer->buffer[t];
			// 		temp = mergeInermediareKprob(u, k, storeBuffer, indexTable, sharedDp);
			// 		if (threadIdx.x == 0)
			// 		{
			// 			kprobs[u] = temp;
			// 			dirty[u] = false;
			// 			minCurthresBlock = min(*minCurthres, temp);
			// 		}
			// 		__syncthreads();
			// 	}
			// }

			// grid.sync();

			// 找全局
			if (threadIdx.x == 0)
			{
				if (blockIdx.x == 0)
					InitGlobalBuffer(globalBuffer1);
				// 因为都为 +float 的数据，都为 IEEE754标准 直接转为 int 比较
				atomicMin((int *)minCurthres, __float_as_int(minCurthresBlock));
			}
			grid.sync();
		}

		// 初始化Q1
		{
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				*flag = 0;
				// CUDA_INFO("set");
			}
			for (int i = warpLeft + laneId; i < warpRight; i += WARP_SIZE)
			{
				u = nodes[i];
				if (deleted[u] || kprobs[u] > *minCurthres)
					continue;
				HybridBufferPush(&buffer, u);

				inQueue[u] = 1;
				// CUDA_INFO("初始化Q1加入了 %d", u);
				//__syncwarp();
			}
			grid.sync();

			if (threadIdx.x == 0 && GetHybridBufferSize(&buffer) > 0)
			{
				atomicExch(flag, 1);
			}
			grid.sync();
		}
		// if (threadIdx.x == 0) {
		//	CUDA_INFO("queue size = %d", GetHybridBufferSize(&buffer));
		// }
		//  开始剥离
		{
			if (threadIdx.x == 0)
			{
				deletedNum = 0;
			}
			__syncthreads();
			while (*flag != 0)
			{
				while (GetHybridBufferSize(&buffer) > 0)
				{
					valNum = HybridBufferPop(&buffer, &value);
					if (valNum > 0 && !deleted[value])
					{
						// 处理点 u
						u = value;
						if (laneId == 0)
						{
							result[u] = *minCurthres;
							// pr("result[%d]=%.2f\n", u, *minCurthres);
							deleted[u] = true;
							// int oldIdx = atomicAdd(idx, 1);
							// real2VirtualMap[virtual2RealMap[u]] = oldIdx;
							atomicAdd(&deletedNum, valNum);
							// CUDA_INFO("result[%d]=%.4f", u, *minCurthres);
							// CUDA_INFO("delete result[%d]=%.4f", u, *minCurthres);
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
									pushUnique2GlobalBuffer(globalBuffer2, inQueue, v);
								// CUDA_INFO("将点%d的邻居点%d加入到Q2中", u, v);
							}
						}
					}
				}
				// __syncthreads();
				grid.sync();
				if (threadIdx.x == 0)
				{
					buffer.gb = globalBuffer2;
				}
				int s2 = GetGlobalBufferSize(globalBuffer2);

				// if (threadIdx.x == 0)
				// 	CUDA_INFO("s2=%d\n", s2);
				grid.sync();
				// if (false && s2 <= gridDim.x && s2 >= (gridDim.x >> 6))
				if (s2 <= gridDim.x && s2 >= (gridDim.x >> 6))
				{
					if (blockIdx.x < s2)
					{
						u = globalBuffer2->buffer[blockIdx.x];
						if (!deleted[u])
						{
							// if (threadIdx.x == 0)
							// 	pr("compute %d\n", u);
							temp = computeKprobBlock16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
							// temp = computeKprobBlock(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
							if (threadIdx.x == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(globalBuffer1, u);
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
						InitGlobalBuffer(globalBuffer2);
					}
				}
				else if (s2 > globalWarpNum)
				{
					while (GetGlobalBufferSize(globalBuffer2) > 0)
					{
						valNum = GlobalBufferPop(globalBuffer2, &value);
						if (valNum > 0)
						{
							u = value;
							if (!deleted[u])
							{
								temp = computeKprob16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
								if (laneId == 0)
								{
									kprobs[u] = temp;
									if (temp <= *minCurthres)
									{
										GlobalBufferPush(globalBuffer1, u);
									}
									else
									{
										inQueue[u] = 0;
									}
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
						InitRefactorBuffer(refactorBuffer);
						InitStoreBuffer(storeBuffer, k);
						InitGlobalBuffer(slowBuffer);
						InitGlobalBuffer(fastBuffer);
					}
					grid.sync();
					for (int i = globalWarpId; i < s2; i += globalWarpNum)
					{
						u = globalBuffer2->buffer[i];
						if (laneId == 0 && !deleted[u])
						{
							if (coreDegs[u] <= splitSize * (BLOCK_SIZE / WARP_SIZE))
							{
								GlobalBufferPush(fastBuffer, u);
							}
							else
							{
								GlobalBufferPush(slowBuffer, u);
							}
						}
						__syncwarp();
					}
					grid.sync();
					int ss = GetGlobalBufferSize(slowBuffer);
					int sf = GetGlobalBufferSize(fastBuffer);
					grid.sync();
					// 取出Q2里的节点更新
					for (int t = globalWarpId; t < ss; t += globalWarpNum)
					{
						u = slowBuffer->buffer[t];
						SplitNeighbors(u, offs, coreDegs, refactorBuffer, splitSize);
					}
					grid.sync();
					// 处理 fast buffer
					for (int i = blockIdx.x; i < GetGlobalBufferSize(fastBuffer); i += gridDim.x)
					{
						u = fastBuffer->buffer[i];
						if (!deleted[u])
						{
							temp = computeKprobBlock16(u, k, adj, offs, probs, coreDegs, deleted, sharedDp, groups);
							if (threadIdx.x == 0)
							{
								kprobs[u] = temp;
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(globalBuffer1, u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
						}
						__syncthreads();
					}
					// grid.sync();
					// Q2里的点被分配干净，下面开始运算，首先初始化运算
					for (int i = blockIdx.x; i < refactorBuffer->tail; i += gridDim.x)
					{
						computeIntermediateKprob(refactorBuffer->nodes[i], k, adj, probs, refactorBuffer->begins[i],
												 refactorBuffer->ends[i], refactorBuffer->indexes[i], deleted, sharedDp, storeBuffer, &storeBufferTail, indexTable);
						__syncthreads();
					}
					grid.sync();
					// ShowIndexTable(indexTable, 10);
					// ShowStoreBuffer(storeBuffer);
					// grid.sync();
					// 然后开始合并操作
					for (int t = blockIdx.x; t < ss; t += gridDim.x)
					{
						u = slowBuffer->buffer[t];
						temp = mergeInermediareKprob(u, k, storeBuffer, indexTable, sharedDp);
						if (threadIdx.x == 0)
						{
							kprobs[u] = temp;
							if (temp <= *minCurthres)
							{
								GlobalBufferPush(globalBuffer1, u);
							}
							else
							{
								inQueue[u] = 0;
							}
						}
						__syncthreads();
						// grid.sync();
					}
					// grid.sync();
				}

				grid.sync();

				if (threadIdx.x == 0)
				{
					buffer.gb = globalBuffer1;
				}

				if (blockIdx.x == 0 && threadIdx.x == 0)
				{
					*flag = GetGlobalBufferSize(globalBuffer1) > 0;
					InitGlobalBuffer(globalBuffer2);
				}
				grid.sync();

				// if (threadIdx.x == 0 && GetHybridBufferSize(&buffer) > 0)
				// {
				// 	atomicExch(flag, 1);
				// }
				// grid.sync();
			}
			grid.sync();

			if (threadIdx.x == 0 && deletedNum > 0)
			{
				atomicAdd(remain, -deletedNum);
				// CUDA_INFO("DELETE %d = %d", deletedNum, *remain);
				// if (*remain < 0)
				// 	CUDA_INFO("k=%d, delete %d nodes, after remain is %d", k, deletedNum, *remain);
				deletedNum = 0;
			}
			grid.sync();
		}
		// break;
	}
}
// buffer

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
	// inQueue[value] = 1;
	GlobalBufferPush(buffer, value);
}

__device__ void InitSharedBuffer(SharedBuffer *buffer)
{
	buffer->head = 0;
	buffer->tail = 0;
}

__device__ int GetSharedBufferSize(SharedBuffer *buffer)
{
	int num = buffer->tail - buffer->head;
	// if (threadIdx.x % WARP_SIZE == 0 && num > 0) {
	//	CUDA_INFO("SharedBuffer size = %d", num);
	// }
	return num;
}

__device__ bool SharedBufferPush(SharedBuffer *buffer, int value)
{
	// int pos = atomicAdd(&buffer->tail, 1);
	////CUDA_INFO("cur head=%d tail=%d", buffer->head, pos);
	//// 有空间
	// if (pos - buffer->head < BUFFER_SIZE_SHARED) {
	//	buffer->buffer[pos & BUFFER_MASK_SHARED] = value;
	//	return true;
	// }
	//// 满了回滚
	// atomicSub(&buffer->tail, 1);

	int tail;
	do
	{
		tail = buffer->tail;
		if (tail >= BUFFER_MASK_SHARED)
		{
			return false;
		}
	} while (tail != atomicCAS(&buffer->tail, tail, tail + 1));
	buffer->buffer[tail] = value;
	return false;
}

__device__ int SharedBufferPop(SharedBuffer *buffer, int *value)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	int num = 0;
	if (laneId == 0)
	{
		int tail;
		num = 1;
		do
		{
			tail = buffer->tail;
			if (tail <= 0)
			{
				num = 0;
				break;
			}
		} while (tail != atomicCAS(&buffer->tail, tail, tail - num));
		*value = buffer->buffer[tail - num];
	}
	__syncwarp();

	num = __shfl_sync(SHFL_MASK, num, 0);
	if (num > 0)
	{
		*value = __shfl_sync(SHFL_MASK, *value, 0);
	}

	if (buffer->tail < 0)
	{
		CUDA_INFO("shared error tail =%d", buffer->tail);
	}
	return num;
}

__device__ int SharedBufferPop4(SharedBuffer *buffer, int4 *value)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	int num = 0;
	if (laneId == 0)
	{
		int tail;
		// num = POP4;
		do
		{
			tail = buffer->tail;
			if (tail <= 0)
			{
				num = 0;
				break;
			}

			// 对齐内存
			num = tail % POP4;
			if (num == 0)
				num = POP4;
		} while (tail != atomicCAS(&buffer->tail, tail, tail - num));
		if (num > 0)
		{
			// CUDA_INFO("shared address tail=%d, num=%d, res=%d", tail, num, tail - num);
			*value = reinterpret_cast<int4 *>(&buffer->buffer[tail - num])[0];
		}
	}
	__syncwarp();

	num = __shfl_sync(SHFL_MASK, num, 0);
	if (num > 0)
	{
		value->x = __shfl_sync(SHFL_MASK, value->x, 0);
		value->y = __shfl_sync(SHFL_MASK, value->y, 0);
		value->z = __shfl_sync(SHFL_MASK, value->z, 0);
		value->w = __shfl_sync(SHFL_MASK, value->w, 0);
	}

	return num;
}

__global__ void TestBuffer()
{

	__shared__ SharedBuffer sb;

	int tid = threadIdx.x;
	if (threadIdx.x == 0)
	{
		InitSharedBuffer(&sb);
	}

	if (!SharedBufferPush(&sb, tid))
	{
		printf("block.x=%d thread.x=%d\n", blockIdx.x, threadIdx.x);
	}
	__syncthreads();

	while (GetSharedBufferSize(&sb) > 0)
	{
		// for(int i=0;i<3;i++){
		int num = SharedBufferPop(&sb, &tid);
		if (num == 0)
		{
			printf("no date");
		}
		else
		{
			printf("data=%d\n", tid);
		}
		__syncwarp();
	}
}

// void MallocGlobalBuffer(GlobalBuffer &buffer, int size)
// {
// 	size_t sz = sizeof(size * sizeof(int));
// 	CUDA_CHECK(cudaMalloc((void **)&buffer.buffer, sz));
// 	CUDA_CHECK(cudaMemset(dst.globalBuffer1, 0, sz));
// }

__device__ void InitGlobalBuffer(GlobalBuffer *buffer)
{
	buffer->tail = 0;
}

__device__ int GetGlobalBufferSize(GlobalBuffer *buffer)
{
	return buffer->tail;
}

__device__ bool GlobalBufferPush(GlobalBuffer *buffer, int value)
{
	int tail;
	do
	{
		tail = buffer->tail;
		if (tail >= BUFFER_MASK_GLOBAL)
		{
			CUDA_INFO("Error out of range GlobalBuffer");
			return false;
		}
	} while (tail != atomicCAS(&buffer->tail, tail, tail + 1));
	buffer->buffer[tail] = value;
	return true;
}

__device__ int GlobalBufferPop(GlobalBuffer *buffer, int *value)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	int num = 0;
	if (laneId == 0)
	{
		int tail;
		num = 1;
		do
		{
			tail = buffer->tail;
			if (tail <= 0)
			{
				num = 0;
				break;
			}
		} while (tail != atomicCAS(&buffer->tail, tail, tail - num));
		*value = buffer->buffer[tail - num];
	}
	__syncwarp();

	num = __shfl_sync(SHFL_MASK, num, 0);
	if (num > 0)
	{
		*value = __shfl_sync(SHFL_MASK, *value, 0);
	}

	if (buffer->tail < 0)
	{
		CUDA_INFO("global error tail =%d", buffer->tail);
	}
	return num;
}

__device__ int GlobalBufferPop4(GlobalBuffer *buffer, int4 *value)
{
	const int laneId = threadIdx.x % WARP_SIZE;
	int num = 0;
	if (laneId == 0)
	{
		int tail;
		do
		{
			tail = buffer->tail;
			if (tail <= 0)
			{
				num = 0;
				break;
			}

			// 对齐内存
			num = tail % POP4;
			if (num == 0)
				num = POP4;
		} while (tail != atomicCAS(&buffer->tail, tail, tail - num));
		if (num > 0)
		{
			// CUDA_INFO("global address is %d", tail - num);
			*value = reinterpret_cast<int4 *>(&buffer->buffer[tail - num])[0];
		}
	}
	__syncwarp();

	num = __shfl_sync(SHFL_MASK, num, 0);
	if (num > 0)
	{
		value->x = __shfl_sync(SHFL_MASK, value->x, 0);
		value->y = __shfl_sync(SHFL_MASK, value->y, 0);
		value->z = __shfl_sync(SHFL_MASK, value->z, 0);
		value->w = __shfl_sync(SHFL_MASK, value->w, 0);
	}

	return num;
}

__device__ void InitHybridBuffer(HybridBuffer *buffer)
{
	InitSharedBuffer(&buffer->sb);
	InitGlobalBuffer(buffer->gb);
}

__device__ int inline GetHybridBufferSize(HybridBuffer *buffer)
{
	int num = GetSharedBufferSize(&buffer->sb) + GetGlobalBufferSize(buffer->gb);
	// if (threadIdx.x % WARP_SIZE == 0) {
	//	CUDA_INFO("HybridBuffer size = %d", num);
	// }
	// num = 1;
	return num;
}

__device__ bool HybridBufferPush(HybridBuffer *buffer, int value)
{
	return SharedBufferPush(&buffer->sb, value);
}

__device__ int HybridBufferPop(HybridBuffer *buffer, int *value)
{
	int num = SharedBufferPop(&buffer->sb, value);
	if (num <= 0)
	{
		num = GlobalBufferPop(buffer->gb, value);
		// if (threadIdx.x % WARP_SIZE == 0) {
		//	CUDA_INFO("HybridBufferPop num=%d value=%d", num, *value);
		// }
	}
	return num;
}

__device__ int HybridBufferPop4(HybridBuffer *buffer, int4 *value)
{
	int num = SharedBufferPop4(&buffer->sb, value);
	if (num <= 0)
	{
		num = GlobalBufferPop4(buffer->gb, value);
	}
	return num;
}