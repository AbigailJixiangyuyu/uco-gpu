#include "uco.h"

namespace cg = cooperative_groups;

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

__global__ void ComputeAllKprobs(int num, int k,
								 int *__restrict__ adj,
								 int *__restrict__ offs,
								 Float *__restrict__ probs,
								 int *__restrict__ coreDegs,
								 int *__restrict__ nodes,
								 bool *__restrict__ deleted,
								 Float *__restrict__ kprobs)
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
			// CUDA_INFO("kprob[%d]=%.8f",u, p);
			// if (p < 1e-6) deleted[u] = true;
			// else
			kprobs[u] = p;
		}
		// if (laneId == 0) {
		//	CUDA_INFO("k=%d,kprobs[%d]=%.4f", k, u, p);
		// }
		// break;
	}
}

__device__ int computeRestNumber(int num, int *__restrict__ nodes, bool *__restrict__ deleted)
{
	int cnt = 0;
	int laneId = threadIdx.x % WARP_SIZE;
	for (int i = laneId; i < num; i += WARP_SIZE)
	{
		if (!deleted[nodes[i]])
			cnt++;
	}

	for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
	{
		cnt += __shfl_down_sync(SHFL_MASK, cnt, offset);
	}
	return cnt;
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
										 GlobalBuffer *globalBuffer2)
{

	cg::grid_group grid = cg::this_grid();

	extern __shared__ Float sharedDp[];
	__shared__ Float minCurthresWarps[BLOCK_SIZE / WARP_SIZE];
	__shared__ Float minCurthresBlock;
	__shared__ HybridBuffer buffer;
	__shared__ int deletedNum;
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

#ifdef TEST_TIME
	ll findMinCurthres = 0L;
	ll updateLb = 0L;

	ll updateKporbs = 0L;
	ll pushClocks = 0L;
	ll popClocks = 0L;

	clock_t start, end;
	clock_t upLbs, upLbe;

	if (blockIdx.x == 0 && threadIdx.x == 0)
		upLbs = clock();
#endif // TEST_TIME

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
	grid.sync();

	while (*remain > 0)
	{
		// if (blockIdx.x == 0 && threadIdx.x == 0)
		// 	CUDA_INFO("current remain is %d", *remain);
		// 找到最小的 curthres
		{
#ifdef TEST_TIME
			if (blockIdx.x == 0 && threadIdx.x == 0)
				start = clock();
#endif // TEST_TIME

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

#ifdef TEST_TIME
			if (blockIdx.x == 0 && threadIdx.x == 0)
			{
				end = clock();
				findMinCurthres += (ll)(end - start);
			}
#endif // TEST_TIME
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
#ifdef TEST_TIME
					if (threadIdx.x == 0)
						start = clock();
#endif // TEST_TIME
					HybridBufferPush(&buffer, u);
#ifdef TEST_TIME
					if (threadIdx.x == 0)
					{
						end = clock();
						pushClocks += (ll)(end - start);
					}
#endif // TEST_TIME
				}
			}
			grid.sync();

			// 更新 kprob
			while (GetHybridBufferSize(&buffer) > 0)
			{
#ifdef ONCE_POP4
				valNum = HybridBufferPop4(&buffer, &value4);
				if (valNum > 0)
				{
					for (int i = 0; i < valNum; i++)
					{
						u = val4Ptr[i];
						// CUDA_INFO("lb update node %d", u);
						temp = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
						if (laneId == 0)
						{
							kprobs[u] = temp;
							dirty[u] = false;
							minCurthresWarps[warpId] = min(*minCurthres, temp);
						}
					}
				}
#else
				int valNum = HybridBufferPop(&buffer, &value);
				if (valNum > 0)
				{
					u = value;

#ifdef TEST_TIME
					if (threadIdx.x == 0)
						start = clock();
#endif // TEST_TIME
					temp = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);

#ifdef TEST_TIME
					if (threadIdx.x == 0)
					{
						end = clock();
						updateKporbs += (ll)(end - start);
					}
#endif // TEST_TIME
					if (laneId == 0)
					{
						kprobs[u] = temp;
						dirty[u] = false;
						minCurthresWarps[warpId] = min(*minCurthres, temp);
					}
				}
#endif // ONCE_POP4
			}
			grid.sync();

			// 更新 minCurthres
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
#ifdef TEST_TIME
				if (threadIdx.x == 0)
					start = clock();
#endif // TEST_TIME
				HybridBufferPush(&buffer, u);
#ifdef TEST_TIME
				if (threadIdx.x == 0)
				{
					end = clock();
					pushClocks += (ll)(end - start);
				}
#endif // TEST_TIME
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

#ifdef ONCE_POP4
					valNum = HybridBufferPop4(&buffer, &value4);
					if (valNum > 0)
					{
						if (laneId == 0)
						{
							atomicAdd(&deletedNum, valNum);
						}
						for (int i = 0; i < valNum; i++)
						{
							u = val4Ptr[i];
							if (laneId == 0)
							{
								result[u] = *minCurthres;
								deleted[u] = true;
								// CUDA_INFO("result[%d]=%.4f", u, *minCurthres);
							}
							__syncwarp();
							for (int j = laneId; j < coreDegs[u]; j += WARP_SIZE)
							{
								v = adj[offs[u] + j];
								if (!deleted[v])
								{
									if (lb[v] > *minCurthres)
										dirty[v] = true;
									else
										pushUnique2GlobalBuffer(globalBuffer2, inQueue, v);
									// CUDA_INFO("将点%d的邻居点%d加入到Q2中", u, v);
								}
							}
							__syncwarp();
						}
					}
#else
					valNum = HybridBufferPop(&buffer, &value);
					if (valNum > 0)
					{
						// 处理点 u
						u = value;
						if (laneId == 0)
						{
							result[u] = *minCurthres;
							deleted[u] = true;
							atomicAdd(&deletedNum, valNum);
							// CUDA_INFO("result[%d]=%.4f", u, *minCurthres);
						}
						__syncwarp();
						for (int j = laneId; j < coreDegs[u]; j += WARP_SIZE)
						{
							v = adj[offs[u] + j];
							if (!deleted[v])
							{
#ifdef TEST_TIME
								if (threadIdx.x == 0)
									start = clock();
#endif // TEST_TIME

								if (lb[v] > *minCurthres)
									dirty[v] = true;
								else
									pushUnique2GlobalBuffer(globalBuffer2, inQueue, v);
#ifdef TEST_TIME
								if (threadIdx.x == 0)
								{
									end = clock();
									pushClocks += (ll)(end - start);
								}
#endif // TEST_TIME
	   // CUDA_INFO("将点%d的邻居点%d加入到Q2中", u, v);
							}
						}
					}
#endif // ONCE_POP4
				}
				__syncthreads();
				if (threadIdx.x == 0)
				{
					buffer.gb = globalBuffer2;
				}
				grid.sync();

				// 取出Q2里的节点更新
				while (GetHybridBufferSize(&buffer) > 0)
				{

#ifdef ONCE_POP4
					valNum = HybridBufferPop4(&buffer, &value4);
					if (valNum > 0)
					{
						for (int i = 0; i < valNum; ++i)
						{
							u = val4Ptr[i];
							if (deleted[u])
								continue;
							temp = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
							if (laneId == 0)
							{
								kprobs[u] = temp;
								// CUDA_INFO("重新计算点kprobs[%d]=%.4f", u, temp);
								if (temp <= *minCurthres)
								{
									GlobalBufferPush(globalBuffer1, u);
									// CUDA_INFO("重新加入点%d到Q1", u);
								}
								else
								{
									inQueue[u] = 0;
								}
							}
							__syncwarp();
						}
					}
#else
					valNum = HybridBufferPop(&buffer, &value);
					if (valNum > 0)
					{
						u = value;
						if (deleted[u])
							continue;
#ifdef TEST_TIME
						if (threadIdx.x == 0)
							start = clock();
#endif // TEST_TIME
						temp = computeKprob(u, k, adj, offs, probs, coreDegs, deleted, sharedDp);
#ifdef TEST_TIME
						if (threadIdx.x == 0)
						{
							end = clock();
							updateKporbs += (ll)(end - start);
						}
#endif // TEST_TIME
						if (laneId == 0)
						{
							kprobs[u] = temp;
							// CUDA_INFO("重新计算点kprobs[%d]=%.4f", u, temp);
							if (temp <= *minCurthres)
							{
#ifdef TEST_TIME
								if (threadIdx.x == 0)
									start = clock();
#endif // TEST_TIME
								GlobalBufferPush(globalBuffer1, u);
#ifdef TEST_TIME
								if (threadIdx.x == 0)
								{
									end = clock();
									pushClocks += (ll)(end - start);
								}
#endif // TEST_TIME
	   // CUDA_INFO("重新加入点%d到Q1", u);
							}
							else
							{
								inQueue[u] = 0;
							}
						}
						__syncwarp();
					}
#endif // ONCE_POP4

					//__syncthreads();
				}
				__syncthreads();
				if (threadIdx.x == 0)
				{
					buffer.gb = globalBuffer1;
				}

				if (blockIdx.x == 0 && threadIdx.x == 0)
				{
					*flag = false;
				}
				grid.sync();

				if (threadIdx.x == 0 && GetHybridBufferSize(&buffer) > 0)
				{
					atomicExch(flag, 1);
				}
				grid.sync();
			}
			grid.sync();

			if (threadIdx.x == 0 && deletedNum > 0)
			{
				atomicAdd(remain, -deletedNum);
				// CUDA_INFO("DELETE %d = %d", deletedNum, *remain);
				if (*remain < 0)
					CUDA_INFO("k=%d, delete %d nodes, after remain is %d", k, deletedNum, *remain);
				deletedNum = 0;
			}
			grid.sync();
		}
		// break;
		/*counter++;
		if (counter >= 2) break;*/
		// grid.sync();
		// if (blockIdx.x == 0 && warpId == 0) {
		//	int aaa = computeRestNumber(num, nodes, deleted);
		//	if (laneId == 0 && *remain != aaa) {
		//		CUDA_INFO("remain=%d, rest=%d", *remain, aaa);
		//	}
		// }
		// grid.sync();
	}

#ifdef TEST_TIME
	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		upLbe = clock();
		updateLb += (ll)(upLbe - upLbs);

		CUDA_INFO("findmincurthres spend clocks = %lld * 1e6, time = %.2f ms", findMinCurthres / (1000000L), findMinCurthres / CLOCK_RATE);
		// CUDA_INFO("updateLb spend clocks = %lld * 1e6, time = %.2f ms", updateLb / 1000000L, updateLb / CLOCK_RATE);
	}
	grid.sync();
	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		CUDA_INFO("blockIdx=%d, updateKporbs spend clocks=%lld * 1e6, time = %.2f ms", blockIdx.x, updateKporbs / 1000000L, updateKporbs / CLOCK_RATE);
		// grid.sync();
		CUDA_INFO("blockIdx=%d, pushClocks spend clocks=%lld * 1e6, time = %.2f ms", blockIdx.x, pushClocks / 1000000L, pushClocks / CLOCK_RATE);
	}
#endif // TEST_TIME
}

// buffer

__device__ void pushUnique2GlobalBuffer(GlobalBuffer *buffer, int *inQueue, int value)
{
	bool flag;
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
			return false;
		}
	} while (tail != atomicCAS(&buffer->tail, tail, tail + 1));
	buffer->buffer[tail] = value;
	return false;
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

__global__ void SetDelete(int num, bool *deleted, int tick)
{
	// pr("set efesfesfsfesfs");
	const int S = blockDim.x * gridDim.x;
	const int tid = blockDim.x * blockIdx.x + threadIdx.x;
	for (int i = tid; i < num; i += S)
	{
		if (i % 5 < tick)
		{
			// pr("set true");
			deleted[i] = true;
		}
	}
}