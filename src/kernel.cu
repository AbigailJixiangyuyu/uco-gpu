
#include "common.h"
#include <fstream>

#include "graph.hpp"
#include "timer_util.hpp"

#include "graph_gpu.h"
#include "uco.h"
#include "refactor.cuh"

using namespace std;

int device;
int groups;
size_t sharedDynamicSize;

void deviceInfo()
{
	CUDA_CHECK(cudaGetDevice(&device));

	// cudaDeviceProp prop;
	// CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

	// std::cout << "Current GPU"<< device << ": " << prop.name << std::endl;
	// pr("Current GPU%d:%s\n", device, prop.name);
	// pr("Max threads per block: %d\n", prop.maxThreadsPerBlock);
	// pr("Max block dimensions: x=%d y=%d z=%d\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
	// pr("Max grid dimensions: x=%d y=%d z=%d\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
	// pr("Ms per clock: %.2f /ms\n", (float)prop.clockRate);
	// pr("Shared memory per block: %d KB\n", prop.sharedMemPerBlock / 1024 / 8);
	// pr("SM Num(Multiprocessors): %d\n", prop.multiProcessorCount);
}

inline int bitFloor(int x)
{
	if (x <= 0)
		return 0; // ������0ֱ�ӷ���0
	unsigned int n = static_cast<unsigned int>(x);
	n |= (n >> 1);
	n |= (n >> 2);
	n |= (n >> 4);
	n |= (n >> 8);
	n |= (n >> 16);
	return n - (n >> 1);
}

int getMaxBlocks()
{
	// return 64;
	int numBlocks = 0;
	if (groups <= 1)
		CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, ComputeCurthresByPilling, BLOCK_SIZE, sharedDynamicSize));
	else
		CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, ComputeCurthresByPilling16, BLOCK_SIZE, sharedDynamicSize));

	int sm_count = 0;
	CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
	int maxBlocks = numBlocks * sm_count;
	// maxBlocks = bitFloor(maxBlocks);
	// maxBlocks = 1;
	// pr("Max cooperative launch blocks: %d\n", maxBlocks);
	return maxBlocks;
}

int getGroups(const int k)
{
	if (k > WARP_SIZE / 2)
		return 1;
	if (WARP_SIZE / 4 < k && k <= WARP_SIZE / 2)
		return 2;
	else if (WARP_SIZE / 8 < k && k <= WARP_SIZE / 4)
		return 4;
	else if (WARP_SIZE / 16 < k && k <= WARP_SIZE / 8)
		return 8;
	else if (WARP_SIZE / 32 < k && k <= WARP_SIZE / 16)
		return 16;
	else if (WARP_SIZE / 32 == k)
		return 32;
	return 1;
}

size_t getSharedDynamicSize(const int k)
{
	return BLOCK_SIZE / WARP_SIZE * (2 * k * groups) * sizeof(Float);
}

int main(int argc, char *argv[])
{
	if (argc < 2)
	{
		pr("Filename required\n");
		return 1;
	}
	using clock = std::chrono::steady_clock;
	int device_id = (argc > 2) ? std::atoi(argv[2]) : 0;
	cudaSetDevice(device_id);

	int multiply = (argc > 3) ? std::atoi(argv[3]) : 32;

	//  检查设备数量
	int count = 0;
	cudaGetDeviceCount(&count);
	if (device_id < 0 || device_id >= count)
	{
		std::cerr << "错误：设备号超出范围 (共有 " << count << " 张 GPU)" << std::endl;
		return 1;
	}

	deviceInfo();

	Graph graph(argv[1]);
	// graph.ShowGraphBreifInfo();

	graph.ComputeCore();
	graph.SortCore();

	GraphGpu graphGpu;
	GraphMetaGpu graphMetaGpu;
	Float *temp;

	int tempKmax = graph.kmax / 2;

	InitGraphGpu(graphGpu, graph);
	// pr("kmax = %d\n", graph.kmax);

	InitGraphMetaGpu(graphMetaGpu, graph);

	// ���� core ֵ����
	SortByCore(graphGpu, graphMetaGpu);
	CUDA_CHECK(cudaMemcpy(graph.nodes.data(), graphMetaGpu.nodes, graph.vertixNumber * sizeof(int), cudaMemcpyDeviceToHost));

	groups = getGroups(graph.kmax);
	sharedDynamicSize = getSharedDynamicSize(graph.kmax);
	dim3 gridDim(getMaxBlocks(), 1, 1);
	dim3 blockDim(BLOCK_SIZE, 1, 1);

	auto t0 = clock::now();

	int splitSize;
	for (int k = graph.kmax; k >= MIN_K; --k)
	{

		sharedDynamicSize = getSharedDynamicSize(k);
		groups = getGroups(k);
		splitSize = k * multiply;

		// if ((k >= 48 && k % 10 == 1) || (k < 48))
		// pr("splitSize = %d\n", splitSize);
		// pr("Current compute k = %d, groups = %d\n", k, groups);

		ClearGraphMetaGpu(graphMetaGpu, graph);
		graphMetaGpu.num = graph.GetCoreGtNum(k);

		void *argsCoumputeCoreDeg[] = {
			&k,
			&graphMetaGpu.num,
			&graphGpu.adj,
			&graphGpu.offs,
			&graphGpu.cores,
			&graphMetaGpu.nodes,
			&graphMetaGpu.coreDegs,
		};
		CUDA_CHECK(cudaLaunchCooperativeKernel((void *)ComputeCoreDeg, gridDim, blockDim, argsCoumputeCoreDeg));

		ConstructIndexTable(graphMetaGpu.indexTable, graphMetaGpu.coreDegs, graph.vertixNumber, splitSize); //, graph.virtual2RealMap.data());

		void *argsComputeAllKprobs[] = {
			&graphMetaGpu.num,
			&k,
			&graphGpu.adj,
			&graphGpu.offs,
			&graphGpu.probs,
			&graphMetaGpu.coreDegs,
			&graphMetaGpu.nodes,
			&graphMetaGpu.deleted,
			&graphMetaGpu.kprobs,
			&groups};
		CUDA_CHECK(cudaLaunchCooperativeKernel((void *)ComputeAllKprobs, gridDim, blockDim, argsComputeAllKprobs, sharedDynamicSize));
		// break;

		CUDA_CHECK(cudaMemset(graphMetaGpu.result, 0, graph.vertixNumber * sizeof(Float)));

		CUDA_CHECK(cudaMemcpy(graphMetaGpu.remain, &graphMetaGpu.num, sizeof(int), cudaMemcpyHostToDevice));
		void *argsComputeCurthresByPilling[] = {
			&graphMetaGpu.num,
			&k,
			&graphGpu.adj,
			&graphGpu.offs,
			&graphGpu.probs,
			&graphMetaGpu.coreDegs,
			&graphMetaGpu.nodes,
			&graphMetaGpu.deleted,
			&graphMetaGpu.inQueue,
			&graphMetaGpu.kprobs,
			&graphMetaGpu.result,
			&graphMetaGpu.lb,
			&graphMetaGpu.dirty,
			&graphMetaGpu.minCurthres,
			&graphMetaGpu.remain,
			&graphMetaGpu.flag,
			&graphMetaGpu.globalBuffer1,
			&graphMetaGpu.globalBuffer2,
			&graphMetaGpu.fastBuffer,
			&graphMetaGpu.slowBuffer,
			&graphMetaGpu.refactorBuffer,
			&graphMetaGpu.storeBuffer,
			&graphMetaGpu.indexTable,
			&splitSize,
			&groups};
		if (groups <= 1)
			CUDA_CHECK(cudaLaunchCooperativeKernel((void *)ComputeCurthresByPilling, gridDim, blockDim, argsComputeCurthresByPilling, sharedDynamicSize));
		else
			CUDA_CHECK(cudaLaunchCooperativeKernel((void *)ComputeCurthresByPilling16, gridDim, blockDim, argsComputeCurthresByPilling, sharedDynamicSize));

#ifdef CHECK_RESULT
		CUDA_CHECK(cudaMemcpy(graph.result.data(), graphMetaGpu.result, graph.vertixNumber * sizeof(Float), cudaMemcpyDeviceToHost));
		// graph.ShowResult(k, false);

		graph.Copy2YitaOrder();
#endif // CHECK_RESULT

		temp = graphMetaGpu.lb;
		graphMetaGpu.lb = graphMetaGpu.result;
		graphMetaGpu.result = temp;

		if (k <= tempKmax)
		{
			gridDim.x = getMaxBlocks();
			tempKmax /= 2;
		}
		// break;
	}

	cudaDeviceSynchronize();
	auto t1 = clock::now();
	int us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e3;
	std::cout << "Total run time is " << us << "ms\n";

	FreeGraphGpu(graphGpu);
	FreeGraphMetaGpu(graphMetaGpu);

#ifdef CHECK_RESULT
	graph.ShowYitaOrder();
#endif // CHECK_RESULT

	return 0;
}