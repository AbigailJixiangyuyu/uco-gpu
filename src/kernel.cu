
#include "common.h"
#include <fstream>

#include "graph.hpp"
#include "timer_util.hpp"

#include "graph_gpu.h"
#include "uco.h"
#include "refactor.cuh"

// #include "buffer.cuh"

using namespace std;

int device;
size_t sharedDynamicSize;

void deviceInfo()
{
	// ��ȡ��ǰ�豸 ID
	CUDA_CHECK(cudaGetDevice(&device));

	cudaDeviceProp prop;
	CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

	// ����豸����
	// std::cout << "Current GPU"<< device << ": " << prop.name << std::endl;
	pr("Current GPU%d:%s\n", device, prop.name);
	pr("Max threads per block: %d\n", prop.maxThreadsPerBlock);
	pr("Max block dimensions: x=%d y=%d z=%d\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);
	pr("Max grid dimensions: x=%d y=%d z=%d\n", prop.maxGridSize[0], prop.maxGridSize[1], prop.maxGridSize[2]);
	pr("Ms per clock: %.2f /ms\n", (float)prop.clockRate);
	pr("Shared memory per block: %d KB\n", prop.sharedMemPerBlock / 1024 / 8);
	pr("SM Num(Multiprocessors): %d\n", prop.multiProcessorCount);
}

inline int bitFloor(int x)
{
	// return 1;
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
	CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, ComputeCurthresByPilling, BLOCK_SIZE, sharedDynamicSize));
	int sm_count = 0;
	CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
	int maxBlocks = numBlocks * sm_count;
	// maxBlocks = bitFloor(maxBlocks);
	// maxBlocks = 1;
	pr("Max cooperative launch blocks: %d\n", maxBlocks);
	return maxBlocks;
}

size_t getSharedDynamicSize(const int k)
{
	int groups = 1;
	// if (WARP_SIZE / 4 < k && k <= WARP_SIZE / 2)
	// 	groups = 2;
	// else if (WARP_SIZE / 8 < k && k <= WARP_SIZE / 4)
	// 	groups = 4;
	// else if (WARP_SIZE / 16 < k && k <= WARP_SIZE / 8)
	// 	groups = 8;
	// else if (WARP_SIZE / 32 < k && k <= WARP_SIZE / 16)
	// 	groups = 16;
	// else if (WARP_SIZE / 32 == k)
	// 	groups = 1;
	return BLOCK_SIZE / WARP_SIZE * (2 * k * groups) * sizeof(Float);
}

// д�� vector<vector<Float>> ���ļ�
void writeToFile(const string &filename, const vector<vector<Float>> &data)
{
	ofstream out(filename, ios::binary);
	if (!out)
	{
		cerr << "Failed to open the file " << filename << endl;
		return;
	}

	// д������������
	size_t rows = data.size();
	out.write(reinterpret_cast<const char *>(&rows), sizeof(size_t));
	for (const auto &row : data)
	{
		size_t cols = row.size();
		out.write(reinterpret_cast<const char *>(&cols), sizeof(size_t));
		out.write(reinterpret_cast<const char *>(row.data()), sizeof(Float) * cols);
	}

	out.close();
	std::cout << "Successfully write to" << filename << std::endl;
}

int main()
{
	// dim3 gridDim1(1);
	// dim3 blockDim1(5);
	// cudaLaunchCooperativeKernel(TestBuffer, gridDim1, blockDim1, {});
	// pr("Aaaa");
	// return 0;
	deviceInfo();

	// Graph graph("data/in.txt");
	// Graph graph("data/DBLP.bin");
	Graph graph("data/in2.txt");
	// Graph graph("data/biomine.bin");
	graph.ShowGraphBreifInfo();

	Timer timer(Timer::TimeUnit::MILLISECONDS);

	graph.ComputeCore();
	graph.SortCore();

	GraphGpu graphGpu;
	GraphMetaGpu graphMetaGpu;
	Float *temp;

	pr("kmax = %d\n", graph.kmax);
	graph.kmax = 16;
	int tempKmax = graph.kmax / 2;

	InitGraphGpu(graphGpu, graph);
	// pr("kmax = %d\n", graph.kmax);
	// return 0;
	InitGraphMetaGpu(graphMetaGpu, graph);

	timer.reset();

	// ���� core ֵ����
	SortByCore(graphGpu, graphMetaGpu);
	CUDA_CHECK(cudaMemcpy(graph.nodes.data(), graphMetaGpu.nodes, graph.vertixNumber * sizeof(int), cudaMemcpyDeviceToHost));

	sharedDynamicSize = getSharedDynamicSize(graph.kmax);
	dim3 gridDim(getMaxBlocks(), 1, 1);
	dim3 blockDim(BLOCK_SIZE, 1, 1);

	// int num; // ��¼��ǰ cores[u]>=k �Ľڵ��м���
	int splitSize;
	for (int k = graph.kmax; k >= MIN_K; --k)
	{

		splitSize = k * 32;
		// splitSize = 1;
		if ((k >= 48 && k % 10 == 1) || (k < 48))
			pr("Current compute k = %d\n", k);

		// Step1 ��ȡ��ͼ
		ClearGraphMetaGpu(graphMetaGpu, graph);
		graphMetaGpu.num = graph.GetCoreGtNum(k);
		// if (ttt == 10)
		// 	pr("n= %d\n", graphMetaGpu.num);
		// Step2 ������ͼ����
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

		// pr("k=%d, n=%d, interDeg = %d\n", k, graphMetaGpu.num, interDeg);
		// Step3 ��ʼ�����е� kprob
		void *argsComputeAllKprobs[] = {
			&graphMetaGpu.num,
			&k,
			&graphGpu.adj,
			&graphGpu.offs,
			&graphGpu.probs,
			&graphMetaGpu.coreDegs,
			&graphMetaGpu.nodes,
			&graphMetaGpu.deleted,
			&graphMetaGpu.kprobs};
		CUDA_CHECK(cudaLaunchCooperativeKernel((void *)ComputeAllKprobs, gridDim, blockDim, argsComputeAllKprobs, sharedDynamicSize));

		CUDA_CHECK(cudaMemset(graphMetaGpu.result, 0, graph.vertixNumber * sizeof(Float)));

		// Step4 ͨ�����������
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
			&splitSize};

		CUDA_CHECK(cudaLaunchCooperativeKernel((void *)ComputeCurthresByPilling, gridDim, blockDim, argsComputeCurthresByPilling, sharedDynamicSize));
		// CUDA_CHECK(cudaMemcpy(graph.virtual2RealMap.data(), graphMetaGpu.virtual2RealMap, graph.vertixNumber * sizeof(Float), cudaMemcpyDeviceToHost));

#ifdef CHECK_RESULT
		// �����������
		CUDA_CHECK(cudaMemcpy(graph.result.data(), graphMetaGpu.result, graph.vertixNumber * sizeof(Float), cudaMemcpyDeviceToHost));
		// graph.ShowResult(k, false);

		graph.Copy2YitaOrder();
#endif // CHECK_RESULT

		temp = graphMetaGpu.lb;
		graphMetaGpu.lb = graphMetaGpu.result;
		graphMetaGpu.result = temp;

		if (k <= tempKmax)
		{
			sharedDynamicSize = getSharedDynamicSize(k); // BLOCK_SIZE / WARP_SIZE * 2 * k * sizeof(Float);
			gridDim.x = getMaxBlocks();
			tempKmax /= 2;
		}
		// break;
	}

	cudaDeviceSynchronize();
	timer.stop();
	timer.showInfo();

	FreeGraphGpu(graphGpu);
	FreeGraphMetaGpu(graphMetaGpu);

#ifdef CHECK_RESULT
	graph.ShowYitaOrder();
	// writeToFile("data/gpuResultLb.bin", graph.yitaOrder);
#endif // CHECK_RESULT

	// graph.ShowGraph();
	return 0;
}