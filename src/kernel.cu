
#include "common.h"
#include <cstdint>

#include <fstream>
#include <string>
#include <sys/stat.h>
#include <cerrno>
#include <cstring>

#include "graph.hpp"
#include "timer_util.hpp"

#include "graph_gpu.h"
#include "uco.h"
#include "refactor.cuh"

using namespace std;

struct ThresholdRecord
{
	uint32_t node_id;
	uint32_t k;
	float threshold;
};

class ThresholdBinaryWriter
{
public:
	ThresholdBinaryWriter() = default;

	bool Open(const char *filePath)
	{
		out_.open(filePath, std::ios::binary | std::ios::trunc);
		return out_.is_open();
	}

	void WriteRecord(uint32_t nodeId, uint32_t k, float threshold)
	{
		ThresholdRecord record{nodeId, k, threshold};
		out_.write(reinterpret_cast<const char *>(&record), sizeof(ThresholdRecord));
	}

private:
	std::ofstream out_;
};

bool EnsureDirectoryExists(const char *dirPath)
{
	struct stat st;
	if (stat(dirPath, &st) == 0)
	{
		return S_ISDIR(st.st_mode);
	}

	if (mkdir(dirPath, 0755) == 0)
	{
		return true;
	}

	if (errno == EEXIST)
	{
		if (stat(dirPath, &st) == 0)
		{
			return S_ISDIR(st.st_mode);
		}
	}

	return false;
}

std::string GetDatasetNameNoExt(const char *inputPath)
{
	std::string path(inputPath);
	size_t slashPos = path.find_last_of("/\\");
	std::string fileName = (slashPos == std::string::npos) ? path : path.substr(slashPos + 1);
	size_t dotPos = fileName.find_last_of('.');
	if (dotPos != std::string::npos && dotPos > 0)
	{
		fileName = fileName.substr(0, dotPos);
	}
	if (fileName.empty())
	{
		fileName = "dataset";
	}
	return fileName;
}

int device;
int groups;
size_t sharedDynamicSize;

void deviceInfo()
{
	CUDA_CHECK(cudaGetDevice(&device));
}

inline int bitFloor(int x)
{
	if (x <= 0)
		return 0;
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
	int numBlocks = 0;
	if (groups <= 1)
		CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, ComputeCurthresByPilling, BLOCK_SIZE, sharedDynamicSize));
	else
		CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, ComputeCurthresByPilling16, BLOCK_SIZE, sharedDynamicSize));

	int sm_count = 0;
	CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
	int maxBlocks = min(numBlocks * sm_count, sm_count);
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
	static_assert(sizeof(ThresholdRecord) == 12, "ThresholdRecord layout must be 12 bytes");

	bool enableWriter = false;
	int positionalIdx = 0;
	std::string positionalArgs[3];

	for (int i = 1; i < argc; ++i)
	{
		if (std::string(argv[i]) == "-w" || std::string(argv[i]) == "--write")
		{
			enableWriter = true;
		}
		else
		{
			if (positionalIdx < 3)
				positionalArgs[positionalIdx++] = argv[i];
		}
	}

	if (positionalIdx < 1)
	{
		pr("Usage: main <graph_file> [device_id] [multiply] [-w|--write]\n");
		return 1;
	}
	using clock = std::chrono::steady_clock;
	int device_id = (positionalIdx > 1) ? std::atoi(positionalArgs[1].c_str()) : 0;
	cudaSetDevice(device_id);

	int multiply = (positionalIdx > 2) ? std::atoi(positionalArgs[2].c_str()) : 32;

	int count = 0;
	cudaGetDeviceCount(&count);
	if (device_id < 0 || device_id >= count)
	{
		std::cerr << "错误：设备号超出范围 (共有 " << count << " 张 GPU)" << std::endl;
		return 1;
	}

	deviceInfo();

	std::string thresholdOutFile;
	ThresholdBinaryWriter writer;
	std::vector<Float> hostResult;

	if (enableWriter)
	{
		if (!EnsureDirectoryExists("results"))
		{
			std::cerr << "Failed to create/access results directory: results" << std::endl;
			return 1;
		}

		thresholdOutFile = "results/" + GetDatasetNameNoExt(positionalArgs[0].c_str()) + ".bin";
	}

	Graph graph(positionalArgs[0].c_str());
	if (enableWriter)
	{
		if (!writer.Open(thresholdOutFile.c_str()))
		{
			std::cerr << "Failed to open threshold output file: " << thresholdOutFile << ", errno=" << errno << " (" << std::strerror(errno) << ")" << std::endl;
			return 1;
		}
		hostResult.resize(graph.vertixNumber, F_ZERO);
	}

	graph.ComputeCore();
	graph.SortCore();

	GraphGpu graphGpu;
	GraphMetaGpu graphMetaGpu;
	Float *temp;

	InitGraphGpu(graphGpu, graph);

	InitGraphMetaGpu(graphMetaGpu, graph);
	MallocRefactor(graphMetaGpu.refactorBuffer, graphMetaGpu.storeBuffer, graphMetaGpu.indexTable, graph, multiply);

	SortByCore(graphGpu, graphMetaGpu);
	CUDA_CHECK(cudaMemcpy(graph.nodes.data(), graphMetaGpu.nodes, graph.vertixNumber * sizeof(int), cudaMemcpyDeviceToHost));

	groups = getGroups(graph.kmax);
	sharedDynamicSize = getSharedDynamicSize(graph.kmax);
	dim3 gridDim(getMaxBlocks(), 1, 1);
	dim3 blockDim(BLOCK_SIZE, 1, 1);

	printf("start tick\n");
	auto t0 = clock::now();

	int splitSize;
	for (int k = graph.kmax; k >= MIN_K; --k)
	{
		printf("current k=%d\n", k);

		sharedDynamicSize = getSharedDynamicSize(k);
		groups = getGroups(k);
		splitSize = k * multiply;

		ClearGraphMetaGpu(graphMetaGpu, graph);
		graphMetaGpu.num = graph.GetCoreGtNum(k);
		graphMetaGpu.storeBuffer.ksize = k;
		gridDim.x = getMaxBlocks();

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

		ConstructIndexTable(graphMetaGpu.indexTable, graphMetaGpu.coreDegs, graph.vertixNumber, splitSize);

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

		graph.Copy2YitaOrder();
#endif

		if (enableWriter)
		{
			CUDA_CHECK(cudaMemcpy(hostResult.data(), graphMetaGpu.result, graph.vertixNumber * sizeof(Float), cudaMemcpyDeviceToHost));
			for (int nodeId = 0; nodeId < graph.vertixNumber; ++nodeId)
			{
				writer.WriteRecord(static_cast<uint32_t>(nodeId), static_cast<uint32_t>(k), static_cast<float>(hostResult[nodeId]));
			}
		}

		temp = graphMetaGpu.lb;
		graphMetaGpu.lb = graphMetaGpu.result;
		graphMetaGpu.result = temp;
	}

	cudaDeviceSynchronize();
	auto t1 = clock::now();
	printf("stop tick\n");
	int us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1e3;
	std::cout << "Total run time is " << us << "ms\n";
	if (enableWriter)
	{
		std::cout << "Threshold binary saved to " << thresholdOutFile << "\n";
	}

	FreeGraphGpu(graphGpu);
	FreeGraphMetaGpu(graphMetaGpu);
	FreeRefactor(graphMetaGpu.refactorBuffer, graphMetaGpu.storeBuffer, graphMetaGpu.indexTable);

#ifdef CHECK_RESULT
	graph.ShowYitaOrder();
#endif

	return 0;
}
