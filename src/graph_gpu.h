#pragma once

#include "common.h"
#include "graph.hpp"
#include "uco.h"

#include <thrust/sort.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <device_launch_parameters.h>

struct GraphGpu
{
	int *offs, *adj;
	Float *probs;

	int *cores;
	int n, kmax;
};

struct GraphMetaGpu
{
	int num; // 当前考虑 nodes 中前 num 个节点

	int *nodes;
	int *coreDegs;
	bool *deleted;
	int *inQueue;

	Float *kprobs;
	Float *result; // 此次剥离点的 curthres
	Float *lb;
	bool *dirty;

	Float *minCurthres; // 全局最小值
	int *remain;
	int *flag;

	GlobalBuffer *globalBuffer1;
	GlobalBuffer *globalBuffer2;
};

void InitGraphGpu(GraphGpu &dst, Graph &src);
void FreeGraphGpu(GraphGpu &graph);

void InitGraphMetaGpu(GraphMetaGpu &dst, Graph &src);
void FreeGraphMetaGpu(GraphMetaGpu &meta);
void ClearGraphMetaGpu(GraphMetaGpu &dst, Graph &src);

void SortByCore(GraphGpu &graph, GraphMetaGpu &meta);

__global__ void ComputeCoreDeg(int k, int num,
							   int *__restrict__ adj,
							   int *__restrict__ offs,
							   int *__restrict__ cores,
							   int *__restrict__ nodes,
							   int *__restrict__ degs);