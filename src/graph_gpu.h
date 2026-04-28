#pragma once

#include "common.h"
#include "graph.hpp"
#include "uco.h"
#include "refactor.cuh"
#include "partitioned_buffer.cuh"

#include <thrust/sort.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <device_launch_parameters.h>

struct GraphGpu
{
	int *offs, *adj; // 图结构
	Float *probs;	 // 边概率

	int *cores; // k-core的运算结果
	int n, kmax;
};

struct GraphMetaGpu
{
	int num; // 总的节点数量

	int *nodes;	   // 当前 k 下含有的节点
	int *coreDegs; // 节点的度数
	bool *deleted; // 标记节点是否删除
	int *inQueue;  // 标记节点是否已经入队Q2

	Float *kprobs; // 记录当前节点的 kprob
	Float *result; // 最终结果 curthres
	Float *lb;	   // 下界，未使用
	bool *dirty;   // 标记脏节点，未使用

	Float *minCurthres; // 最小的 kprob
	int *remain;		// 剩余节点数
	int *flag;			// 判断是否继续循环

	GlobalBuffer globalBuffer1; // 队列 Q1，标记本轮要删除的节点
	PartitionedBuffer globalBuffer2; // 队列 Q2，按度数分区的高度数优先 buffer
	GlobalBuffer fastBuffer;	// 快速队列，无需分割直接算出结果的节点
	GlobalBuffer slowBuffer;	//  慢队列，分割之后计算，再合并的节点

	// 以下三个用于分割使用
	RefactorBuffer refactorBuffer; // 存储 慢队列的分割结果
	StoreBuffer storeBuffer;	   // 存储 每段计算之后的结果
	IndexTable indexTable;		   // 索引表，用于后续合并时寻址
};

void InitGraphGpu(GraphGpu &dst, Graph &src);
void FreeGraphGpu(GraphGpu &graph);

void MallocGlobalBuffer(GlobalBuffer &buffer, int size);
void FreeGlobalBuffer(GlobalBuffer &buffer);
void MallocPartitionedBuffer(PartitionedBuffer &buffer, int size);
void FreePartitionedBuffer(PartitionedBuffer &buffer);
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
