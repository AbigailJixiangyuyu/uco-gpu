#pragma once

#include "common.h"
#include <algorithm>

#define REFACTOR_SIZE (1 << 26)
struct RefactorBuffer
{
    int nodes[REFACTOR_SIZE];   // 节点编号
    int begins[REFACTOR_SIZE];  // 起始邻居
    int ends[REFACTOR_SIZE];    // 结尾邻居
    int indexes[REFACTOR_SIZE]; // 该节点的第i段，用于存储到索引表
    int tail;                   // 尾指针，每增加一段+1
};

__device__ void InitRefactorBuffer(RefactorBuffer *buffer);
__device__ int GetRefactorBufferSize(RefactorBuffer *buffer);
__device__ bool RefactorBufferPush(RefactorBuffer *buffer, int node, int begin, int end, int index);

__device__ void SplitNeighbors(int node, int *offsets, int *coreDegs, RefactorBuffer *refactorBuffer, int size);

#define STOREBUFFER_SIZE (1 << 24)
struct StoreBuffer
{
    Float buffer[STOREBUFFER_SIZE]; // 存储空间
    int size;                       // == k, 中间结果每段大小
    int tail;                       // 尾指针，标记第 tail 段
};

__device__ void InitStoreBuffer(StoreBuffer *buffer, int s);

__device__ void ShowStoreBuffer(StoreBuffer *buffer);

// TODO 动态分配空间
// This table is on GPU
#define MAXN (1 << 24) // 最大节点数
#define MAXE (1 << 26) // 最大边数
struct IndexTable
{
    int offsets[MAXN]; // 第 i 号节点的索引位置(类似存储图结构的offs)
    int indexes[MAXE]; // 索引的存储空间(类似存储图结构的adjs)
};

// 额外返回一个第 big 大的数
void ConstructIndexTable(IndexTable *indexTable, int *degs, int n, int size, int *virtual2RealMap);

__device__ void ShowIndexTable(IndexTable *indexTable, int n);

__device__ void StoreIntermediateResult(Float *src, int k, StoreBuffer *buffer, int *storeBufferTail, IndexTable *indexTable, int node, int index);
