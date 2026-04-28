#pragma once

#include "common.h"
#include "graph.hpp"
#include <algorithm>

struct RefactorBuffer
{
    int *nodes;
    int *begins;
    int *ends;
    int *indexes;
    int *tail;
    int size;
};

__device__ void InitRefactorBuffer(RefactorBuffer *buffer);
__device__ int GetRefactorBufferSize(RefactorBuffer *buffer);
__device__ bool RefactorBufferPush(RefactorBuffer &buffer, int node, int begin, int end, int index);

__device__ void SplitNeighbors(int node, int *offsets, int *coreDegs, RefactorBuffer &refactorBuffer, int size);

struct StoreBuffer
{
    Float *buffer;
    int size;
    int ksize;
    int *tail;
};

__device__ void InitStoreBuffer(StoreBuffer *buffer);

__device__ void ShowStoreBuffer(StoreBuffer &buffer);

// TODO 动态分配空间
// This table is on GPU
struct IndexTable
{
    int *offsets;
    int *indexes;
};

void MallocRefactor(RefactorBuffer &refactorBuffer, StoreBuffer &storeBuffer, IndexTable &table, Graph &graph, int splitSize);
void FreeRefactor(RefactorBuffer &refactorBuffer, StoreBuffer &storeBuffer, IndexTable &table);

// 额外返回一个第 big 大的数
void ConstructIndexTable(IndexTable &indexTable, int *degs, int n, int size);

__device__ void ShowIndexTable(IndexTable &indexTable, int n);

__device__ void StoreIntermediateResult(Float *src, int k, StoreBuffer &buffer, int *storeBufferTail, IndexTable &indexTable, int node, int index);
