
#include "refactor.cuh"

__device__ void InitRefactorBuffer(RefactorBuffer *buffer)
{
    *(buffer->tail) = 0;
}

__device__ int GetRefactorBufferSize(RefactorBuffer *buffer)
{
    return *(buffer->tail);
}

__device__ bool RefactorBufferPush(RefactorBuffer &buffer, int node, int begin, int end, int index)
{
    int tail;
    do
    {
        tail = *(buffer.tail);
        if (tail >= buffer.size)
        {
            CUDA_INFO("error! refactor buffer out of range");
            return false;
        }
    } while (tail != atomicCAS(buffer.tail, tail, tail + 1));
    buffer.nodes[tail] = node;
    buffer.begins[tail] = begin;
    buffer.ends[tail] = end;
    buffer.indexes[tail] = index;
    return true;
}

__device__ void InitStoreBuffer(StoreBuffer *buffer)
{
    *(buffer->tail) = 0;
}

void MallocRefactor(RefactorBuffer &refactorBuffer, StoreBuffer &storeBuffer, IndexTable &table, Graph &graph, int splitSize)
{
    CUDA_CHECK(cudaMalloc((void **)&table.offsets, (graph.vertixNumber + 1) * sizeof(int)));

    const int warpNum = BLOCK_SIZE / WARP_SIZE;
    int size = 0;
    for (int i = 0; i < graph.vertixNumber; i++)
    {
        size += (graph.offs[i + 1] - graph.offs[i] + splitSize * warpNum - 1) / (splitSize * warpNum);
    }

    CUDA_CHECK(cudaMalloc((void **)&table.indexes, size * sizeof(int)));

    CUDA_CHECK(cudaMalloc((void **)&refactorBuffer.nodes, size * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&refactorBuffer.begins, size * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&refactorBuffer.ends, size * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&refactorBuffer.indexes, size * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&refactorBuffer.tail, sizeof(int)));
    refactorBuffer.size = size;

    CUDA_CHECK(cudaMalloc((void **)&storeBuffer.buffer, graph.adj.size() * sizeof(Float)));
    CUDA_CHECK(cudaMalloc((void **)&storeBuffer.tail, sizeof(int)));
    storeBuffer.size = size;
}

void FreeRefactor(RefactorBuffer &refactorBuffer, StoreBuffer &storeBuffer, IndexTable &table)
{
    CUDA_CHECK(cudaFree(table.indexes));
    CUDA_CHECK(cudaFree(table.offsets));

    CUDA_CHECK(cudaFree(refactorBuffer.nodes));
    CUDA_CHECK(cudaFree(refactorBuffer.begins));
    CUDA_CHECK(cudaFree(refactorBuffer.ends));
    CUDA_CHECK(cudaFree(refactorBuffer.indexes));
    CUDA_CHECK(cudaFree(refactorBuffer.tail));

    CUDA_CHECK(cudaFree(storeBuffer.buffer));
    CUDA_CHECK(cudaFree(storeBuffer.tail));
}

void ConstructIndexTable(IndexTable &indexTable, int *degs, int n, int size)
{
    int *degsCpu = new (std::nothrow) int[n];
    if (degsCpu == nullptr)
    {
        std::cout << "Memory allocation failed for degsCpu." << std::endl;
        return;
    }
    CUDA_CHECK(cudaMemcpy(degsCpu, degs, n * sizeof(int), cudaMemcpyDeviceToHost));

    int *offsets = new (std::nothrow) int[n + 1];
    if (offsets == nullptr)
    {
        std::cout << "Memory allocation failed for degsCpu." << std::endl;
        return;
    }
    offsets[0] = 0;
    const int warpNum = BLOCK_SIZE / WARP_SIZE;
    for (int i = 0; i < n; i++)
    {
        offsets[i + 1] = offsets[i] + (degsCpu[i] + size * warpNum - 1) / (size * warpNum);
    }
    CUDA_CHECK(cudaMemcpy(indexTable.offsets, offsets, (n + 1) * sizeof(int), cudaMemcpyHostToDevice));

    delete[] degsCpu;
    delete[] offsets;
}

__device__ void StoreIntermediateResult(Float *src, int k, StoreBuffer &buffer, int *storeBufferTail, IndexTable &indexTable, int node, int index)
{
    int tail;
    if (threadIdx.x == 0)
    {
        do
        {
            tail = *(buffer.tail);
            // TODO 范围判断有问题
            if (tail >= buffer.size)
            {
                CUDA_INFO("error! refactor buffer out of range");
                return;
            }
        } while (tail != atomicCAS(buffer.tail, tail, tail + 1));
        int left = indexTable.offsets[node];
        indexTable.indexes[left + index] = tail;
        *storeBufferTail = tail;
    }
    __syncthreads();

    tail = *storeBufferTail;

    Float *dst = buffer.buffer + tail * buffer.ksize;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
    {
        dst[i] = src[i];
    }
    __syncthreads();
}

// One warp will deal one node
__device__ void SplitNeighbors(int node, int *offsets, int *coreDegs, RefactorBuffer &refactorBuffer, int size)
{
    const int laneId = threadIdx.x % WARP_SIZE;
    const int warpNum = BLOCK_SIZE / WARP_SIZE;
    size *= warpNum;

    const int groups = (coreDegs[node] + size - 1) / size;
    const int remainder = coreDegs[node] % groups;

    int left = offsets[node];
    int begin, end;
    for (int i = laneId; i < groups; i += WARP_SIZE)
    {
        if (i < remainder)
        {
            begin = left + i * (size + 1);
            end = begin + size + 1;
        }
        else
        {
            begin = left + remainder * (size + 1) + (i - remainder) * size;
            end = begin + size;
        }
        RefactorBufferPush(refactorBuffer, node, begin, end, i);
    }
    __syncwarp();
}

__device__ void ShowIndexTable(IndexTable &indexTable, int n)
{
    if (threadIdx.x % WARP_SIZE != 0)
        return;

    pr("IndexTable is :\n offsets:\n");
    for (int i = 0; i < n; i++)
    {
        pr("%d ", indexTable.offsets[i]);
    }
    pr("\n indexes:\n");
    for (int i = 0; i < indexTable.offsets[n - 1]; ++i)
    {
        pr("%d ", indexTable.indexes[i]);
    }
    pr("\n");
}

__device__ void ShowStoreBuffer(StoreBuffer &buffer)
{
    if (threadIdx.x % WARP_SIZE != 0)
        return;
    pr("StoreBuffer is :\n");
    for (int i = 0; i < *(buffer.tail) * buffer.ksize; ++i)
    {
        pr("%.2f ", buffer.buffer[i]);
    }
    pr("\n");
}
