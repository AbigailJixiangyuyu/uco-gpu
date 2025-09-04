
#include "refactor.cuh"

__device__ void InitRefactorBuffer(RefactorBuffer *buffer)
{
    buffer->tail = 0;
}

__device__ int GetRefactorBufferSize(RefactorBuffer *buffer)
{
    return buffer->tail;
}

__device__ bool RefactorBufferPush(RefactorBuffer *buffer, int node, int begin, int end, int index)
{
    int tail;
    do
    {
        tail = buffer->tail;
        if (tail >= REFACTOR_SIZE)
        {
            CUDA_INFO("error! refactor buffer out of range");
            return false;
        }
    } while (tail != atomicCAS(&buffer->tail, tail, tail + 1));
    buffer->nodes[tail] = node;
    buffer->begins[tail] = begin;
    buffer->ends[tail] = end;
    buffer->indexes[tail] = index;
    return true;
}

__device__ void InitStoreBuffer(StoreBuffer *buffer, int s)
{
    buffer->tail = 0;
    buffer->size = s;
    // pr("buffer size is set to %d\n", buffer->size);
}

void ConstructIndexTable(IndexTable *indexTable, int *degs, int n, int size)
{
    int *degsCpu = new (std::nothrow) int[n];
    if (degsCpu == nullptr)
    {
        std::cout << "Memory allocation failed for degsCpu." << std::endl;
        return; // 或其他错误处理
    }
    CUDA_CHECK(cudaMemcpy(degsCpu, degs, n * sizeof(int), cudaMemcpyDeviceToHost));

    int *offsets = new (std::nothrow) int[n + 1];
    if (offsets == nullptr)
    {
        std::cout << "Memory allocation failed for degsCpu." << std::endl;
        return; // 或其他错误处理
    }
    offsets[0] = 0;
    const int warpNum = BLOCK_SIZE / WARP_SIZE;
    // int
    for (int i = 0; i < n; i++)
    {
        offsets[i + 1] = offsets[i] + (degsCpu[i] + size * warpNum - 1) / (size * warpNum);
        // offsets[i + 1] = offsets[i] + std::max(1, degsCpu[i] / (size * warpNum));
    }
    CUDA_CHECK(cudaMemcpy(indexTable->offsets, offsets, (n + 1) * sizeof(int), cudaMemcpyHostToDevice));

    // int left = 0;
    // int maxx = 0;
    // for (int right = 0; right < n; ++right)
    // {
    //     maxx = std::max(maxx, degsCpu[right]);
    //     if (degsCpu[right] > 0)
    //     {
    //         degsCpu[left] = degsCpu[right];
    //         ++left;
    //     }
    //     // left = std::max(left, degsCpu[right]);
    // }
    // for (int i = 0; i < n; i++)
    // {
    //     pr("degs[%d] = %d, ", i, degsCpu[i]);
    // }
    // int index = left * big;
    // std::nth_element(degsCpu, degsCpu + index, degsCpu + left);
    // long long sum = 0;
    // for (int i = index; i < left; i++)
    //     sum += degsCpu[i];
    // index = sum / (left - index);
    // index = degsCpu[index];
    delete[] degsCpu;
    delete[] offsets;

    // pr("maxDeg=%d, %.2fdeg=%d\n", maxx, big, index);
    // return index;
}

__device__ void StoreIntermediateResult(Float *src, int k, StoreBuffer *buffer, int *storeBufferTail, IndexTable *indexTable, int node, int index)
{
    int tail;
    // const int laneId = threadIdx.x % WARP_SIZE;
    if (threadIdx.x == 0)
    {
        do
        {
            tail = buffer->tail;
            // TODO 范围判断有问题
            if (tail * buffer->size >= STOREBUFFER_SIZE)
            {
                CUDA_INFO("error! refactor buffer out of range");
                pr("tail = %d, size = %d\n", tail, buffer->size);
                return;
            }
        } while (tail != atomicCAS(&buffer->tail, tail, tail + 1));
        int left = indexTable->offsets[node];
        indexTable->indexes[left + index] = tail;
        *storeBufferTail = tail;
    }
    __syncthreads();

    tail = *storeBufferTail;

    Float *dst = buffer->buffer + tail * buffer->size;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
    {
        dst[i] = src[i];
    }
    __syncthreads();
}

// One warp will deal one node
__device__ void SplitNeighbors(int node, int *offsets, int *coreDegs, RefactorBuffer *refactorBuffer, int size)
{
    const int laneId = threadIdx.x % WARP_SIZE;
    const int warpNum = BLOCK_SIZE / WARP_SIZE;
    size *= warpNum;

    const int groups = (coreDegs[node] + size - 1) / size;
    const int base_size = coreDegs[node] / groups;
    const int remainder = coreDegs[node] % groups;

    int left = offsets[node];
    int right = left + coreDegs[node];
    // int index = laneId;
    // int begin = left + index * size;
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
    // while (begin < right)
    // {
    //     end = min(begin + size, right);
    //     RefactorBufferPush(refactorBuffer, node, begin, end, index);
    //     index += WARP_SIZE;
    //     begin += WARP_SIZE * size;
    // }
    __syncwarp();
}

__device__ void ShowIndexTable(IndexTable *indexTable, int n)
{
    if (threadIdx.x % WARP_SIZE != 0)
        return;

    pr("IndexTable is :\n offsets:\n");
    for (int i = 0; i < n; i++)
    {
        pr("%d ", indexTable->offsets[i]);
    }
    pr("\n indexes:\n");
    for (int i = 0; i < indexTable->offsets[n - 1]; ++i)
    {
        pr("%d ", indexTable->indexes[i]);
    }
    pr("\n");
}

__device__ void ShowStoreBuffer(StoreBuffer *buffer)
{
    if (threadIdx.x % WARP_SIZE != 0)
        return;
    pr("StoreBuffer is :\n");
    for (int i = 0; i < buffer->tail * buffer->size; ++i)
    {
        pr("%.2f ", buffer->buffer[i]);
    }
    pr("\n");
}