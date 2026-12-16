// Attention over a paged key/value cache, for decoding one token per sequence.
//
// The keys and values of a sequence live in fixed-size blocks scattered through one big pool, so
// they cannot be passed to an ordinary attention routine without first copying them together.
// This kernel follows each sequence's block table instead and reads the cache in place.
//
// Work is split so that one GPU thread block handles one (sequence, query head) pair, and inside
// it one warp handles one cached token at a time: its 32 threads each take D / 32 dimensions.
// Reading a token is then a single contiguous access.
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

namespace {

constexpr int kWarp = 32;
constexpr int kWarps = 4;
constexpr int kThreads = kWarp * kWarps;

__device__ __forceinline__ float warp_sum(float x) {
    for (int step = kWarp / 2; step > 0; step /= 2) x += __shfl_xor_sync(0xffffffff, x, step);
    return x;
}

// Pool layout: [block][kv head][slot in block][dimension].
template <int D>
__global__ void paged_attention(const half* __restrict__ query,   // [batch][heads][D]
                                const half* __restrict__ keys, const half* __restrict__ values,
                                const int* __restrict__ table,    // [batch][table_width]
                                const int* __restrict__ lengths,  // cached tokens, including this one
                                half* __restrict__ out, int heads, int kv_heads, int block_size, int table_width,
                                float scale) {
    constexpr int kPer = D / kWarp;
    const int batch = blockIdx.y, head = blockIdx.x;
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    const int length = lengths[batch];
    const int kv_head = head / (heads / kv_heads);
    const int* blocks = table + size_t(batch) * table_width;

    extern __shared__ float shared[];
    float* partial = shared;                    // [kWarps][D], per-warp sums of values
    float* scores = shared + kWarps * D;        // [length]

    float q[kPer];
    const half* qp = query + (size_t(batch) * heads + head) * D + lane * kPer;
    for (int i = 0; i < kPer; i++) q[i] = __half2float(qp[i]) * scale;

    auto offset = [&](int t) {
        return ((size_t(blocks[t / block_size]) * kv_heads + kv_head) * block_size + t % block_size) * D + lane * kPer;
    };

    // 1. Score every cached token.
    float top = -INFINITY;
    for (int t = warp; t < length; t += kWarps) {
        const half* k = keys + offset(t);
        float s = 0;
        for (int i = 0; i < kPer; i++) s += q[i] * __half2float(k[i]);
        s = warp_sum(s);
        if (lane == 0) scores[t] = s;
        top = fmaxf(top, s);
    }
    if (lane == 0) partial[warp] = top;
    __syncthreads();
    top = fmaxf(fmaxf(partial[0], partial[1]), fmaxf(partial[2], partial[3]));
    __syncthreads();

    // 2. Softmax weights and the weighted sum of values, in the same pass.
    float total = 0, acc[kPer] = {};
    for (int t = warp; t < length; t += kWarps) {
        const float w = __expf(scores[t] - top);
        total += w;
        const half* v = values + offset(t);
        for (int i = 0; i < kPer; i++) acc[i] += w * __half2float(v[i]);
    }

    // 3. Combine the warps. Each warp's total is the same in all its threads.
    for (int i = 0; i < kPer; i++) partial[warp * D + lane * kPer + i] = acc[i];
    __syncthreads();
    if (warp == 0)
        for (int i = 0; i < kPer; i++) {
            float s = 0;
            for (int w = 0; w < kWarps; w++) s += partial[w * D + lane * kPer + i];
            acc[i] = s;
        }
    __syncthreads();
    if (lane == 0) partial[warp] = total;
    __syncthreads();
    total = partial[0] + partial[1] + partial[2] + partial[3];
    if (warp == 0) {
        half* o = out + (size_t(batch) * heads + head) * D + lane * kPer;
        for (int i = 0; i < kPer; i++) o[i] = __float2half(acc[i] / total);
    }
}

torch::Tensor decode_attention(const torch::Tensor& query, const torch::Tensor& keys, const torch::Tensor& values,
                               const torch::Tensor& table, const torch::Tensor& lengths, int64_t max_length) {
    TORCH_CHECK(query.is_cuda() && query.dim() == 3 && keys.dim() == 4, "expected CUDA tensors");
    for (const auto& t : {query, keys, values})
        TORCH_CHECK(t.scalar_type() == torch::kHalf && t.is_contiguous(), "expected contiguous float16 tensors");
    for (const auto& t : {table, lengths})
        TORCH_CHECK(t.scalar_type() == torch::kInt && t.is_contiguous(), "expected contiguous int32 indices");
    const int batch = query.size(0), heads = query.size(1), dim = query.size(2);
    const int kv_heads = keys.size(1), block_size = keys.size(2);
    TORCH_CHECK(heads % kv_heads == 0 && keys.size(3) == dim, "head layout does not match");
    const size_t shared = (size_t(kWarps) * dim + max_length) * sizeof(float);
    TORCH_CHECK(shared <= 48 * 1024, "sequence is too long for shared memory: ", max_length);

    auto out = torch::empty_like(query);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(query.device().index());
    auto launch = [&](auto width) {
        constexpr int D = decltype(width)::value;
        auto kernel = paged_attention<D>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)));
        kernel<<<dim3(heads, batch), kThreads, shared, stream>>>(
            reinterpret_cast<const half*>(query.const_data_ptr<at::Half>()),
            reinterpret_cast<const half*>(keys.const_data_ptr<at::Half>()),
            reinterpret_cast<const half*>(values.const_data_ptr<at::Half>()), table.const_data_ptr<int>(),
            lengths.const_data_ptr<int>(), reinterpret_cast<half*>(out.mutable_data_ptr<at::Half>()), heads, kv_heads,
            block_size, int(table.size(1)), 1.0f / sqrtf(float(D)));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (dim == 64) launch(std::integral_constant<int, 64>{});
    else if (dim == 128) launch(std::integral_constant<int, 128>{});
    else TORCH_CHECK(false, "head size must be 64 or 128, got ", dim);
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("decode_attention", &decode_attention); }
