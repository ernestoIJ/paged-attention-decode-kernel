#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

constexpr int THREADS = 128;     // threads per block (the shared arrays below are sized from this)
constexpr int PAGE_SIZE = 16;    // tokens per page, fixed so t / PAGE_SIZE and t % PAGE_SIZE are bit operations
constexpr int MIN_CHUNK = 128;   // smallest chunk of tokens worth giving its own block
constexpr int BLOCKS_PER_SM = 4; // how many of these blocks fit on one SM at once (Nsight showed 4 for v3)
constexpr int TARGET_WAVES = 2;  // aim for about two rounds of blocks across the whole GPU

// read 16 bytes (8 FP16 numbers) in one load
__device__ __forceinline__ uint4 load16(const __half* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

// turn 16 loaded bytes into 8 floats
__device__ __forceinline__ void to_float8(uint4 raw, float out[8]) {
    const __half2* pairs = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float2 f = __half22float2(pairs[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

// Same work as v3, but only over tokens [split * chunk, (split + 1) * chunk). Instead of the final answer,
// it saves a partial answer for its chunk: the unnormalized sum acc, plus the max m and sum l it was built with.
template <int HEADS>
__global__ void paged_attention_v4_partial(const __half* query, const __half* key_pile, const __half* value_pile, const int* page_list, const int* seq_lengths, float* partial_acc, float* partial_m, float* partial_l, int num_query_heads, int num_kv_heads, int head_dim, int pages_per_seq, int chunk, int num_splits, float scale) {
    int kv_head = blockIdx.x;  // KV head: this block handles every query head that shares it
    int b = blockIdx.y;        // sequence
    int split = blockIdx.z;    // which chunk of the sequence

    int num_tokens = seq_lengths[b];
    int start = split * chunk;
    int end = min(start + chunk, num_tokens);  // if this chunk starts past the end, the loop below just doesn't run

    int seq_page_list = b * pages_per_seq;
    int first_head = kv_head * HEADS;

    int threads_per_token = head_dim / 8;                  // 8 for head_dim 64, 16 for head_dim 128
    int tokens_per_round = blockDim.x / threads_per_token; // 16 for Qwen, 8 for Llama
    int token_group = threadIdx.x / threads_per_token;     // which token in this round
    int lane = threadIdx.x % threads_per_token;            // which 8-number slice

    // this thread's 8 numbers of every query in the group
    float q[HEADS][8];
    #pragma unroll
    for (int g = 0; g < HEADS; g++) {
        int query_start = (b * num_query_heads + first_head + g) * head_dim;
        to_float8(load16(query + query_start + lane * 8), q[g]);
    }

    // a running softmax for each head
    float m[HEADS];
    float l[HEADS];
    float acc[HEADS][8];
    #pragma unroll
    for (int g = 0; g < HEADS; g++) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            acc[g][i] = 0.0f;
        }
    }

    // one pass over this chunk's keys and values
    for (int round_start = start; round_start < end; round_start += tokens_per_round) {
        int t = round_start + token_group;
        bool valid = t < end;
        uint4 vraw = make_uint4(0, 0, 0, 0);

        float dot[HEADS];
        #pragma unroll
        for (int g = 0; g < HEADS; g++) {
            dot[g] = 0.0f;
        }

        if (valid) {
            int slot = t / PAGE_SIZE;
            int offset = t % PAGE_SIZE;
            long long page = page_list[seq_page_list + slot];
            long long row_start = ((page * num_kv_heads + kv_head) * PAGE_SIZE + offset) * head_dim + lane * 8;

            uint4 kraw = load16(key_pile + row_start);
            vraw = load16(value_pile + row_start);

            float k[8];
            to_float8(kraw, k);
            #pragma unroll
            for (int g = 0; g < HEADS; g++) {
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    dot[g] += q[g][i] * k[i];
                }
            }
        }

        #pragma unroll
        for (int g = 0; g < HEADS; g++) {
            for (int o = threads_per_token / 2; o > 0; o /= 2) {
                dot[g] += __shfl_xor_sync(0xffffffff, dot[g], o);
            }
        }

        if (valid) {
            float v[8];
            to_float8(vraw, v);
            #pragma unroll
            for (int g = 0; g < HEADS; g++) {
                float s = dot[g] * scale;
                float m_new = fmaxf(m[g], s);
                float c = expf(m[g] - m_new);
                float w = expf(s - m_new);
                l[g] = l[g] * c + w;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    acc[g][i] = acc[g][i] * c + w * v[i];
                }
                m[g] = m_new;
            }
        }
    }

    // merge this block's token groups (same as v3)
    __shared__ float s_acc[HEADS * THREADS * 8];
    __shared__ float s_m[HEADS * THREADS];
    __shared__ float s_l[HEADS * THREADS];

    #pragma unroll
    for (int g = 0; g < HEADS; g++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            s_acc[g * THREADS * 8 + threadIdx.x * 8 + i] = acc[g][i];
        }
        if (lane == 0) {
            s_m[g * THREADS + token_group] = m[g];
            s_l[g * THREADS + token_group] = l[g];
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < HEADS * head_dim; idx += blockDim.x) {
        int g = idx / head_dim;
        int d = idx % head_dim;

        float m_all = -INFINITY;
        for (int r = 0; r < tokens_per_round; r++) {
            m_all = fmaxf(m_all, s_m[g * THREADS + r]);
        }

        float l_all = 0.0f;
        float acc_all = 0.0f;
        for (int r = 0; r < tokens_per_round; r++) {
            float m_r = s_m[g * THREADS + r];
            if (m_r == -INFINITY) continue;
            float f = expf(m_r - m_all);
            l_all += s_l[g * THREADS + r] * f;
            acc_all += s_acc[g * THREADS * 8 + r * head_dim + d] * f;
        }

        // save this chunk's partial answer (not divided by l yet: kernel 2 does that after combining chunks)
        int row = b * num_query_heads + first_head + g;  // which (sequence, query head)
        partial_acc[(row * num_splits + split) * head_dim + d] = acc_all;
        if (d == 0) {
            partial_m[row * num_splits + split] = m_all;  // -inf if this chunk had no tokens
            partial_l[row * num_splits + split] = l_all;
        }
    }
}

// Same merge rule as everywhere else: rescale each chunk by exp(its max - overall max), add, divide by l.
__global__ void combine_splits(const float* partial_acc, const float* partial_m, const float* partial_l, __half* output, int num_splits, int head_dim) {
    int row = blockIdx.y * gridDim.x + blockIdx.x;  // (sequence, query head)
    const float* pm = partial_m + row * num_splits;
    const float* pl = partial_l + row * num_splits;

    float m_all = -INFINITY;
    for (int s = 0; s < num_splits; s++) {
        m_all = fmaxf(m_all, pm[s]);
    }

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float l_all = 0.0f;
        float acc_all = 0.0f;
        for (int s = 0; s < num_splits; s++) {
            if (pm[s] == -INFINITY) continue;  // chunk past the end of this sequence
            float f = expf(pm[s] - m_all);
            l_all += pl[s] * f;
            acc_all += partial_acc[(row * num_splits + s) * head_dim + d] * f;
        }
        output[row * head_dim + d] = __float2half(l_all > 0.0f ? acc_all / l_all : 0.0f);
    }
}

torch::Tensor paged_attention_v4_launcher(torch::Tensor query, torch::Tensor key_pile, torch::Tensor value_pile, torch::Tensor page_list, torch::Tensor seq_lengths) {
    int batch_size = query.size(0);
    int num_query_heads = query.size(1);
    int head_dim = query.size(3);
    int num_kv_heads = key_pile.size(1);
    int page_size = key_pile.size(2);
    int pages_per_seq = page_list.size(1);

    TORCH_CHECK(page_size == PAGE_SIZE, "v4 is compiled for pages of ", PAGE_SIZE, " tokens, got ", page_size);
    TORCH_CHECK(num_query_heads % num_kv_heads == 0, "query heads must be a multiple of KV heads");
    int heads = num_query_heads / num_kv_heads;

    int threads_per_token = head_dim / 8;
    TORCH_CHECK(head_dim % 8 == 0 && threads_per_token <= 32 && (threads_per_token & (threads_per_token - 1)) == 0,
                "v4 needs head_dim to be 8, 16, 32, 64, 128 or 256");

    // Aim for about TARGET_WAVES rounds of blocks across the GPU, but never chunks smaller than MIN_CHUNK tokens.
    int max_tokens = pages_per_seq * PAGE_SIZE;
    int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;  // 108 on the A100
    int base_blocks = num_kv_heads * batch_size;                            // what v3 launches
    int target_blocks = sms * BLOCKS_PER_SM * TARGET_WAVES;
    int num_splits = (target_blocks + base_blocks - 1) / base_blocks;
    int max_splits = (max_tokens + MIN_CHUNK - 1) / MIN_CHUNK;
    num_splits = std::max(1, std::min(num_splits, max_splits));
    int chunk = (max_tokens + num_splits - 1) / num_splits;
    chunk = ((chunk + PAGE_SIZE - 1) / PAGE_SIZE) * PAGE_SIZE;  // round up to whole pages
    num_splits = (max_tokens + chunk - 1) / chunk;

    auto float_opts = query.options().dtype(torch::kFloat32);
    torch::Tensor partial_acc = torch::empty({batch_size, num_query_heads, num_splits, head_dim}, float_opts);
    torch::Tensor partial_m = torch::empty({batch_size, num_query_heads, num_splits}, float_opts);
    torch::Tensor partial_l = torch::empty({batch_size, num_query_heads, num_splits}, float_opts);
    torch::Tensor output = torch::empty_like(query);

    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    const __half* query_ptr = reinterpret_cast<const __half*>(query.data_ptr<at::Half>());
    const __half* key_pile_ptr = reinterpret_cast<const __half*>(key_pile.data_ptr<at::Half>());
    const __half* value_pile_ptr = reinterpret_cast<const __half*>(value_pile.data_ptr<at::Half>());
    const int* page_list_ptr = page_list.data_ptr<int>();
    const int* seq_lengths_ptr = seq_lengths.data_ptr<int>();
    float* acc_ptr = partial_acc.data_ptr<float>();
    float* m_ptr = partial_m.data_ptr<float>();
    float* l_ptr = partial_l.data_ptr<float>();

    // kernel 1: one block per (KV head, sequence, chunk)
    dim3 grid1(num_kv_heads, batch_size, num_splits);
    dim3 block1(THREADS, 1, 1);
    switch (heads) {
        case 4:  // Llama-3-8B
            paged_attention_v4_partial<4><<<grid1, block1>>>(
                query_ptr, key_pile_ptr, value_pile_ptr, page_list_ptr, seq_lengths_ptr, acc_ptr, m_ptr, l_ptr,
                num_query_heads, num_kv_heads, head_dim, pages_per_seq, chunk, num_splits, scale);
            break;
        case 7:  // Qwen2.5-0.5B
            paged_attention_v4_partial<7><<<grid1, block1>>>(
                query_ptr, key_pile_ptr, value_pile_ptr, page_list_ptr, seq_lengths_ptr, acc_ptr, m_ptr, l_ptr,
                num_query_heads, num_kv_heads, head_dim, pages_per_seq, chunk, num_splits, scale);
            break;
        default:
            TORCH_CHECK(false, "v4 has no version for ", heads, " query heads per KV head (add a case)");
    }

    // kernel 2: one block per (query head, sequence), one thread per output number
    dim3 grid2(num_query_heads, batch_size, 1);
    combine_splits<<<grid2, head_dim>>>(acc_ptr, m_ptr, l_ptr,
                                        reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
                                        num_splits, head_dim);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v4", &paged_attention_v4_launcher, "Paged attention decode, v4 (split-KV on top of v3)");
}