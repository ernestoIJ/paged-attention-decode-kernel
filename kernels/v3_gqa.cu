#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cmath>

constexpr int THREADS = 128;   // threads per block (the shared arrays below are sized from this)
constexpr int PAGE_SIZE = 16;  // tokens per page. Fixed at compile time so t / PAGE_SIZE and t % PAGE_SIZE
                               // become fast bit operations instead of slow integer divisions.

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

// HEADS = query heads that share one KV head (4 for Llama-3-8B, 7 for Qwen2.5-0.5B).
// It's a template parameter so the per-head arrays below have a fixed size and stay in registers.
template <int HEADS>
__global__ void paged_attention_v3(const __half* query, const __half* key_pile, const __half* value_pile, const int* page_list, const int* seq_lengths, __half* output, int num_query_heads, int num_kv_heads, int head_dim, int pages_per_seq, float scale) {
    int b = blockIdx.y;        // sequence
    int kv_head = blockIdx.x;  // KV head: this block handles every query head that shares it

    int num_tokens = seq_lengths[b];
    int seq_page_list = b * pages_per_seq;
    int first_head = kv_head * HEADS;  // query heads first_head .. first_head + HEADS - 1 (same pairing as repeat_interleave)

    // A small group of threads shares each token. Each thread handles 8 of the head_dim numbers.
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
    float m[HEADS];        // biggest score so far
    float l[HEADS];        // running sum of exp(score - m)
    float acc[HEADS][8];   // running weighted sum of this thread's 8 value numbers
    #pragma unroll
    for (int g = 0; g < HEADS; g++) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            acc[g][i] = 0.0f;
        }
    }

    // one pass over the keys and values, round by round so every thread reaches the shuffle
    for (int round_start = 0; round_start < num_tokens; round_start += tokens_per_round) {
        int t = round_start + token_group;
        bool valid = t < num_tokens;  // the last round can run past the end
        uint4 vraw = make_uint4(0, 0, 0, 0);

        float dot[HEADS];
        #pragma unroll
        for (int g = 0; g < HEADS; g++) {
            dot[g] = 0.0f;
        }

        if (valid) {
            int slot = t / PAGE_SIZE;    // which entry in this sequence's page list
            int offset = t % PAGE_SIZE;  // which row inside that page
            long long page = page_list[seq_page_list + slot];
            // keys and values sit at the same position in their piles
            long long row_start = ((page * num_kv_heads + kv_head) * PAGE_SIZE + offset) * head_dim + lane * 8;

            // start BOTH reads before using either, so they're in flight at the same time
            uint4 kraw = load16(key_pile + row_start);  // the key is read ONCE...
            vraw = load16(value_pile + row_start);      // ...and so is the value

            float k[8];
            to_float8(kraw, k);
            #pragma unroll
            for (int g = 0; g < HEADS; g++) {  // the key is used by every head in the group
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    dot[g] += q[g][i] * k[i];
                }
            }
        }

        // add up each head's partial dot products across the group, register to register
        #pragma unroll
        for (int g = 0; g < HEADS; g++) {
            for (int o = threads_per_token / 2; o > 0; o /= 2) {
                dot[g] += __shfl_xor_sync(0xffffffff, dot[g], o);
            }
        }

        if (valid) {
            float v[8];
            to_float8(vraw, v);  // the value arrived while the scores were being worked out
            #pragma unroll
            for (int g = 0; g < HEADS; g++) {
                float s = dot[g] * scale;
                float m_new = fmaxf(m[g], s);
                float c = expf(m[g] - m_new);  // correction for the old totals (0 on the first token)
                float w = expf(s - m_new);     // this token's weight
                l[g] = l[g] * c + w;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    acc[g][i] = acc[g][i] * c + w * v[i];
                }
                m[g] = m_new;
            }
        }
    }

    // head g, token group r, number d sits at g * THREADS * 8 + r * head_dim + d
    __shared__ float s_acc[HEADS * THREADS * 8];
    __shared__ float s_m[HEADS * THREADS];  // head g, token group r at g * THREADS + r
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
        int g = idx / head_dim;  // which head
        int d = idx % head_dim;  // which output number

        float m_all = -INFINITY;
        for (int r = 0; r < tokens_per_round; r++) {
            m_all = fmaxf(m_all, s_m[g * THREADS + r]);
        }

        float l_all = 0.0f;
        float acc_all = 0.0f;
        for (int r = 0; r < tokens_per_round; r++) {
            float m_r = s_m[g * THREADS + r];
            if (m_r == -INFINITY) continue;  // this token group saw no tokens (short sequences)
            float f = expf(m_r - m_all);
            l_all += s_l[g * THREADS + r] * f;
            acc_all += s_acc[g * THREADS * 8 + r * head_dim + d] * f;
        }

        int out_start = (b * num_query_heads + first_head + g) * head_dim;
        output[out_start + d] = __float2half(l_all > 0.0f ? acc_all / l_all : 0.0f);
    }
}

torch::Tensor paged_attention_v3_launcher(torch::Tensor query, torch::Tensor key_pile, torch::Tensor value_pile, torch::Tensor page_list, torch::Tensor seq_lengths) {
    int batch_size = query.size(0);
    int num_query_heads = query.size(1);
    int head_dim = query.size(3);
    int num_kv_heads = key_pile.size(1);
    int page_size = key_pile.size(2);
    int pages_per_seq = page_list.size(1);

    TORCH_CHECK(page_size == PAGE_SIZE, "v3 is compiled for pages of ", PAGE_SIZE, " tokens, got ", page_size);
    TORCH_CHECK(num_query_heads % num_kv_heads == 0, "query heads must be a multiple of KV heads");
    int heads = num_query_heads / num_kv_heads;

    // the thread groups need head_dim / 8 to be a power of two that fits in a warp (64 and 128 both work)
    int threads_per_token = head_dim / 8;
    TORCH_CHECK(head_dim % 8 == 0 && threads_per_token <= 32 && (threads_per_token & (threads_per_token - 1)) == 0,
                "v3 needs head_dim to be 8, 16, 32, 64, 128 or 256");

    torch::Tensor output = torch::empty_like(query);

    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    dim3 numBlocks(num_kv_heads, batch_size, 1);  // one block per (KV head, sequence)
    dim3 threadsPerBlock(THREADS, 1, 1);

    const __half* query_ptr = reinterpret_cast<const __half*>(query.data_ptr<at::Half>());
    const __half* key_pile_ptr = reinterpret_cast<const __half*>(key_pile.data_ptr<at::Half>());
    const __half* value_pile_ptr = reinterpret_cast<const __half*>(value_pile.data_ptr<at::Half>());
    const int* page_list_ptr = page_list.data_ptr<int>();
    const int* seq_lengths_ptr = seq_lengths.data_ptr<int>();
    __half* output_ptr = reinterpret_cast<__half*>(output.data_ptr<at::Half>());

    // pick the version compiled for this model's group size
    switch (heads) {
        case 4:  // Llama-3-8B
            paged_attention_v3<4><<<numBlocks, threadsPerBlock>>>(
                query_ptr, key_pile_ptr, value_pile_ptr, page_list_ptr, seq_lengths_ptr, output_ptr,
                num_query_heads, num_kv_heads, head_dim, pages_per_seq, scale);
            break;
        case 7:  // Qwen2.5-0.5B
            paged_attention_v3<7><<<numBlocks, threadsPerBlock>>>(
                query_ptr, key_pile_ptr, value_pile_ptr, page_list_ptr, seq_lengths_ptr, output_ptr,
                num_query_heads, num_kv_heads, head_dim, pages_per_seq, scale);
            break;
        default:
            TORCH_CHECK(false, "v3 has no version for ", heads, " query heads per KV head (add a case)");
    }

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v3", &paged_attention_v3_launcher, "Paged attention decode, v3 (GQA sharing)");
}