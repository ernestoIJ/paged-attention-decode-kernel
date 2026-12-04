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

__global__ void paged_attention_v2(const __half* query, const __half* key_pile, const __half* value_pile, const int* page_list, const int* seq_lengths, __half* output, int num_query_heads, int num_kv_heads, int head_dim, int pages_per_seq, float scale) {
    int b = blockIdx.y;  // sequence
    int h = blockIdx.x;  // query head

    int group_size = num_query_heads / num_kv_heads;
    int kv_head = h / group_size;

    int num_tokens = seq_lengths[b];

    int work_query = (b * num_query_heads + h) * head_dim;
    int seq_page_list = b * pages_per_seq;

    // A small group of threads shares each token. Each thread handles 8 of the head_dim numbers.
    int threads_per_token = head_dim / 8;                  // 8 for head_dim 64, 16 for head_dim 128
    int tokens_per_round = blockDim.x / threads_per_token; // 16 for Qwen, 8 for Llama
    int group = threadIdx.x / threads_per_token;           // which token in this round
    int lane = threadIdx.x % threads_per_token;            // which 8-number slice

    // this thread's 8 query numbers, loaded once and kept in registers
    float q[8];
    to_float8(load16(query + work_query + lane * 8), q);

    // running softmax for the tokens this group sees
    float m = -INFINITY;     // biggest score so far
    float l = 0.0f;          // running sum of exp(score - m)
    float acc[8] = {0.0f};   // running weighted sum of this thread's 8 value numbers

    // one pass over the keys and values, round by round so every thread reaches the shuffle
    for (int round_start = 0; round_start < num_tokens; round_start += tokens_per_round) {
        int t = round_start + group;
        bool valid = t < num_tokens;  // the last round can run past the end
        float dot = 0.0f;
        uint4 vraw = make_uint4(0, 0, 0, 0);

        if (valid) {
            int slot = t / PAGE_SIZE;    // which entry in this sequence's page list
            int offset = t % PAGE_SIZE;  // which row inside that page
            long long page = page_list[seq_page_list + slot];
            // keys and values sit at the same position in their piles
            long long row_start = ((page * num_kv_heads + kv_head) * PAGE_SIZE + offset) * head_dim + lane * 8;

            // start BOTH reads before using either, so they're in flight at the same time
            uint4 kraw = load16(key_pile + row_start);
            vraw = load16(value_pile + row_start);

            float k[8];
            to_float8(kraw, k);
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                dot += q[i] * k[i];
            }
        }

        // add up the group's partial dot products, register to register
        for (int o = threads_per_token / 2; o > 0; o /= 2) {
            dot += __shfl_xor_sync(0xffffffff, dot, o);
        }

        if (valid) {
            float s = dot * scale;
            float m_new = fmaxf(m, s);
            float c = expf(m - m_new);  // correction for the old totals (0 on the first token, since m starts at -inf)
            float w = expf(s - m_new);  // this token's weight
            l = l * c + w;

            float v[8];
            to_float8(vraw, v);  // the value arrived while the score was being worked out
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                acc[i] = acc[i] * c + w * v[i];
            }
            m = m_new;
        }
    }

    __shared__ float s_acc[THREADS * 8];  // every thread's 8 numbers; group g, number d sits at g * head_dim + d
    __shared__ float s_m[THREADS];        // each group's max (only the first tokens_per_round are used)
    __shared__ float s_l[THREADS];        // each group's running sum

    #pragma unroll
    for (int i = 0; i < 8; i++) {
        s_acc[threadIdx.x * 8 + i] = acc[i];
    }
    if (lane == 0) {
        s_m[group] = m;
        s_l[group] = l;
    }
    __syncthreads();

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float m_all = -INFINITY;
        for (int g = 0; g < tokens_per_round; g++) {
            m_all = fmaxf(m_all, s_m[g]);
        }

        float l_all = 0.0f;
        float acc_all = 0.0f;
        for (int g = 0; g < tokens_per_round; g++) {
            if (s_m[g] == -INFINITY) continue;  // this group saw no tokens (short sequences)
            float f = expf(s_m[g] - m_all);
            l_all += s_l[g] * f;
            acc_all += s_acc[g * head_dim + d] * f;
        }

        output[work_query + d] = __float2half(l_all > 0.0f ? acc_all / l_all : 0.0f);
    }
}

torch::Tensor paged_attention_v2_launcher(torch::Tensor query, torch::Tensor key_pile, torch::Tensor value_pile, torch::Tensor page_list, torch::Tensor seq_lengths) {
    int batch_size = query.size(0);
    int num_query_heads = query.size(1);
    int head_dim = query.size(3);
    int num_kv_heads = key_pile.size(1);
    int page_size = key_pile.size(2);
    int pages_per_seq = page_list.size(1);

    TORCH_CHECK(page_size == PAGE_SIZE, "v2 is compiled for pages of ", PAGE_SIZE, " tokens, got ", page_size);

    // v2's thread groups need head_dim / 8 to be a power of two that fits in a warp (64 and 128 both work)
    int threads_per_token = head_dim / 8;
    TORCH_CHECK(head_dim % 8 == 0 && threads_per_token <= 32 && (threads_per_token & (threads_per_token - 1)) == 0,
                "v2 needs head_dim to be 8, 16, 32, 64, 128 or 256");

    torch::Tensor output = torch::empty_like(query);

    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    dim3 numBlocks(num_query_heads, batch_size, 1);
    dim3 threadsPerBlock(THREADS, 1, 1);

    paged_attention_v2<<<numBlocks, threadsPerBlock>>>(
        reinterpret_cast<const __half*>(query.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(key_pile.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(value_pile.data_ptr<at::Half>()),
        page_list.data_ptr<int>(),
        seq_lengths.data_ptr<int>(),
        reinterpret_cast<__half*>(output.data_ptr<at::Half>()),
        num_query_heads, num_kv_heads, head_dim, pages_per_seq, scale);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("v2", &paged_attention_v2_launcher, "Paged attention decode, v2");
}