#include <torch/extension.h>
#include <cuda_fp16.h>
#include <iostream>
#include <cmath>

__global__ void paged_attention_v1(const __half* query, const __half* key_pile, const __half* value_pile, const int* page_list, const int* seq_lengths, float* scores, __half* output, int num_query_heads, int num_kv_heads, int head_dim, int page_size, int pages_per_seq, float scale) {
    int b = blockIdx.y;  // sequence
    int h = blockIdx.x;  // query head

    int group_size = num_query_heads / num_kv_heads;
    int kv_head = h / group_size;

    int num_tokens = seq_lengths[b];

    int work_query = (b * num_query_heads + h) * head_dim;
    int scores_row = (b * num_query_heads + h) * (page_size * pages_per_seq);
    int seq_page_list = b * pages_per_seq;

    for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
        int slot = t / page_size;     // which entry in this sequence's page list
        int offset = t % page_size;   // which row inside that page
        long long page = page_list[seq_page_list + slot];

        long long key_start = ((page * num_kv_heads + kv_head) * page_size + offset) * head_dim;

        // dot product of the query and this token's key
        float sum = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            float q = __half2float(query[work_query + d]);
            float k = __half2float(key_pile[key_start + d]);
            sum += q * k;
        }

        scores[scores_row + t] = sum * scale;
    }

     __syncthreads();  // all scores written before anyone reads them

    __shared__ float partial[128];  // one spot per thread (must match threads per block)
    __shared__ float block_max;
    __shared__ float block_sum;

    float* row = scores + scores_row;  // this block's row of scores

    // find the biggest score
    float my_max = -INFINITY;
    for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
        my_max = fmaxf(my_max, row[t]);
    }
    partial[threadIdx.x] = my_max;
    __syncthreads();

    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int i = 0; i < blockDim.x; i++) {
            m = fmaxf(m, partial[i]);
        }
        block_max = m;
    }
    __syncthreads();

    // exponentiate (subtracting the max) and add up
    float my_sum = 0.0f;
    for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
        float e = expf(row[t] - block_max);
        row[t] = e;
        my_sum += e;
    }
    partial[threadIdx.x] = my_sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < blockDim.x; i++) {
            s += partial[i];
        }
        block_sum = s;
    }
    __syncthreads();

    // divide so each row adds up to 1
    for (int t = threadIdx.x; t < num_tokens; t += blockDim.x) {
        row[t] = row[t] / block_sum;
    }

     __syncthreads();  // all percentages ready before anyone reads them

    // blend the values: each thread handles one number of the output
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < num_tokens; t++) {
            int slot = t / page_size;
            int offset = t % page_size;
            long long page = page_list[seq_page_list + slot];

            long long value_start = ((page * num_kv_heads + kv_head) * page_size + offset) * head_dim;
            acc += row[t] * __half2float(value_pile[value_start + d]);
        }
        output[work_query + d] = __float2half(acc);
    }
}

torch::Tensor paged_attention_v1_launcher(torch::Tensor query, torch::Tensor key_pile, torch::Tensor value_pile, torch::Tensor page_list, torch::Tensor seq_lengths) {
    int batch_size = (int)query.size(0);
    int num_query_heads = (int)query.size(1);
    int head_dim = (int)query.size(-1);

    int num_kv_heads = (int)key_pile.size(1);
    int page_size = (int)key_pile.size(2);

    int pages_per_seq = (int)page_list.size(1);
    
    int max_tokens = pages_per_seq * page_size;

    torch::Tensor scores = torch::zeros({batch_size, num_query_heads, max_tokens}, query.options().dtype(torch::kFloat32));
    
    float scale = 1 / std::sqrt(head_dim);

    dim3 threadsPerBlock(128, 1, 1);
    dim3 numBlocks(num_query_heads, batch_size, 1);

    const __half* query_ptr = reinterpret_cast<const __half*>(query.data_ptr<at::Half>());
    const __half* key_pile_ptr = reinterpret_cast<const __half*>(key_pile.data_ptr<at::Half>());
    const __half* value_pile_ptr = reinterpret_cast<const __half*>(value_pile.data_ptr<at::Half>());
    const int* page_list_ptr = page_list.data_ptr<int>();
    const int* seq_lengths_ptr = seq_lengths.data_ptr<int>();
    float* score_ptr = scores.data_ptr<float>();

    torch::Tensor output = torch::empty_like(query);
    __half* output_ptr = reinterpret_cast<__half*>(output.data_ptr<at::Half>());

    paged_attention_v1<<<numBlocks, threadsPerBlock>>>(query_ptr, key_pile_ptr, value_pile_ptr, page_list_ptr, seq_lengths_ptr, score_ptr, output_ptr, num_query_heads, num_kv_heads, head_dim, page_size, pages_per_seq, scale);

    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "pytorch v1 extension";
    m.def("v1", &paged_attention_v1_launcher);
}