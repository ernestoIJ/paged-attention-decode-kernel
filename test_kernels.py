import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
from test_setup import create_data, get_answer, time_kernel

device = "cuda"
FLAGS = ["-O3", "-lineinfo"]

# each version gets its own name so PyTorch keeps their compiled code separate
v1 = load(name="v1", sources=["kernels/v1_baseline.cu"], extra_cuda_cflags=FLAGS)
v2 = load(name="v2", sources=["kernels/v2_memory.cu"], extra_cuda_cflags=FLAGS)
v3 = load(name="v3", sources=["kernels/v3_gqa.cu"], extra_cuda_cflags=FLAGS)
v4 = load(name="v4", sources=["kernels/v4_split.cu"], extra_cuda_cflags=FLAGS)

KERNELS = {
    "v1": v1.v1,
    "v2": v2.v2,
    "v3": v3.v3,
    "v4": v4.v4,
}

QWEN = dict(head_dim=64, num_kv_heads=2, num_query_heads=14)
LLAMA = dict(head_dim=128, num_kv_heads=8, num_query_heads=32)

# (model name, model, batch size, tokens per sequence)
BENCH_CASES = [
    ("qwen", QWEN, 16, 4096),
    ("llama", LLAMA, 16, 4096),
    ("qwen", QWEN, 64, 4096),
    ("llama", LLAMA, 64, 4096),
    ("qwen", QWEN, 1, 32768),
    ("llama", LLAMA, 1, 32768),
]


def run(kernel, data):
    return kernel(data["query"], data["key_pile"], data["value_pile"], data["page_list"], data["seq_len_tensor"])


def check(kernel, model, batch_size, seq_len, page_size=16):
    data = create_data(**model, batch_size=batch_size, seq_len=seq_len, page_size=page_size, device=device)
    out = run(kernel, data).float()
    answer = get_answer(data["key"], data["value"], data["query"])
    ok = torch.allclose(out, answer, rtol=1e-3, atol=1e-3)
    return ok, (out - answer).abs().max().item()


def check_all(name, kernel):
    lengths = [1, 15, 16, 17, 127, 128, 129, 300, 1000, 4100]
    failures = 0
    for model_name, model in [("qwen", QWEN), ("llama", LLAMA)]:
        for seq_len in lengths:
            ok, err = check(kernel, model, batch_size=3, seq_len=seq_len)
            if not ok:
                failures += 1
                print(f"{name} FAIL: {model_name} seq_len={seq_len} max error {err:.5f}")
    print(f"{name}: all correctness cases passed" if failures == 0 else f"{name}: {failures} cases failed")


def bench(model_name, model, batch_size, seq_len, page_size=16):
    data = create_data(**model, batch_size=batch_size, seq_len=seq_len, page_size=page_size, device=device)
    kv_bytes = batch_size * model["num_kv_heads"] * seq_len * model["head_dim"] * 2 * 2  # K and V, 2 bytes each

    times = {}
    for name, kernel in KERNELS.items():
        times[name] = time_kernel(lambda k=kernel: run(k, data))
    times["pytorch"] = time_kernel(
        lambda: F.scaled_dot_product_attention(data["query"], data["key"], data["value"], enable_gqa=True)
    )

    parts = [f"{name} {ms:.3f} ms ({kv_bytes / ms / 1e6:.0f} GB/s)" for name, ms in times.items()]
    print(f"{model_name} batch={batch_size} seq={seq_len}: " + " | ".join(parts))


if __name__ == "__main__":
    print("GPU:", torch.cuda.get_device_name())

    for name, kernel in KERNELS.items():
        check_all(name, kernel)

    for case in BENCH_CASES:
        bench(*case)