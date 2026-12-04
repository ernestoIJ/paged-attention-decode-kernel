import sys
import torch
from test_setup import create_data
from test_kernels import KERNELS, QWEN, LLAMA, run

# Runs v2 and v3 once each on one config, for Nsight Compute to profile.
model_name = sys.argv[1] if len(sys.argv) > 1 else "llama"
batch_size = int(sys.argv[2]) if len(sys.argv) > 2 else 64
model = LLAMA if model_name == "llama" else QWEN

data = create_data(**model, batch_size=batch_size, seq_len=4096, page_size=16, device="cuda")

for name in ["v2", "v3"]:
    run(KERNELS[name], data)
torch.cuda.synchronize()

print(f"done: {model_name}, batch {batch_size}, 4096 tokens")