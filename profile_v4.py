import torch
from torch.utils.cpp_extension import load
from test_setup import create_data
from test_kernels import KERNELS, QWEN, LLAMA, run

# Profiles v4 at its worst spot (Qwen, 64 sequences, 32K tokens), next to:
#   - v2 on the same input (v2 almost ties v4 there)
#   - v4 on Llama at the same size (v4 does about twice as well there)

# v4 again, built with -Xptxas=-v so the compiler prints registers and spills.
# It only prints on the first build; after that the build is cached.
v4_regs = load(name="v4_regs", sources=["kernels/v4_split.cu"],
               extra_cuda_cflags=["-O3", "-lineinfo", "-Xptxas=-v"], verbose=True)

BATCH = 64
SEQ_LEN = 32768


def profile(label, model, kernels):
    data = create_data(**model, batch_size=BATCH, seq_len=SEQ_LEN, page_size=16, device="cuda")
    for kernel in kernels:
        run(kernel, data)
    torch.cuda.synchronize()
    print(f"done: {label}, batch {BATCH}, {SEQ_LEN} tokens")
    del data
    torch.cuda.empty_cache()


profile("qwen, v2 then v4", QWEN, [KERNELS["v2"], v4_regs.v4])
profile("llama, v4", LLAMA, [v4_regs.v4])