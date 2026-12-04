import csv
import os
import torch
import torch.nn.functional as F
from test_setup import create_data, time_kernel
from test_kernels import KERNELS, QWEN, LLAMA, run

# Writes one row per (model, batch, tokens, kernel) to results/sweep.csv, saving as it goes.

PEAK_GBS = 2039  # A100 80GB SXM memory bandwidth
MODELS = {"qwen": QWEN, "llama": LLAMA}
BATCHES = [1, 4, 16, 64]
SEQ_LENS = [1024, 2048, 4096, 8192, 16384, 32768]
OUT = "results/sweep.csv"
FIELDS = ["model", "batch", "seq_len", "kernel", "time_ms", "gb_per_s", "pct_of_peak", "max_err_vs_pytorch"]


def pytorch_attention(data):
    return F.scaled_dot_product_attention(data["query"], data["key"], data["value"], enable_gqa=True)


def main():
    os.makedirs("results", exist_ok=True)
    print("GPU:", torch.cuda.get_device_name())

    total = len(MODELS) * len(BATCHES) * len(SEQ_LENS)
    done = 0
    mismatches = 0

    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        for model_name, model in MODELS.items():
            for batch in BATCHES:
                for seq_len in SEQ_LENS:
                    data = create_data(**model, batch_size=batch, seq_len=seq_len, page_size=16, device="cuda")
                    kv_bytes = batch * model["num_kv_heads"] * seq_len * model["head_dim"] * 2 * 2  # K and V, 2 bytes each

                    reference = pytorch_attention(data).float()

                    runners = {name: (lambda k=kernel: run(k, data)) for name, kernel in KERNELS.items()}
                    runners["pytorch"] = lambda: pytorch_attention(data)

                    summary = []
                    for name, fn in runners.items():
                        err = (fn().float() - reference).abs().max().item()
                        if name != "pytorch" and err > 5e-3:
                            mismatches += 1
                            print(f"  WARNING: {name} differs from PyTorch by {err:.4f}")
                        ms = time_kernel(fn)
                        gbs = kv_bytes / ms / 1e6
                        writer.writerow({
                            "model": model_name, "batch": batch, "seq_len": seq_len, "kernel": name,
                            "time_ms": round(ms, 4), "gb_per_s": round(gbs, 1),
                            "pct_of_peak": round(100 * gbs / PEAK_GBS, 1), "max_err_vs_pytorch": round(err, 6),
                        })
                        summary.append(f"{name} {gbs:.0f}")
                    f.flush()  # save after every config, so nothing is lost if the run stops early

                    done += 1
                    print(f"[{done}/{total}] {model_name} batch={batch} seq={seq_len}: " + " | ".join(summary) + " GB/s")

                    del data, reference
                    torch.cuda.empty_cache()

    print(f"saved {OUT}")
    print("every kernel matched PyTorch" if mismatches == 0 else f"{mismatches} results differed from PyTorch: check the warnings above")


if __name__ == "__main__":
    main()