import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Makes the report plots from results/sweep.csv. Run sweep.py first.

PEAK_GBS = 2039
IN = "results/sweep.csv"
NAMES = {"qwen": "Qwen2.5-0.5B", "llama": "Llama-3-8B"}
KERNELS = ["v1", "v2", "v3", "v4", "pytorch"]
COLORS = {"v1": "#C9D6F5", "v2": "#9DB8F0", "v3": "#6495ED", "v4": "#2F5FC4", "pytorch": "#7C8495"}
STYLES = {"v1": "-", "v2": "-", "v3": "-", "v4": "-", "pytorch": "--"}
MARKERS = {"v1": "o", "v2": "s", "v3": "^", "v4": "D", "pytorch": "x"}


def load():
    rows = list(csv.DictReader(open(IN)))
    for r in rows:
        r["batch"] = int(r["batch"])
        r["seq_len"] = int(r["seq_len"])
        r["time_ms"] = float(r["time_ms"])
        r["gb_per_s"] = float(r["gb_per_s"])
    return rows


def plot_throughput(rows, model):
    """GB/s vs tokens per sequence, one panel per batch size, one line per kernel."""
    mine = [r for r in rows if r["model"] == model]
    batches = sorted({r["batch"] for r in mine})
    seqs = sorted({r["seq_len"] for r in mine})

    fig, axes = plt.subplots(1, len(batches), figsize=(4.5 * len(batches), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, b in zip(axes, batches):
        for k in KERNELS:
            pts = sorted((r["seq_len"], r["gb_per_s"]) for r in mine if r["batch"] == b and r["kernel"] == k)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], label=k, color=COLORS[k],
                        linestyle=STYLES[k], marker=MARKERS[k], markersize=5)
        ax.axhline(PEAK_GBS, color="#4A7BD8", linestyle=":", linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(seqs)
        ax.set_xticklabels([f"{s // 1024}K" for s in seqs])
        ax.set_title(f"batch {b}")
        ax.set_xlabel("tokens per sequence")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("GB/s (useful data read)")
    axes[0].text(seqs[0], PEAK_GBS * 0.97, "A100 limit: 2,039 GB/s", va="top", fontsize=8, color="#4A7BD8")
    axes[-1].legend(loc="center right")
    fig.suptitle(f"{NAMES[model]}: memory throughput by version")
    fig.tight_layout()
    path = f"results/throughput_{model}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_v4_vs_pytorch(rows, model):
    """Heatmap of v4's speed as a % of PyTorch's (100% = same speed), for every batch and length."""
    time = {(r["batch"], r["seq_len"], r["kernel"]): r["time_ms"] for r in rows if r["model"] == model}
    batches = sorted({b for b, _, _ in time})
    seqs = sorted({s for _, s, _ in time})
    grid = np.array([[100 * time[(b, s, "pytorch")] / time[(b, s, "v4")] for s in seqs] for b in batches])

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(100, grid.max()))
    for i in range(len(batches)):
        for j in range(len(seqs)):
            v = grid[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                    color="white" if v > 60 else "#14171F")
    ax.set_xticks(range(len(seqs)))
    ax.set_xticklabels([f"{s // 1024}K" for s in seqs])
    ax.set_yticks(range(len(batches)))
    ax.set_yticklabels([str(b) for b in batches])
    ax.set_xlabel("tokens per sequence")
    ax.set_ylabel("batch size")
    ax.set_title(f"{NAMES[model]}: v4 speed as % of PyTorch (100% = same speed)")
    fig.colorbar(im, ax=ax, label="% of PyTorch")
    fig.tight_layout()
    path = f"results/v4_vs_pytorch_{model}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    rows = load()
    for model in ["qwen", "llama"]:
        print("saved", plot_throughput(rows, model))
        print("saved", plot_v4_vs_pytorch(rows, model))