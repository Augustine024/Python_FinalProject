"""Generate the 10x10 demo similarity heatmap for the final-project report.

Run from the repository root:
    python evidence/make_similarity_heatmap.py

The candidate gallery is the ten-pair demo_data/gallery. Both towers are
evaluated with the current student NumPy model; the heatmap with a fixed
0-1 color scale makes the cosine similarity matrix reproducible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path.insert(0, str(PROJECT))
    from clip import CLIP

    demo = json.loads(
        (PROJECT / "demo_data" / "cases.json").read_text(encoding="utf-8")
    )
    gallery = demo["gallery"]
    model = CLIP()
    images = np.vstack(
        [model.encode_image(PROJECT / "demo_data" / row["image"]) for row in gallery]
    )
    texts = model.encode_text([row["text"] for row in gallery])
    scores = images @ texts.T

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
        }
    )
    cmap = LinearSegmentedColormap.from_list(
        "clip_teal", ["#f1f5f9", "#cfe7ea", "#60b4bd", "#0e7c86", "#0b1f33"]
    )
    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=240)
    im = ax.imshow(
        scores,
        cmap=cmap,
        norm=Normalize(vmin=0.0, vmax=1.0),
        interpolation="nearest",
        aspect="auto",
    )
    n = len(gallery)
    labels_i = [f"I{i + 1}" for i in range(n)]
    labels_t = [f"T{j + 1}" for j in range(n)]
    ax.set_xticks(np.arange(n), labels_t)
    ax.set_yticks(np.arange(n), labels_i)
    ax.set_xlabel("Text candidates  T1–T10", fontsize=10)
    ax.set_ylabel("Image candidates  I1–I10", fontsize=10)
    ax.set_title(
        "Demo cosine similarity matrix (student NumPy OpenCLIP)", fontsize=12, pad=12
    )
    ax.tick_params(axis="both", labelsize=9, length=0)

    for i in range(n):
        for j in range(n):
            value = float(scores[i, j])
            ax.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=8.1,
                color="white" if value >= 0.62 else "#102a43",
            )

    # Outline the correct-pair diagonal.
    for i in range(n):
        ax.add_patch(
            Rectangle(
                (i - 0.42, i - 0.42),
                0.84,
                0.84,
                fill=False,
                edgecolor="#f59e0b",
                linewidth=2.2,
                zorder=8,
            )
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label("Cosine similarity (fixed scale 0–1)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)

    fig.text(
        0.5,
        0.012,
        "Diagonal (orange outline) = matched image–text pairs; 10 demo cases, 10 candidates. Not dataset accuracy.",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#526575",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    output = PROJECT / "evidence" / "similarity_heatmap.png"
    fig.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print("wrote", output)
    print("shape", scores.shape)
    print(
        "diagonal top-1 (rows / columns):",
        int((scores.argmax(axis=1) == np.arange(n)).sum()),
        "/",
        int((scores.argmax(axis=0) == np.arange(n)).sum()),
        "of",
        n,
    )


if __name__ == "__main__":
    main()
