"""Generate a compact figure with one text-to-image and one image-to-text example.

Reads the student project and the evidence JSON; writes evidence/retrieval_examples.png.
The figure is sized for a full-width placement in the A4 report so that its
labels remain legible.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
FIG = Path(__file__).resolve().parent
EVIDENCE = FIG / "evidence.json"


def wrap(text: str, width: int) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def image_axes(fig, rect, path: Path):
    ax = fig.add_axes(rect)
    with Image.open(path) as image:
        ax.imshow(image.convert("RGB"))
    ax.axis("off")
    return ax


def main() -> None:
    demo = json.loads((PROJECT / "demo_data" / "cases.json").read_text(encoding="utf-8"))
    gallery = demo["gallery"]
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    by_id = {case["case_id"]: case for case in evidence["cases"]}

    t2i = by_id["T2I-03"]
    i2t = by_id["I2T-03"]
    t2i_row = gallery[t2i["query_index"]]
    i2t_row = gallery[i2t["query_index"]]

    fig = plt.figure(figsize=(6.4, 4.0), facecolor="white")

    # ---- text-to-image row -------------------------------------------------
    fig.text(0.02, 0.945, "Text-to-image example (T2I-03)", fontsize=10.5, fontweight="bold")
    text_ax = fig.add_axes([0.02, 0.53, 0.47, 0.34])
    text_ax.axis("off")
    text_ax.text(
        0.0,
        1.0,
        "Query text:\n" + wrap(t2i_row["text"], 42),
        va="top",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f4f4f4", edgecolor="#777777"),
    )
    image_axes(fig, [0.58, 0.53, 0.27, 0.35], PROJECT / "demo_data" / t2i_row["image"])
    fig.text(
        0.58,
        0.475,
        f"Top-1 image  ·  cosine = {t2i['top1_score']:.3f}",
        fontsize=8.4,
        color="#333333",
    )
    fig.text(0.525, 0.72, "→", fontsize=20, ha="center", va="center", color="#444444")

    # ---- image-to-text row -------------------------------------------------
    fig.text(0.02, 0.435, "Image-to-text example (I2T-03)", fontsize=10.5, fontweight="bold")
    image_axes(fig, [0.04, 0.06, 0.26, 0.32], PROJECT / "demo_data" / i2t_row["image"])
    text_ax2 = fig.add_axes([0.38, 0.03, 0.60, 0.35])
    text_ax2.axis("off")
    text_ax2.text(
        0.0,
        1.0,
        "Top-1 caption + headline:\n"
        + wrap(i2t_row["caption"], 46)
        + "\n"
        + wrap(i2t_row["headline"], 46),
        va="top",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f4f4f4", edgecolor="#777777"),
    )
    fig.text(
        0.04,
        0.02,
        f"Query image  ·  top-1 cosine = {i2t['top1_score']:.3f}",
        fontsize=8.4,
        color="#333333",
    )
    fig.text(0.335, 0.21, "→", fontsize=20, ha="center", va="center", color="#444444")

    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "retrieval_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(FIG / "retrieval_examples.png")


if __name__ == "__main__":
    main()
