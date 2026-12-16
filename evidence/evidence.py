"""Read-only evidence collection for Python Final Project.

Usage:
    python evidence.py [project_dir] [out_dir]

The script imports the model from the student project and computes:
- tokenizer agreement with the teacher reference
- image/text embedding error against reference
- symmetric CLIP loss
- top-1 retrieval results for the 10 curated cases
- parameter count and embedding norms

It never writes into the project directory.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

DEFAULT_PROJECT = Path(__file__).resolve().parents[1]


def error_stats(actual: np.ndarray, reference: np.ndarray) -> dict:
    diff = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    tol = 5e-5 + 5e-4 * np.abs(reference.astype(np.float64))
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "elements": int(diff.size),
        "beyond_test_tolerance": int(np.count_nonzero(diff > tol)),
    }


def main() -> None:
    project = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PROJECT
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(project))

    from clip import CLIP  # noqa: PLC0415

    t0 = time.perf_counter()
    model = CLIP()
    load_seconds = time.perf_counter() - t0

    demo = json.loads((project / "demo_data" / "cases.json").read_text(encoding="utf-8"))
    gallery = demo["gallery"]
    cases = demo["cases"]
    with np.load(project / "demo_data" / "reference.npz", allow_pickle=False) as ref:
        ref_tokens = ref["tokens"]
        ref_images = ref["image_embeddings"]
        ref_texts = ref["text_embeddings"]

    t1 = time.perf_counter()
    tokens = model.preprocess_text([row["text"] for row in gallery])
    images = np.concatenate(
        [model.encode_image(project / "demo_data" / row["image"]) for row in gallery]
    )
    texts = model.encode_text([row["text"] for row in gallery])
    encode_seconds = time.perf_counter() - t1

    token_exact = bool(np.array_equal(tokens, ref_tokens))
    loss = float(model.contrastive_loss(images, texts))

    per_case = []
    for case in cases:
        index = int(case["query_index"])
        if case["direction"] == "text_to_image":
            scores = model.similarity(images, texts[index : index + 1])[:, 0]
        else:
            scores = model.similarity(images[index : index + 1], texts)[0]
        order = model.rank(scores)
        top = int(order[0])
        second = int(order[1]) if len(order) > 1 else None
        top_row = gallery[top]
        per_case.append(
            {
                "case_id": case["case_id"],
                "direction": case["direction"],
                "query_index": index,
                "correct": bool(top_row["article_id"] == case["expected_article_id"]),
                "top1_headline": top_row["headline"],
                "top1_caption": top_row["caption"],
                "top1_score": float(scores[top]),
                "top2_score": float(scores[second]) if second is not None else None,
                "margin": float(scores[top] - scores[second]) if second is not None else None,
                "top1_index": top,
            }
        )

    param_count = int(sum(int(v.size) for v in model.weights.values()))
    img_norms = np.linalg.norm(images, axis=1)
    txt_norms = np.linalg.norm(texts, axis=1)

    result = {
        "project": project.name,
        "tokenizer_exact_match": token_exact,
        "tokens_shape": list(tokens.shape),
        "image_embedding_error": error_stats(images, ref_images),
        "text_embedding_error": error_stats(texts, ref_texts),
        "contrastive_loss": loss,
        "image_embeddings_shape": list(images.shape),
        "text_embeddings_shape": list(texts.shape),
        "image_embedding_norm_range": [float(img_norms.min()), float(img_norms.max())],
        "text_embedding_norm_range": [float(txt_norms.min()), float(txt_norms.max())],
        "gallery_size": len(gallery),
        "cases": per_case,
        "cases_passed": sum(int(c["correct"]) for c in per_case),
        "parameter_count": param_count,
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
    }

    (out_dir / "evidence.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        f"project: {project.name}",
        f"tokenizer_exact_match: {token_exact} {tuple(tokens.shape)}",
        "image_embedding_error: " + json.dumps(result["image_embedding_error"]),
        "text_embedding_error: " + json.dumps(result["text_embedding_error"]),
        f"contrastive_loss: {loss:.16g}",
        f"image embedding norms: {result['image_embedding_norm_range']}",
        f"text embedding norms: {result['text_embedding_norm_range']}",
        f"parameter_count: {param_count}",
        f"cases_passed: {result['cases_passed']}/{len(cases)}",
        f"model_load_seconds: {load_seconds:.2f}",
        f"encode_seconds: {encode_seconds:.2f}",
    ]
    for case in per_case:
        lines.append(
            f"{case['case_id']} {case['direction']} correct={case['correct']} "
            f"top1={case['top1_score']:.6f} top2={case['top2_score']:.6f} "
            f"margin={case['margin']:.6f} | {case['top1_headline']}"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "evidence_output.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
