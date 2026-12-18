from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from dotenv import load_dotenv
from src.graph import PAPER_CRITIC_GRAPH
from src.tools import extract_text_from_pdf, index_paper_text

load_dotenv()

SCENARIO_TEXTS = [
    ("scenario_1_standard.pdf", "Title: Radiomics and SHAP for Glioma Grading\nAbstract: Evaluated on BraTS 2021 with 5-fold cross-validation achieving 0.91 AUC vs ResNet-18 baseline (0.87 AUC). Limitations noted."),
    ("scenario_2_weak.pdf", "Title: Quantum Medical Net\nAbstract: Achieves 99.8% accuracy on 45 images with no baseline comparison."),
    ("scenario_3_edge.pdf", "Title: Fast Transformer\nAbstract: Faster attention on logs."),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default=os.getenv("LLM_PROVIDER", "mock"))
    parser.add_argument("--model", default="")
    parser.add_argument("--max-iterations", type=int, default=2)
    args = parser.parse_args()
    model = args.model or ("gemini-2.5-flash" if args.provider == "gemini" else ("qwen2.5:7b" if args.provider == "ollama" else "mock-v2"))

    sample_dir = BASE_DIR / "sample_papers"
    pdfs = sorted(sample_dir.glob("*.pdf"))
    items = [(p.name, *extract_text_from_pdf(str(p))) for p in pdfs] if pdfs else [(n, txt, 1) for n, txt in SCENARIO_TEXTS]

    rows = []
    for name, raw_text, pages in items:
        doc_id, chunks = index_paper_text(raw_text, use_vectorstore=(args.provider != "mock"))
        t0 = time.perf_counter()
        out = PAPER_CRITIC_GRAPH.invoke({
            "raw_text": raw_text, "doc_id": doc_id, "source_name": name,
            "page_count": pages, "chunk_count": chunks, "llm_provider": args.provider,
            "llm_model": model, "language": "fa", "iteration": 0,
            "max_iterations": args.max_iterations, "related_papers": [],
            "critique_history": [], "events": [],
        })
        rows.append({
            "scenario": name,
            "iterations": out.get("iteration", 1),
            "papers_found": len(out.get("related_papers") or []),
            "critic_score": out.get("critic_score", 0),
            "adjusted_score": out.get("adjusted_score", 0),
            "duration_sec": round(time.perf_counter() - t0, 3),
        })
    out_csv = BASE_DIR / "outputs" / "evaluation_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
