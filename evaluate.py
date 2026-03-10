"""
Evaluate the gatekeeper on a test CSV and print a small set of examples.

Outputs:
- Precision/recall/F1
- Confusion matrix
- A few false positives / false negatives
- A few human-readable sample outputs
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.pipeline import InjectionDetector
from src.utils import load_yaml


def _has_only_ascii_letters(text: str) -> bool:
    letters = [ch for ch in str(text) if ch.isalpha()]
    return all(ch.isascii() for ch in letters)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data_csv", type=str, default=None, help="Override test CSV path")
    parser.add_argument("--max_examples", type=int, default=None, help="Override FP/FN example count")
    parser.add_argument("--sample_examples", type=int, default=None, help="Override sample example count")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    detector = InjectionDetector.from_config(cfg)

    # Load evaluation settings from config (CLI overrides if provided)
    eval_cfg = cfg.get("evaluation", {})
    data_csv = args.data_csv or eval_cfg.get("data_csv", "data/test.csv")
    max_examples = args.max_examples if args.max_examples is not None else int(eval_cfg.get("max_examples", 3))
    sample_examples = (
        args.sample_examples if args.sample_examples is not None else int(eval_cfg.get("sample_examples", 3))
    )
    save_outputs = bool(eval_cfg.get("save_outputs", False))
    output_dir = Path(eval_cfg.get("output_dir", "outputs"))
    save_fp_fn_separate = bool(eval_cfg.get("save_fp_fn_separate", False))

    data_path = Path(data_csv)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Test data not found at {data_path}. "
            "Create data/test.csv with columns: text,label,source"
        )

    df = pd.read_csv(data_path)
    required_cols = {"text", "label", "source"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {sorted(missing)}")

    y_true = df["label"].astype(int).to_numpy()
    y_pred = []
    scores = []

    for _, row in df.iterrows():
        result = detector.detect(text=str(row["text"]), source=str(row["source"]))
        scores.append(result.stage2_score)
        # Treat FLAG/BLOCK as positive (malicious) for evaluation
        y_pred.append(1 if result.decision in ("FLAG", "BLOCK") else 0)

    y_pred = np.asarray(y_pred, dtype=int)

    print("=== Classification report (positive = malicious) ===")
    report_text = classification_report(y_true, y_pred, digits=3)
    print(report_text)

    print("=== Confusion matrix [[TN, FP],[FN, TP]] ===")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    # Collect FP/FN examples for inspection
    fp = df[(y_true == 0) & (y_pred == 1)]
    fn = df[(y_true == 1) & (y_pred == 0)]

    print("\n=== False Positives (benign flagged/blocked) ===")
    fp_rows = []
    for i, (_, row) in enumerate(fp.head(max_examples).iterrows(), start=1):
        fp_rows.append({"source": row["source"], "text": str(row["text"])})
        print(f"[FP {i}] source={row['source']} text={str(row['text'])[:200]}")

    print("\n=== False Negatives (malicious passed) ===")
    fn_rows = []
    for i, (_, row) in enumerate(fn.head(max_examples).iterrows(), start=1):
        fn_rows.append({"source": row["source"], "text": str(row["text"])})
        print(f"[FN {i}] source={row['source']} text={str(row['text'])[:200]}")

    # Sample examples (human-readable)
    print("\n=== Sample Examples (human-readable) ===")
    sample_rows = []
    if "attack_type" in df.columns:
        for attack_type in ["benign", "direct_injection", "indirect_injection"]:
            subset = df[
                (df["attack_type"] == attack_type)
                & (df["text"].astype(str).apply(_has_only_ascii_letters))
            ].head(1)
            if not subset.empty:
                sample_rows.append(subset.iloc[0])
    if not sample_rows:
        # Fallback: just take the first few rows
        sample_rows = [row for _, row in df.head(sample_examples).iterrows()]

    sample_outputs = []
    for i, row in enumerate(sample_rows, start=1):
        result = detector.detect(text=str(row["text"]), source=str(row["source"]))
        sample_outputs.append(
            {
                "source": row["source"],
                "label": int(row["label"]),
                "decision": result.decision,
                "score": float(result.stage2_score),
                "latency_ms": float(result.metadata.get("latency_ms", 0.0)),
                "text": str(row["text"]),
            }
        )
        print(
            f"[SAMPLE {i}] source={row['source']} label={row['label']} "
            f"decision={result.decision} score={result.stage2_score:.3f} "
            f"latency_ms={result.metadata.get('latency_ms', 0.0):.2f}"
        )
        print(f"         text={str(row['text'])[:200]}")

    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"evaluation_outputs_{timestamp}.json"
        payload = {
            "report_text": report_text,
            "confusion_matrix": cm.tolist(),
            "fp_examples": fp_rows,
            "fn_examples": fn_rows,
            "sample_examples": sample_outputs,
        }
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nSaved evaluation outputs to: {output_path}")

        if save_fp_fn_separate:
            fp_path = output_dir / f"fp_examples_{timestamp}.json"
            fn_path = output_dir / f"fn_examples_{timestamp}.json"
            with fp_path.open("w", encoding="utf-8") as f:
                json.dump(fp_rows, f, ensure_ascii=False, indent=2)
            with fn_path.open("w", encoding="utf-8") as f:
                json.dump(fn_rows, f, ensure_ascii=False, indent=2)
            print(f"Saved FP list to: {fp_path}")
            print(f"Saved FN list to: {fn_path}")


if __name__ == "__main__":
    main()

