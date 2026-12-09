"""Evaluate the web app's evidence windows without training or reading test data."""
import argparse
import csv
import json
import math
from collections import defaultdict

import ragcheck_web as web
from tfidf_retrieval_baseline import CLAIMS_DIR, validation_thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-only", action="store_true",
                        help="Score the selected sentence or table row without neighbors.")
    args = parser.parse_args()
    groups = defaultdict(list)
    with (CLAIMS_DIR / "validation_claims.jsonl").open(encoding="utf-8-sig") as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                if row["split"] != "validation":
                    raise ValueError("Found a non-validation claim.")
                groups[row["source_id"]].append(row)

    scores = []
    total = sum(map(len, groups.values()))
    mode = "anchor" if args.anchor_only else "window"
    print(f"Scoring {total:,} validation claims using {mode} evidence.", flush=True)
    for index, rows in enumerate(groups.values(), 1):
        evidence = rows[0]["source_info"]
        if not isinstance(evidence, str):
            evidence = json.dumps(evidence, ensure_ascii=False)
        _, results = web.check_claims(
            evidence, [row["claim_text"] for row in rows], anchor_only=args.anchor_only
        )
        for row, (claim, window, _, score) in zip(rows, results, strict=True):
            if claim != row["claim_text"] or not math.isfinite(score):
                raise ValueError(f"Invalid result for {row['claim_id']}")
            scores.append({
                "claim_id": row["claim_id"], "true_label": row["claim_label"],
                "support_score": score, "retrieved_evidence": window,
            })
        if index % 10 == 0 or index == len(groups):
            print(f"{len(scores):,}/{total:,} scored", flush=True)

    thresholds = validation_thresholds(scores, "support_score")
    candidates = [row for row in thresholds if row["recall"] > 0.50]
    best = max(candidates, key=lambda row: row["f1"])
    high_recall = max((row for row in thresholds if row["recall"] >= 0.80),
                      key=lambda row: (row["precision"], row["recall"]))
    output = web.RESULTS / f"deberta_lora_{mode}_split_v2_validation_predictions.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    print(f"Best validation F1 above 50% recall: {best['f1']:.2%}")
    print(f"Precision: {best['precision']:.2%}; recall: {best['recall']:.2%}")
    print(f"Cutoff: {best['threshold']!r}")
    print(f"Best validation precision at recall >= 80%: {high_recall['precision']:.2%} "
          f"(recall {high_recall['recall']:.2%}, F1 {high_recall['f1']:.2%})")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
