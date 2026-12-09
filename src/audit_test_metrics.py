"""Verify the RAGTruth splits and recompute metrics from saved test predictions."""

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"supported", "unsupported"}


def load_claims(split):
    path = ROOT / "data" / "processed" / f"{split}_claims.jsonl"
    claims = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            row = json.loads(line)
            claim_id = str(row["claim_id"])
            if row["split"] != split or claim_id in claims or row["claim_label"] not in LABELS:
                raise ValueError(f"{path}: invalid claim {claim_id}")
            claims[claim_id] = row
    return claims


def print_metrics(scope, pairs):
    counts = Counter(pairs)
    tp, fp, fn = counts[True, True], counts[False, True], counts[True, False]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    print(f"  {scope} ({counts.total():,}): F1 {f1:.2%}, precision {precision:.2%}, "
          f"recall {recall:.2%}, TP={tp:,}, FP={fp:,}, FN={fn:,}")


def audit_predictions(path, claims):
    seen = set()
    claim_pairs = []
    response_pairs = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            claim_id = row["claim_id"]
            gold = claims.get(claim_id)
            if (claim_id in seen or gold is None
                    or row["true_label"] != gold["claim_label"]
                    or row["predicted_label"] not in LABELS
                    or row["response_id"] != str(gold["response_id"])
                    or row["source_id"] != str(gold["source_id"])):
                raise ValueError(f"{path}: invalid prediction for {claim_id}")
            seen.add(claim_id)
            pair = row["true_label"] == "unsupported", row["predicted_label"] == "unsupported"
            claim_pairs.append(pair)
            response_pairs[row["response_id"]].append(pair)
    if len(seen) != len(claims):
        raise ValueError(f"{path}: predictions do not cover the full test split")
    print(path.name)
    print_metrics("Claims", claim_pairs)
    print_metrics("Responses", (
        (any(gold for gold, _ in pairs), any(pred for _, pred in pairs))
        for pairs in response_pairs.values()
    ))


def main():
    splits = {name: load_claims(name) for name in ("train", "validation", "test")}
    for left, right in combinations(splits, 2):
        for key in ("source_id", "response_id", "claim_id"):
            overlap = {row[key] for row in splits[left].values()} & {
                row[key] for row in splits[right].values()
            }
            if overlap:
                raise ValueError(f"{left}/{right}: {len(overlap)} shared {key} values")
    print("Train, validation, and test IDs are disjoint at source, response, and claim level.")
    claims = splits["test"]
    positives = sum(row["claim_label"] == "unsupported" for row in claims.values())
    print(f"Unsupported is positive ({positives:,}/{len(claims):,} test claims).")
    for path in sorted((ROOT / "results").glob("*_test_predictions.csv")):
        audit_predictions(path, claims)


if __name__ == "__main__":
    main()
