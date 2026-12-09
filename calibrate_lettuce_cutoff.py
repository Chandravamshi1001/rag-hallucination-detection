"""Calibrate LettuceDetect on local validation and apply the frozen cutoff to test."""

import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter

import evaluate_lettuce_claims as lettuce


def validation_groups():
    groups = {}
    for row in lettuce.read_jsonl(lettuce.ROOT / "data/processed/validation_claims.jsonl"):
        if row["split"] != "validation":
            raise ValueError("Expected validation claims")
        group = groups.setdefault(str(row["response_id"]), {"prompt": row["prompt"], "claims": []})
        group["claims"].append(row)
    for row in lettuce.read_jsonl(lettuce.RESPONSES):
        group = groups.get(str(row["id"]))
        if group is not None:
            group["answer"] = row["response"]
    return groups


def validation_scores():
    groups = validation_groups()
    tokenizer, model = lettuce.load_model()
    with sqlite3.connect(lettuce.RESULTS / "lettucedetect_validation_cache.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, risks TEXT NOT NULL)")
        for index, (rid, group) in enumerate(groups.items(), 1):
            claims = group["claims"]
            if any(group["answer"][row["claim_start"]:row["claim_end"]] != row["claim_text"]
                   for row in claims):
                raise ValueError(f"Invalid claim offsets for {rid}")
            signature = ["claimmax-v1", lettuce.REVISION, rid, group["prompt"], group["answer"],
                         [(c["claim_id"], c["claim_start"], c["claim_end"]) for c in claims]]
            key = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest()
            cached = db.execute("SELECT risks FROM cache WHERE key=?", (key,)).fetchone()
            if cached:
                risks = json.loads(cached[0])
            else:
                risks = lettuce.score_response(tokenizer, model, group)
                db.execute("INSERT INTO cache VALUES (?, ?)", (key, json.dumps(risks)))
            yield from ((risk, row["claim_label"] == "unsupported")
                        for risk, row in zip(risks, claims, strict=True))
            if index % 25 == 0 or index == len(groups):
                db.commit()
                print(f"Validation responses scored: {index}/{len(groups)}", flush=True)


def choose_cutoff(scores):
    positives = sum(gold for _, gold in scores)
    if not 0 < positives < len(scores):
        raise ValueError("Expected both validation classes")
    by_score = {}
    for risk, gold in scores:
        by_score.setdefault(risk, Counter())[gold] += 1
    tp = fp = 0
    best_f1, best_cutoff = 0.0, 1.0
    for risk, counts in sorted(by_score.items(), reverse=True):
        if risk <= 0:
            break
        tp += counts[True]
        fp += counts[False]
        f1 = 2 * tp / (tp + fp + positives)
        if f1 > best_f1:
            best_f1, best_cutoff = f1, math.nextafter(risk, 0.0)
    return best_cutoff


def report(scope, scores, cutoff):
    return lettuce.metric_line(scope, Counter((gold, risk > cutoff) for risk, gold in scores))


def main():
    validation = list(validation_scores())
    cutoff = choose_cutoff(validation)
    lines = [
        "Validation comes from original RAGTruth training data and may have been seen by LettuceDetect.",
        f"Fixed baseline cutoff: {lettuce.CUTOFF!r}. Validation-selected cutoff: {cutoff!r}.",
        report("Validation baseline", validation, lettuce.CUTOFF),
        report("Validation calibrated", validation, cutoff),
    ]
    print("\n".join(lines), flush=True)
    source = lettuce.RESULTS / f"{lettuce.PREFIX}_test_predictions.csv"
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 18_969 or len({row["claim_id"] for row in rows}) != len(rows):
        raise ValueError("Expected full test predictions")
    for task in ("Overall", "QA", "Summary", "Data2txt"):
        pairs = [(float(row["max_unsupported_token_score"]), row["true_label"] == "unsupported")
                 for row in rows if task == "Overall" or row["task_type"] == task]
        lines.append(report(f"Test {task} baseline", pairs, lettuce.CUTOFF))
        lines.append(report(f"Test {task} calibrated", pairs, cutoff))
    output = lettuce.RESULTS / f"{lettuce.PREFIX}_calibrated_metrics.txt"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:]))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
