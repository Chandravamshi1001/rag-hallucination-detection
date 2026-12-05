"""Fit a logistic regression on saved LoRA scores and factual features."""

import argparse
import csv
import math

import torch
from peft import PeftModel
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import lora_claim_verifier as lora
from hybrid_evidence_detector import compare, describe
from tfidf_retrieval_baseline import source_similarities

RUN = "deberta_lora_10k"
CUTOFF = 0.7617157697677613


def prepare(vectorizer, claims, chunks_by_source):
    for chunks, indices, scores in source_similarities(vectorizer, claims, chunks_by_source):
        for index, similarities in zip(indices, scores, strict=True):
            best = int(similarities.argmax())
            claims[index].update(best_evidence_chunk_index=best,
                                 best_evidence_chunk=chunks[best],
                                 tfidf=float(similarities[best]))


def reuse_scores(claims, split):
    path = lora.RESULTS_DIR / f"{RUN}_{split}_predictions.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["claim_id"]: row for row in rows}
    if len(rows) != len(by_id) or len(by_id) != len(claims):
        raise ValueError(f"Wrong number of unique claims in {path}")
    fields = (*lora.CLAIM_FIELDS, "true_label", "best_evidence_chunk_index",
              "best_evidence_chunk")
    for claim in claims:
        row = by_id.get(str(claim["claim_id"]))
        if row is None or any(row[field] != str(claim[field]) for field in fields):
            raise ValueError(f"{path}: claim or evidence mismatch for {claim['claim_id']}")
        score = float(row["support_score"])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{path}: invalid score for {claim['claim_id']}")
        expected = lora.UNSUPPORTED if score < CUTOFF else lora.SUPPORTED
        if row["predicted_label"] != expected:
            raise ValueError(f"{path}: label disagrees with the saved LoRA cutoff")
        claim["support_score"] = score


def features(claim):
    return {
        "lora_support": claim["support_score"],
        "tfidf": claim["tfidf"],
        **compare(describe(claim["claim_text"]), describe(claim["best_evidence_chunk"])),
    }


def labels(claims):
    return [int(claim["true_label"] == lora.UNSUPPORTED) for claim in claims]


def predictions(claims, scores, cutoff):
    return [
        dict(claim, support_score=float(score),
             predicted_label=lora.UNSUPPORTED if score < cutoff else lora.SUPPORTED)
        for claim, score in zip(claims, scores, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-claims", type=int, default=10_000)
    args = parser.parse_args()
    if args.train_claims < 1:
        parser.error("--train-claims must be positive")
    adapter = lora.RESULTS_DIR / f"{RUN}_adapter"
    if not (adapter / "adapter_config.json").is_file():
        parser.error(f"Saved adapter not found: {adapter}")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")

    seen = set()
    all_train, train_chunks = lora.load_split("train", seen)
    vectorizer = lora.fit_vectorizer(train_chunks)
    # Reproduce the adapter's original 10K selection; fit on other claim IDs.
    excluded = {row["claim_id"] for row in lora.deterministic_sample(all_train, 10_000, 42)}
    pool = [row for row in all_train if row["claim_id"] not in excluded]
    if args.train_claims > len(pool):
        parser.error(f"Only {len(pool):,} training claims are eligible.")
    train = lora.deterministic_sample(pool, args.train_claims, 43)
    if len(set(labels(train))) != 2:
        parser.error("Training sample needs both classes; use more claims.")
    del all_train, pool
    validation, val_chunks = lora.load_split("validation", seen)
    test, test_chunks = lora.load_split("test", seen)
    for split, claims, chunks in (
        ("validation", validation, val_chunks), ("test", test, test_chunks)
    ):
        prepare(vectorizer, claims, chunks)
        reuse_scores(claims, split)
        print(f"Reused {len(claims):,} {split} scores.", flush=True)
    prepare(vectorizer, train, train_chunks)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter))
    base = AutoModelForSequenceClassification.from_pretrained(
        lora.MODEL_ID, num_labels=2, ignore_mismatched_sizes=True,
        id2label={0: lora.SUPPORTED, 1: lora.UNSUPPORTED}, label2id=lora.LABEL_TO_ID,
    )
    device = torch.device("cuda")
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False).to(device)
    for start in range(0, len(train), 500):
        batch = train[start:start + 500]
        loader = lora.make_loader(batch, tokenizer, 256, 1, False, 43)
        lora.score_claims(model, loader, batch, device)
        print(f"Training scores: {start + len(batch):,}/{len(train):,}", flush=True)
    if not all(math.isfinite(row["support_score"]) for row in train):
        raise ValueError("Nonfinite training scores")

    encoder = DictVectorizer()
    classifier = LogisticRegression(max_iter=500)
    classifier.fit(encoder.fit_transform(map(features, train)), labels(train))

    def hybrid_scores(claims):
        return classifier.predict_proba(encoder.transform(map(features, claims)))[:, 0]

    val = hybrid_scores(validation)
    cutoffs = lora.validation_thresholds(predictions(validation, val, 0), "support_score")
    best = max(cutoffs, key=lambda row: row["f1"])
    cutoff = best["threshold"]
    combined = predictions(test, hybrid_scores(test), cutoff)
    standalone = predictions(test, [row["support_score"] for row in test], CUTOFF)
    lines = [
        f"Logistic regression training claims: {len(train):,}; excluded LoRA training IDs: {len(excluded):,}.",
        "Training claim IDs are disjoint from LoRA fine-tuning; training sources may overlap.",
        "Validation and test reuse saved LoRA scores for identical top-one TF-IDF evidence.",
        f"Hybrid validation cutoff: {cutoff!r}; validation F1: {best['f1']:.6f}",
        "Test metrics (unsupported is positive)",
        "Model | Scope | Claims | Precision | Recall | F1 | ROC-AUC",
    ]
    for name, claims in (("LoRA", standalone), ("LoRA hybrid", combined)):
        for scope, count, m in lora.evaluate_scopes(claims):
            lines.append(f"{name} | {scope} | {count:,} | {m['precision']:.6f} | "
                         f"{m['recall']:.6f} | {m['f1']:.6f} | {m['roc_auc']:.6f}")
    report = "\n".join(lines) + "\n"
    prefix = lora.RESULTS_DIR / f"deberta_lora_hybrid_{len(train)}"
    prefix.with_name(prefix.name + "_metrics.txt").write_text(report, encoding="utf-8")
    lora.write_csv(prefix.with_name(prefix.name + "_test_predictions.csv"),
                   ({key: row[key] for key in lora.PREDICTION_FIELDS} for row in combined),
                   lora.PREDICTION_FIELDS)
    print(report)


if __name__ == "__main__":
    main()
