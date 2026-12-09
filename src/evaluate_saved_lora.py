"""Evaluate a saved LoRA verifier on the held-out RAGTruth test split."""

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--cutoff", required=True, type=float,
                        help="Support cutoff already chosen on validation data.")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.cutoff <= 1 or args.batch_size < 1:
        parser.error("Expected a cutoff in [0, 1] and a positive batch size.")
    if not (args.adapter / "adapter_config.json").is_file():
        parser.error(f"Adapter config not found in {args.adapter}")

    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    import lora_claim_verifier as lora

    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    output = lora.RESULTS_DIR / f"{args.adapter.resolve().name.removesuffix('_adapter')}_test_predictions.csv"
    if output.exists():
        parser.error(f"Refusing to overwrite {output}")

    seen = set()
    _, train_chunks = lora.load_split("train", seen)
    vectorizer = lora.fit_vectorizer(train_chunks)
    del train_chunks
    test, test_chunks = lora.load_split("test", seen)
    if len(test) != 18_969 or len({row["claim_id"] for row in test}) != len(test):
        raise ValueError("Expected the full RAGTruth test set of 18,969 unique claims.")
    lora.attach_best_evidence(vectorizer, test, test_chunks)

    adapter = str(args.adapter.resolve())
    base_model = PeftConfig.from_pretrained(adapter).base_model_name_or_path
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    base = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2, ignore_mismatched_sizes=True,
        id2label={i: label for label, i in lora.LABEL_TO_ID.items()},
        label2id=lora.LABEL_TO_ID,
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).to(device).eval()
    print(f"Scoring {len(test):,} held-out claims on {torch.cuda.get_device_name(0)}.", flush=True)
    for start in range(0, len(test), 500):
        part = test[start:start + 500]
        loader = lora.make_loader(part, tokenizer, 256, args.batch_size, False, 0)
        lora.score_claims(model, loader, part, device)
        for row in part:
            score = row["support_score"]
            if not isfinite(score):
                raise ValueError(f"Non-finite support score for {row['claim_id']}")
            row["predicted_label"] = lora.UNSUPPORTED if score < args.cutoff else lora.SUPPORTED
        print(f"{start + len(part):,}/{len(test):,} scored", flush=True)

    print(f"Frozen validation cutoff: {args.cutoff!r}")
    for scope, count, metrics in lora.evaluate_scopes(test):
        print(f"{scope} ({count:,}): precision {metrics['precision']:.2%}, "
              f"recall {metrics['recall']:.2%}, F1 {metrics['f1']:.2%}")
    counts = Counter((row["true_label"], row["predicted_label"]) for row in test)
    print("Unsupported is the positive class.")
    print(f"True positives: {counts[lora.UNSUPPORTED, lora.UNSUPPORTED]:,}. "
          f"False positives: {counts[lora.SUPPORTED, lora.UNSUPPORTED]:,}. "
          f"False negatives: {counts[lora.UNSUPPORTED, lora.SUPPORTED]:,}.")
    lora.write_csv(output, ({key: row[key] for key in lora.PREDICTION_FIELDS} for row in test),
                   lora.PREDICTION_FIELDS)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
