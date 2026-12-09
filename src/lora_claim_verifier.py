"""Fine-tune a LoRA adapter for source-local RAGTruth claim verification.

Each claim is paired with its highest TF-IDF source-local evidence chunk.  The
base DeBERTa checkpoint stays frozen; only LoRA adapters and the binary
classification head are trained.  The default settings intentionally run a
10,000-claim feasibility experiment and never read the test split.
"""

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.metrics import confusion_matrix, roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from tfidf_retrieval_baseline import (
    CLAIM_FIELDS,
    RESULTS_DIR,
    SUPPORTED,
    TASKS,
    UNSUPPORTED,
    classification_metrics,
    fit_vectorizer,
    load_split,
    source_similarities,
    validation_thresholds,
    write_csv,
)


MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
LABEL_TO_ID = {SUPPORTED: 0, UNSUPPORTED: 1}
PREDICTION_FIELDS = (
    *CLAIM_FIELDS,
    "true_label",
    "predicted_label",
    "support_score",
    "best_evidence_chunk_index",
    "best_evidence_chunk",
)


def deterministic_sample(claims, maximum, seed):
    """Select a reproducible random subset without changing class labels."""
    if maximum is None or maximum >= len(claims):
        return claims
    ranked = sorted(
        claims,
        key=lambda claim: hashlib.sha256(
            f"{seed}:{claim['claim_id']}".encode("utf-8")
        ).digest(),
    )
    return ranked[:maximum]


def stratified_training_sample(claims, maximum, seed, unsupported_fraction):
    """Change the class mix without repeating claim IDs."""
    n_unsupported = round(maximum * unsupported_fraction)
    if not 0 < n_unsupported < maximum:
        raise ValueError("The requested sample must include both classes.")
    selected = []
    for label, count in ((UNSUPPORTED, n_unsupported),
                         (SUPPORTED, maximum - n_unsupported)):
        pool = [claim for claim in claims if claim["true_label"] == label]
        if len(pool) < count:
            raise ValueError(f"Need {count:,} {label} claims, found {len(pool):,}.")
        selected.extend(deterministic_sample(pool, count, seed))
    return selected


def mixed_hard_sample(scored_pool, maximum, seed, unsupported_fraction, hard_fraction):
    """Mine examples the existing verifier gets wrong, with random replay for balance."""
    n_unsupported = round(maximum * unsupported_fraction)
    selected = []
    counts = {}
    for label, count in ((UNSUPPORTED, n_unsupported),
                         (SUPPORTED, maximum - n_unsupported)):
        pool = [row for row in scored_pool if row["true_label"] == label]
        if not 0 < count <= len(pool):
            raise ValueError(f"Cannot select {count:,} {label} claims from {len(pool):,}.")
        hard_count = round(count * hard_fraction)
        # High support is wrong for unsupported claims; low support is wrong for supported ones.
        order = sorted(pool, key=lambda row: row["support_score"], reverse=label == UNSUPPORTED)
        hard = order[:hard_count]
        random_rows = deterministic_sample(order[hard_count:], count - hard_count, seed)
        selected.extend(hard + random_rows)
        counts[label] = {"hard": len(hard), "random": len(random_rows)}
    return selected, counts


def attach_best_evidence(vectorizer, claims, chunks_by_source):
    """Pair every claim with only its best TF-IDF chunk from its own source."""
    for chunks, indices, similarities in source_similarities(vectorizer, claims, chunks_by_source):
        for claim_index, scores in zip(indices, similarities):
            best_index = int(scores.argmax())
            claims[claim_index].update(
                best_evidence_chunk_index=best_index,
                best_evidence_chunk=chunks[best_index],
            )


class ClaimEvidenceDataset(Dataset):
    def __init__(self, claims, tokenizer, max_length):
        self.claims = claims
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.claims)

    def __getitem__(self, index):
        claim = self.claims[index]
        encoded = self.tokenizer(
            claim["best_evidence_chunk"],
            claim["claim_text"],
            truncation="longest_first",
            max_length=self.max_length,
        )
        encoded["labels"] = LABEL_TO_ID[claim["true_label"]]
        return encoded


def make_loader(claims, tokenizer, max_length, batch_size, shuffle, seed):
    dataset = ClaimEvidenceDataset(claims, tokenizer, max_length)
    generator = torch.Generator().manual_seed(seed)

    def collate(rows):
        labels = torch.tensor([row.pop("labels") for row in rows], dtype=torch.long)
        batch = tokenizer.pad(rows, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        collate_fn=collate,
    )


def move_to_device(batch, device):
    return {name: value.to(device) for name, value in batch.items()}


def train_epoch(model, loader, optimizer, scaler, device, accumulation_steps):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    for step, batch in enumerate(loader, start=1):
        batch = move_to_device(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = model(**batch).loss / accumulation_steps
        scaler.scale(loss).backward()
        if step % accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item() * accumulation_steps
    return total_loss / len(loader)


@torch.inference_mode()
def score_claims(model, loader, claims, device):
    model.eval()
    position = 0
    for batch in loader:
        labels = batch.pop("labels")
        batch = move_to_device(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            probabilities = model(**batch).logits.float().softmax(dim=-1).cpu().numpy()
        for label, scores in zip(labels.tolist(), probabilities, strict=True):
            claim = claims[position]
            expected = LABEL_TO_ID[claim["true_label"]]
            if label != expected:
                raise ValueError("Data-loader labels and claims are misaligned")
            claim["support_score"] = float(scores[LABEL_TO_ID[SUPPORTED]])
            position += 1
    if position != len(claims):
        raise ValueError("Missing predictions")


def evaluate(claims):
    labels = np.array([claim["true_label"] == UNSUPPORTED for claim in claims])
    scores = np.array([claim["support_score"] for claim in claims])
    predictions = np.array([claim["predicted_label"] == UNSUPPORTED for claim in claims])
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[False, True]).ravel()
    metrics = classification_metrics(tn, fp, fn, tp)
    metrics["roc_auc"] = roc_auc_score(labels, -scores) if labels.any() and not labels.all() else None
    return metrics


def evaluate_scopes(claims):
    rows = []
    for name, subset in (("Overall", claims), *(
        (task, [claim for claim in claims if claim["task_type"] == task]) for task in TASKS
    )):
        metrics = evaluate(subset)
        rows.append((name, len(subset), metrics))
    return rows


def write_report(path, args, train_count, validation, test, threshold):
    lines = [
        "RAGTruth DeBERTa LoRA claim verifier",
        f"Base checkpoint: {args.model}",
        "Base DeBERTa weights are frozen. LoRA adapters and the binary classifier head are trained.",
        "Each claim uses the highest TF-IDF chunk from its own source as evidence.",
        f"Training claims: {train_count:,}; epochs: {args.epochs}; max length: {args.max_length}.",
        f"Validation support cutoff: {threshold!r}",
        "Unsupported is the positive class. Prediction is unsupported when support is below the cutoff.",
        "",
    ]
    for split_name, claims in (("Validation", validation), ("Test", test)):
        if not claims:
            continue
        lines.append(split_name)
        lines.append(
            f"{'Scope':<10} {'Claims':>8} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} "
            f"{'F1':>10} {'ROC-AUC':>10}  Confusion matrix"
        )
        for scope, count, metrics in evaluate_scopes(claims):
            auc = "N/A" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.6f}"
            matrix = f"[[{metrics['tn']}, {metrics['fp']}], [{metrics['fn']}, {metrics['tp']}]]"
            lines.append(
                f"{scope:<10} {count:>8,} {metrics['accuracy']:>10.6f} {metrics['precision']:>10.6f} "
                f"{metrics['recall']:>10.6f} {metrics['f1']:>10.6f} {auc:>10}  {matrix}"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--run-name", default="deberta_lora_feasibility")
    parser.add_argument("--max-train-claims", type=int, default=10_000)
    parser.add_argument("--max-validation-claims", type=int, default=2_000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-adapter", type=Path,
                        help="Continue training a saved LoRA adapter with a fresh optimizer.")
    parser.add_argument("--original-train-claims", type=int, default=10_000,
                        help="Size of the original sample to exclude when resuming.")
    parser.add_argument("--original-seed", type=int, default=42,
                        help="Seed used to select the original training sample.")
    parser.add_argument("--unsupported-fraction", type=float,
                        help="Target fraction of unsupported claims in the training sample.")
    parser.add_argument("--mine-candidates", type=int, default=0,
                        help="Score this many training candidates with the resumed adapter.")
    parser.add_argument("--hard-fraction", type=float, default=0.75,
                        help="Fraction of each training class selected by model error.")
    parser.add_argument("--exclude-continue-5k", action="store_true",
                        help="Also exclude the prior 5K continuation sample (seed 137, 30%% unsupported).")
    parser.add_argument("--min-recall", type=float, default=0.0,
                        help="Minimum validation recall when selecting the cutoff.")
    parser.add_argument("--run-test", action="store_true", help="Evaluate test after validation; omit for feasibility runs.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build before running LoRA.")
    if min(args.max_train_claims, args.max_validation_claims, args.epochs, args.batch_size,
           args.gradient_accumulation, args.max_length, args.original_train_claims) < 1:
        parser.error("All count and length arguments must be positive")
    if args.unsupported_fraction is not None and not 0 < args.unsupported_fraction < 1:
        parser.error("--unsupported-fraction must be between 0 and 1")
    if not 0 <= args.hard_fraction <= 1:
        parser.error("--hard-fraction must be between 0 and 1")
    if args.mine_candidates < 0 or (args.mine_candidates and (
        args.mine_candidates < args.max_train_claims
        or args.resume_adapter is None or args.unsupported_fraction is None
    )):
        parser.error("Mining requires a saved adapter, a class fraction, and a pool at least as large as the training sample")
    if args.exclude_continue_5k and not args.resume_adapter:
        parser.error("--exclude-continue-5k requires --resume-adapter")
    if not 0 <= args.min_recall <= 1:
        parser.error("--min-recall must be between 0 and 1")
    if args.resume_adapter:
        if not (args.resume_adapter / "adapter_config.json").is_file():
            parser.error(f"Adapter not found: {args.resume_adapter}")
        if (RESULTS_DIR / f"{args.run_name}_adapter").resolve() == args.resume_adapter.resolve():
            parser.error("--run-name must differ from the saved adapter name")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(device)}", flush=True)

    seen_sources = set()
    train, train_chunks = load_split("train", seen_sources)
    vectorizer = fit_vectorizer(train_chunks)
    if args.resume_adapter:
        original = deterministic_sample(train, args.original_train_claims, args.original_seed)
        previous_ids = {row["claim_id"] for row in original}
        train = [row for row in train if row["claim_id"] not in previous_ids]
        del original, previous_ids
        if args.exclude_continue_5k:
            previous = stratified_training_sample(train, 5_000, 137, 0.30)
            previous_ids = {row["claim_id"] for row in previous}
            train = [row for row in train if row["claim_id"] not in previous_ids]
            del previous, previous_ids
        if not train:
            parser.error("No unseen training claims remain after excluding the original sample.")
    if args.unsupported_fraction is None:
        train = deterministic_sample(train, args.max_train_claims, args.seed)
    else:
        train = stratified_training_sample(
            train, args.mine_candidates or args.max_train_claims, args.seed, args.unsupported_fraction
        )
    attach_best_evidence(vectorizer, train, train_chunks)
    del train_chunks

    validation, validation_chunks = load_split("validation", seen_sources)
    validation = deterministic_sample(validation, args.max_validation_claims, args.seed)
    attach_best_evidence(vectorizer, validation, validation_chunks)
    del validation_chunks

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label={0: SUPPORTED, 1: UNSUPPORTED},
        label2id=LABEL_TO_ID,
        ignore_mismatched_sizes=True,
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["query_proj", "value_proj"],
        modules_to_save=["classifier"],
    )
    model = (
        PeftModel.from_pretrained(base, str(args.resume_adapter), is_trainable=True)
        if args.resume_adapter else get_peft_model(base, lora)
    ).to(device)
    model.print_trainable_parameters()

    if args.mine_candidates:
        for start in range(0, len(train), 500):
            batch = train[start:start + 500]
            loader = make_loader(batch, tokenizer, args.max_length, args.batch_size, False, args.seed)
            score_claims(model, loader, batch, device)
            print(f"Mining: {start + len(batch):,}/{len(train):,} training candidates scored.", flush=True)
        train, counts = mixed_hard_sample(
            train, args.max_train_claims, args.seed, args.unsupported_fraction, args.hard_fraction
        )
        print(f"Training mix: {counts}", flush=True)

    unsupported_count = sum(row["true_label"] == UNSUPPORTED for row in train)
    print(f"Training: {len(train):,} claims, {unsupported_count:,} unsupported.", flush=True)
    train_loader = make_loader(train, tokenizer, args.max_length, args.batch_size, True, args.seed)
    validation_loader = make_loader(validation, tokenizer, args.max_length, args.batch_size, False, args.seed)
    optimizer = AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                      lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda")
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, scaler, device, args.gradient_accumulation)
        print(f"Epoch {epoch}/{args.epochs}: training loss {loss:.6f}", flush=True)

    score_claims(model, validation_loader, validation, device)
    thresholds = validation_thresholds(validation, "support_score")
    best = max((row for row in thresholds if row["recall"] >= args.min_recall),
               key=lambda row: row["f1"])
    threshold = best["threshold"]
    for claim in validation:
        claim["predicted_label"] = UNSUPPORTED if claim["support_score"] < threshold else SUPPORTED
    print(f"Frozen validation threshold: {threshold!r} "
          f"(precision {best['precision']:.2%}, recall {best['recall']:.2%}, "
          f"F1 {best['f1']:.2%}).", flush=True)
    high_recall = max((row for row in thresholds if row["recall"] >= 0.80),
                      key=lambda row: (row["precision"], row["recall"]))
    print(f"Best validation precision at recall >= 80%: {high_recall['precision']:.2%} "
          f"(recall {high_recall['recall']:.2%}, F1 {high_recall['f1']:.2%})", flush=True)

    test = []
    if args.run_test:
        test, test_chunks = load_split("test", seen_sources)
        attach_best_evidence(vectorizer, test, test_chunks)
        test_loader = make_loader(test, tokenizer, args.max_length, args.batch_size, False, args.seed)
        score_claims(model, test_loader, test, device)
        for claim in test:
            claim["predicted_label"] = UNSUPPORTED if claim["support_score"] < threshold else SUPPORTED

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS_DIR / f"{args.run_name}_validation_thresholds.csv", thresholds, list(best))
    write_csv(
        RESULTS_DIR / f"{args.run_name}_validation_predictions.csv",
        ({field: claim[field] for field in PREDICTION_FIELDS} for claim in validation),
        PREDICTION_FIELDS,
    )
    if test:
        write_csv(
            RESULTS_DIR / f"{args.run_name}_test_predictions.csv",
            ({field: claim[field] for field in PREDICTION_FIELDS} for claim in test),
            PREDICTION_FIELDS,
        )
    model.save_pretrained(RESULTS_DIR / f"{args.run_name}_adapter")
    tokenizer.save_pretrained(RESULTS_DIR / f"{args.run_name}_adapter")
    write_report(RESULTS_DIR / f"{args.run_name}_metrics.txt", args, len(train), validation, test, threshold)
    print(f"Saved LoRA adapter and metrics under results/{args.run_name}_*", flush=True)


if __name__ == "__main__":
    main()
