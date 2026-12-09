import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent
CLAIMS = ROOT / "data" / "processed" / "test_claims.jsonl"
RESPONSES = ROOT.parent / "RAGTruth" / "dataset" / "response.jsonl"
RESULTS = ROOT / "results"

# "lettucedect" is the actual spelling in the Hugging Face checkpoint ID.
MODEL = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
REVISION = "bbd77832f52f9bd87546a3924c032467921f5c34"
CUTOFF = 0.5
PREFIX = "lettucedetect_base_v1"


def read_jsonl(path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if line.startswith("version https://git-lfs"):
                raise ValueError(f"{path} is a Git LFS pointer, not the dataset.")
            if line.strip():
                yield json.loads(line)


def load_test_data():
    groups = {}
    claim_ids = set()

    for row in read_jsonl(CLAIMS):
        rid = str(row["response_id"])
        sid = str(row["source_id"])
        cid = row["claim_id"]

        if row["split"] != "test" or cid in claim_ids:
            raise ValueError(f"Unexpected split or duplicate claim: {cid}")
        if row["claim_label"] not in {"supported", "unsupported"}:
            raise ValueError(f"Unexpected gold label: {cid}")
        claim_ids.add(cid)

        group = groups.setdefault(
            rid, {"source_id": sid, "prompt": row["prompt"], "claims": []}
        )
        if group["source_id"] != sid or group["prompt"] != row["prompt"]:
            raise ValueError(f"Inconsistent source or prompt: {cid}")

        group["claims"].append({
            key: row[key] for key in (
                "claim_id", "task_type", "claim_text",
                "claim_start", "claim_end", "claim_label",
            )
        })

    test_sources = {group["source_id"] for group in groups.values()}

    for row in read_jsonl(RESPONSES):
        rid = str(row["id"])
        sid = str(row["source_id"])

        if sid in test_sources and row["split"] != "test":
            raise ValueError(f"Test source {sid} also occurs outside the test split.")
        if rid not in groups:
            continue

        group = groups[rid]
        if (row["split"] != "test" or row["quality"] != "good"
                or sid != group["source_id"] or "answer" in group):
            raise ValueError(f"Unexpected raw response: {rid}")

        answer = row["response"]
        group["answer"] = answer

        # Check the gold labels and offsets; neither is passed into the model.
        for claim in group["claims"]:
            a, b = claim["claim_start"], claim["claim_end"]
            if not (0 <= a < b <= len(answer)) or answer[a:b] != claim["claim_text"]:
                raise ValueError(f"Claim offset mismatch: {claim['claim_id']}")
            overlaps = any(a < span["end"] and span["start"] < b for span in row["labels"])
            if overlaps != (claim["claim_label"] == "unsupported"):
                raise ValueError(f"Gold label mismatch: {claim['claim_id']}")

    if any("answer" not in group for group in groups.values()):
        raise ValueError("Some claims could not be matched to their original answers.")

    size = (len(claim_ids), len(groups), len(test_sources))
    if size != (18969, 2675, 450):
        raise ValueError(f"Unexpected test cohort (claims, responses, sources): {size}")

    print("Verified 18,969 claims, 2,675 responses, and 450 test sources.", flush=True)
    return groups


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run with the project's GPU-enabled .venv.")

    print(f"Loading LettuceDetect on {torch.cuda.get_device_name(0)}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    config.reference_compile = False  # Avoid requiring Triton on Windows.

    if not tokenizer.is_fast or config.num_labels != 2:
        raise ValueError("Unexpected tokenizer or classifier configuration.")

    model = AutoModelForTokenClassification.from_pretrained(
        MODEL,
        revision=REVISION,
        config=config,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        use_safetensors=True,
    ).to("cuda").eval()

    return tokenizer, model


@torch.inference_mode()
def score_response(tokenizer, model, group):
    # The original RAGTruth prompt already contains the instructions and source.
    encoded = tokenizer(
        group["prompt"],
        group["answer"],
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=False,
    )
    sequence_ids = encoded.sequence_ids(0)
    offsets = encoded["offset_mapping"][0].tolist()

    if len(sequence_ids) > 4096:
        raise ValueError(f"Input has {len(sequence_ids)} tokens; refusing to drop evidence.")

    logits = model(
        input_ids=encoded["input_ids"].to("cuda"),
        attention_mask=encoded["attention_mask"].to("cuda"),
    ).logits[0]
    probabilities = logits.float().softmax(dim=-1)[:, 1].cpu().tolist()

    # Sequence 1 is the answer. Source tokens must never flag a claim.
    tokens = [
        (start, end, prob)
        for seq, (start, end), prob in zip(sequence_ids, offsets, probabilities)
        if seq == 1 and start < end
    ]
    if not all(math.isfinite(prob) for _, _, prob in tokens):
        raise ValueError("Model produced a nonfinite probability.")

    risks = []
    for claim in group["claims"]:
        a, b = claim["claim_start"], claim["claim_end"]
        scores = [prob for start, end, prob in tokens if start < b and a < end]
        if not scores:
            raise ValueError(f"No answer tokens overlap {claim['claim_id']}")
        risks.append(max(scores))

    return risks


def metric_line(scope, counts):
    tp = counts[True, True]
    fp = counts[False, True]
    fn = counts[True, False]
    tn = counts[False, False]

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)

    return (
        f"{scope}: {tp + fp + fn + tn:,} claims | precision {precision:.2%} | "
        f"recall {recall:.2%} | F1 {f1:.2%} | TP={tp}, FP={fp}, FN={fn}, TN={tn}"
    )


def main():
    groups = load_test_data()
    tokenizer, model = load_model()
    RESULTS.mkdir(exist_ok=True)

    counts = {}
    records = []
    with sqlite3.connect(RESULTS / f"{PREFIX}_cache.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, risks TEXT NOT NULL)")

        for i, (rid, group) in enumerate(groups.items(), start=1):
            claims = group["claims"]
            signature = [
                "claimmax-v1", REVISION, "cuda", rid, group["prompt"], group["answer"],
                [(c["claim_id"], c["claim_start"], c["claim_end"]) for c in claims],
            ]
            key = hashlib.sha256(json.dumps(signature, ensure_ascii=False).encode()).hexdigest()
            cached = db.execute("SELECT risks FROM cache WHERE key=?", (key,)).fetchone()

            if cached:
                risks = json.loads(cached[0])
            else:
                risks = score_response(tokenizer, model, group)
                db.execute("INSERT INTO cache VALUES (?, ?)", (key, json.dumps(risks)))

            for claim, risk in zip(claims, risks, strict=True):
                flagged = risk > CUTOFF
                gold = claim["claim_label"] == "unsupported"
                for scope in ("Overall", claim["task_type"]):
                    counts.setdefault(scope, Counter())[gold, flagged] += 1

                records.append({
                    "response_id": rid,
                    "source_id": group["source_id"],
                    "claim_id": claim["claim_id"],
                    "task_type": claim["task_type"],
                    "claim_text": claim["claim_text"],
                    "true_label": claim["claim_label"],
                    "predicted_label": "unsupported" if flagged else "supported",
                    "support_score": 1 - risk,
                    "max_unsupported_token_score": risk,
                })

            if i == 1 or i % 25 == 0 or i == len(groups):
                db.commit()
                print(
                    f"{i:,}/{len(groups):,} responses | "
                    f"{len(records):,}/18,969 claims",
                    flush=True,
                )

    if len(records) != 18969:
        raise ValueError("Incomplete run; no final metrics written.")

    predictions = RESULTS / f"{PREFIX}_test_predictions.csv"
    with predictions.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    lines = [
        f"External frozen checkpoint: {MODEL}@{REVISION}",
        f"Official test split. Unsupported is positive. Fixed token cutoff: {CUTOFF}.",
        *(metric_line(scope, counts[scope]) for scope in ("Overall", "QA", "Summary", "Data2txt")),
    ]
    metrics = RESULTS / f"{PREFIX}_test_metrics.txt"
    metrics.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nSaved metrics: {metrics}\nSaved predictions: {predictions}")


if __name__ == "__main__":
    main()