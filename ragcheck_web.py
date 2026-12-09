"""Local RAGCheck website. Run with python ragcheck_web.py."""

import json
import re
import sys
from pathlib import Path
from io import BytesIO
from zipfile import BadZipFile, ZipFile
from pypdf.errors import PyPdfError

from functools import lru_cache
from flask import Flask, render_template_string, request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
ADAPTER = RESULTS / "deberta_lora_10k_adapter"
CUTOFF = 0.7617157697677613
MAX_LENGTH = 256
BORDERLINE_CUTOFF = 0.85


@lru_cache(maxsize=1)
def load_verifier():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    import lora_claim_verifier as lora

    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER))
    base = AutoModelForSequenceClassification.from_pretrained(
        lora.MODEL_ID,
        num_labels=2,
        id2label={0: lora.SUPPORTED, 1: lora.UNSUPPORTED},
        label2id=lora.LABEL_TO_ID,
        ignore_mismatched_sizes=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False)
    model = model.to(device).eval()
    _, train_chunks = lora.load_split("train", set())
    return model, tokenizer, device, lora.fit_vectorizer(train_chunks)


def table_cells(line):
    return tuple(cell.strip() for cell in line.strip().strip("|").split("|"))


def evidence_chunks(evidence):
    """Yield intact prose sentences and table rows with their column names."""
    from source_sentences import split_source_sentences

    lines = evidence.splitlines()
    pending = []
    prose_context = []
    index = 0

    def flush():
        text = " ".join(pending).strip()
        pending.clear()
        for sentence in split_source_sentences(text):
            prose_context.append(sentence)
            yield sentence, None

    while index < len(lines):
        line = lines[index].strip()
        separator = table_cells(lines[index + 1]) if index + 1 < len(lines) else ()
        headers = table_cells(line)
        if (
            len(headers) >= 2 and len(separator) == len(headers)
            and all(headers) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in separator)
        ):
            yield from flush()
            # Carry short preceding prose so table units and definitions remain visible.
            context = []
            for sentence in reversed(prose_context[-5:]):
                if len(" ".join([sentence, *context]).split()) > 72:
                    break
                context.insert(0, sentence)
            index += 2
            while index < len(lines) and "|" in lines[index]:
                cells = table_cells(lines[index])
                if len(cells) != len(headers) or not cells[0]:
                    break
                row = "; ".join(f"{header}: {value}" for header, value in zip(headers, cells) if value)
                yield "\n".join([row, *context]), cells[0]
                index += 1
            prose_context.clear()
            continue
        if not line:
            yield from flush()
        elif re.match(r"^(?:[-*•]|\d+[.)])\s+", line):
            yield from flush()
            pending.append(line)
        else:
            pending.append(line)
        index += 1
    yield from flush()


def best_evidence_index(claim, candidates, similarities):
    # An explicitly named row is a better starting point for a table lookup
    # than a different row which happens to contain the claimed number.
    named = [
        i for i, (_, name) in enumerate(candidates)
        if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", claim, re.IGNORECASE)
    ]
    best = int(similarities.argmax())
    if named and (candidates[best][1] is not None or not similarities[best]):
        return max(named, key=lambda i: similarities[i])
    return best


def render_docx_table(table):
    rows = [
        [" ".join(cell.text.split()).replace("|", "/") for cell in row.cells]
        for row in table.rows
    ]
    if not rows:
        return ""
    if len(rows) < 2 or len(rows[0]) < 2:
        return "\n".join(" ".join(row) for row in rows)
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in (rows[0], ["---"] * len(rows[0]), *rows[1:])
    )


def evidence_window(candidates, index, fits):
    """Expand a prose match by one intact sentence on each side."""
    anchor, row = candidates[index]
    if row is not None:
        return anchor  # Table rows already carry their definitions.
    start = end = index
    if index > 0 and candidates[index - 1][1] is None:
        before = candidates[index - 1][0] + "\n" + anchor
        if fits(before):
            start -= 1
    if index + 1 < len(candidates) and candidates[index + 1][1] is None:
        after = "\n".join(candidates[i][0] for i in range(start, index + 2))
        if fits(after):
            end += 1
    return "\n".join(candidates[i][0] for i in range(start, end + 1))


def check_claims(evidence, claims, *, anchor_only=False):
    import torch

    model, tokenizer, device, vectorizer = load_verifier()
    candidates = list(evidence_chunks(evidence))
    if not candidates:
        raise ValueError("No usable sentences or table rows found in the source.")
    chunks = [text for text, _ in candidates]
    similarities = (
        vectorizer.transform(claims) @ vectorizer.transform(chunks).T
    ).toarray()
    results = []
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
    ):
        for claim, scores in zip(claims, similarities, strict=True):
            index = best_evidence_index(claim, candidates, scores)
            window = candidates[index][0] if anchor_only else evidence_window(
                candidates, index,
                lambda text: len(tokenizer(text, claim, truncation=False, verbose=False)["input_ids"])
                <= MAX_LENGTH,
            )
            batch = tokenizer(
                window, claim, truncation="longest_first",
                max_length=MAX_LENGTH, return_tensors="pt",
            ).to(device)
            score = model(**batch).logits.float().softmax(dim=-1)[0, 0].item()
            results.append((claim, window, float(scores[index]), score))
    return str(device), results


UPLOAD_LIMIT = 10 * 1024 * 1024
SOURCE_LIMIT = 200_000


def claim_spans(answer):
    from build_claim_dataset import sentence_ranges

    boundaries = re.compile(r"\n[ \t]*\r?\n+|(?m:^[ \t]*(?:[-*•]|\d+[.)])[ \t]+)")
    cursor = 0
    blocks = []
    for boundary in boundaries.finditer(answer):
        blocks.append((cursor, boundary.start()))
        cursor = boundary.end()
    blocks.append((cursor, len(answer)))

    for left, right in blocks:
        words = list(re.finditer(r"\S+", answer[left:right]))
        if not words:
            continue
        normalized = " ".join(word.group() for word in words)
        offsets = []
        for word in words:
            if offsets:
                offsets.append(left + word.start() - 1)
            offsets.extend(range(left + word.start(), left + word.end()))
        for start, end in sentence_ranges(normalized):
            yield offsets[start], offsets[end - 1] + 1, normalized[start:end]


def highlight_answer(answer, spans, results):
    cursor = 0
    parts = []
    for (start, end, _), (_, _, _, score) in zip(spans, results, strict=True):
        parts.append((answer[cursor:start], "", None))
        status = ("unsupported" if score < CUTOFF else
                  "borderline" if score < BORDERLINE_CUTOFF else "")
        parts.append((answer[start:end], status, score))
        cursor = end
    parts.append((answer[cursor:], "", None))
    return parts


def extract_document(upload):
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in {".txt", ".pdf", ".docx"}:
        raise ValueError("Choose a PDF, DOCX, or TXT document.")
    raw = upload.stream.read(UPLOAD_LIMIT + 1)
    if len(raw) > UPLOAD_LIMIT:
        raise ValueError("Choose a document under 10 MB.")
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(raw))
            if reader.is_encrypted:
                raise ValueError("Upload an unlocked PDF.")
            if len(reader.pages) > 200:
                raise ValueError("Choose a PDF with up to 200 pages.")
            pieces = (page.extract_text() or "" for page in reader.pages)
        elif suffix == ".docx":
            from docx import Document
            from docx.table import Table

            with ZipFile(BytesIO(raw)) as archive:
                if sum(item.file_size for item in archive.infolist()) > 40 * 1024 * 1024:
                    raise ValueError("The DOCX is too large after decompression.")
            document = Document(BytesIO(raw))
            pieces = (
                render_docx_table(block)
                if isinstance(block, Table) else block.text
                for block in document.iter_inner_content()
            )
        else:
            encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            pieces = [raw.decode(encoding)]
        chunks, length = [], 0
        for piece in pieces:
            length += len(piece) + 1
            if length > SOURCE_LIMIT:
                raise ValueError("The source exceeds 200,000 characters. Upload a smaller excerpt.")
            chunks.append(piece)
    except UnicodeDecodeError as exc:
        raise ValueError("Save the TXT file as UTF-8 or UTF-16 and try again.") from exc
    except (OSError, BadZipFile, KeyError, RuntimeError, PyPdfError) as exc:
        raise ValueError("Could not read the document. Try exporting it as TXT.") from exc
    text = "\n".join(chunks).strip()
    if not text:
        raise ValueError("No readable text found. For a scanned PDF, run OCR first or upload a text copy.")
    return text


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = UPLOAD_LIMIT + 256 * 1024


@app.errorhandler(413)
def upload_too_large(_error):
    return "Upload too large. Go back and choose a document under 10 MB.", 413
PAGE = """
<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAGCheck</title>
<style>
:root{color-scheme:dark}body{background:#0d1421;color:#ecf2fa;font:16px system-ui;margin:0}
main{max-width:880px;margin:auto;padding:clamp(20px,5vw,56px)}
h1{font-size:clamp(44px,9vw,72px);letter-spacing:-.06em;margin:10px 0}
small,p{color:#b3c2d8}small{letter-spacing:.08em}
form,article,details,.benchmark{background:#151f2e;border:1px solid #30405a;border-radius:14px;padding:20px;margin:20px 0}
label{display:block;font-weight:700;margin:0 0 8px}
textarea{box-sizing:border-box;width:100%;min-height:105px;margin:0 0 18px;padding:12px;border:1px solid #445674;border-radius:8px;background:#0d1421;color:inherit;font:inherit}
button{background:#80e7cf;color:#09241e;border:0;border-radius:8px;padding:12px 18px;font:inherit;font-weight:750;cursor:pointer}
strong.supported{color:#80e7cf}strong.unsupported,[role=alert]{color:#ffb1a5}
blockquote{margin-left:0;padding-left:14px;border-left:3px solid #445674;white-space:pre-wrap;overflow-wrap:anywhere}
summary{cursor:pointer}pre{overflow:auto}output{margin-left:10px}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:10px;border-bottom:1px solid #30405a;white-space:nowrap}th:first-child,td:first-child{text-align:left}tr.best{color:#80e7cf}a{color:#80e7cf}
.answer-result{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.85;background:#151f2e;border:1px solid #30405a;border-radius:12px;padding:18px}
mark{border-radius:3px;padding:2px 0;color:#211818;box-decoration-break:clone;-webkit-box-decoration-break:clone}
mark.unsupported{background:#f49a99}mark.borderline{background:#fff0bd}
.legend{display:flex;flex-wrap:wrap;gap:12px}
.legend mark{padding:2px 7px}
</style>
<main>
<small>EVIDENCE VERIFICATION</small>
<h1>RAGCheck</h1>
<p>Check whether your source supports claims from an AI answer.</p>
<p>Live verifier: DeBERTa + LoRA. <a href="#benchmarks">See held-out results</a>.</p>
<form method="post" enctype="multipart/form-data" onsubmit="this.querySelector('button').disabled=true; this.querySelector('output').textContent='Checking claims…'">
<label for="source">1. Upload your source document</label>
<input type="file" id="source" name="source" accept=".pdf,.docx,.txt">
<p>PDF, DOCX, or TXT, up to 10 MB. Scanned PDFs need a text layer.</p>
<details><summary>Or paste source text</summary>
<label for="evidence">Source text</label>
<textarea id="evidence" name="evidence" maxlength="200000">{{ evidence }}</textarea>
</details>
<label for="claims">2. Paste the answer or claims to check</label>
<textarea id="claims" name="claims" required maxlength="12000" placeholder="Paste the full answer here.">{{ claims }}</textarea>
<p>RAGCheck splits the text into sentences and list items before checking them.</p>
<button>Check claims</button><output aria-live="polite"></output>
</form>
{% if error %}<p role="alert">{{ error }}</p>{% endif %}
{% if results %}
<p>Source: {{ source_name }}</p>
<h2>{{ flagged }} of {{ results|length }} claims flagged</h2>
<p class="legend"><mark class="unsupported">Unsupported</mark><mark class="borderline">Borderline support</mark><span>Unhighlighted: above the borderline range</span></p>
<div class="answer-result" aria-label="Checked answer">{% for text, status, score in highlighted %}{% if status %}<mark class="{{ status }}" title="{{ 'Unsupported' if status == 'unsupported' else 'Borderline support' }}: {{ '%.3f'|format(score) }}">{{ text }}</mark>{% else %}{{ text }}{% endif %}{% endfor %}</div>
<p>Red: below {{ '%.3f'|format(cutoff) }}. Pale yellow: from that cutoff up to {{ '%.2f'|format(borderline) }}. The pale yellow band is a review cue.</p>
<details><summary>Evidence and scores by claim</summary>
{% for claim, chunk, similarity, score in results %}
<article>
<strong class="{{ 'unsupported' if score < cutoff else 'supported' }}">{{ 'Unsupported' if score < cutoff else 'Supported' }}</strong>
<span> · Model support score {{ '%.3f'|format(score) }}</span>
<h3>{{ claim }}</h3>
<details><summary>Retrieved evidence window</summary><blockquote>{{ chunk }}</blockquote>
{% if not similarity %}<p>No matching vocabulary found by the retriever.</p>{% endif %}
</details>
</article>
{% endfor %}
</details>
{% endif %}
<section class="benchmark" id="benchmarks">
<h2>RAGTruth benchmark</h2>
<p>Unsupported is the positive class. All models were evaluated on {{ '{:,}'.format(benchmark.test_claims) }} held-out claims.</p>
<div class="table-wrap"><table>
<thead><tr><th scope="col">Model</th><th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th><th scope="col">ROC-AUC</th></tr></thead>
<tbody>{% for name, precision, recall, f1, auc in benchmark.rows %}
<tr{% if name == 'LoRA hybrid' %} class="best"{% endif %}><th scope="row">{{ name }}</th><td>{{ '%.2f'|format(precision) }}%</td><td>{{ '%.2f'|format(recall) }}%</td><td>{{ '%.2f'|format(f1) }}%</td><td>{{ '%.4f'|format(auc) }}</td></tr>
{% endfor %}</tbody>
</table></div>
<p>The LoRA hybrid had the highest overall F1. Standalone LoRA caught more unsupported claims.</p>
<details><summary>F1 by task</summary>
<div class="table-wrap"><table>
<thead><tr><th scope="col">Task</th><th scope="col">Claims</th><th scope="col">LoRA</th><th scope="col">LoRA hybrid</th></tr></thead>
<tbody>{% for task, count, lora_f1, hybrid_f1 in benchmark.lora_by_task %}
<tr><th scope="row">{{ task }}</th><td>{{ '{:,}'.format(count) }}</td><td>{{ '%.2f'|format(lora_f1) }}%</td><td>{{ '%.2f'|format(hybrid_f1) }}%</td></tr>
{% endfor %}</tbody>
</table></div>
</details>
</section>
</main>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    evidence, claims, source_name = "", "", "Pasted text"
    results, error, highlighted = [], "", []
    if request.method == "POST":
        evidence = request.form.get("evidence", "")
        claims = request.form.get("claims", "")
        upload = request.files.get("source")
        try:
            if len(claims) > 12000:
                raise ValueError("Use an answer with at most 12,000 characters.")
            spans = list(claim_spans(claims))
            lines = [text for _, _, text in spans]
            if not lines or len(lines) > 25:
                raise ValueError("Paste an answer with 1 to 25 sentences or list items.")
            if upload and upload.filename:
                source_name = upload.filename
                source = extract_document(upload)
            else:
                source = evidence.strip()
            if not source or len(source) > SOURCE_LIMIT:
                raise ValueError("Upload a source document or paste up to 200,000 characters.")
            if not (ADAPTER / "adapter_config.json").is_file():
                raise ValueError("Place the saved adapter in results/deberta_lora_10k_adapter/.")
            _, results = check_claims(source, lines)
            highlighted = highlight_answer(claims, spans, results)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            error = str(exc)
    benchmark = json.loads((RESULTS / "ragcheck_benchmarks.json").read_text(encoding="utf-8"))
    return render_template_string(
        PAGE, evidence=evidence, claims=claims, results=results, error=error,
        cutoff=CUTOFF, flagged=sum(row[3] < CUTOFF for row in results),
        benchmark=benchmark, source_name=source_name,
        highlighted=highlighted, borderline=BORDERLINE_CUTOFF,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
