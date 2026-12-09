# RAG Hallucination Detection

This project investigates whether NLP models can detect unsupported claims in retrieval-augmented generation (RAG) responses.

## Research Question

Can semantic similarity and Natural Language Inference models identify hallucinated claims in LLM-generated answers when compared with retrieved source evidence?

## Dataset

The project uses the RAGTruth dataset, which contains retrieved source information, prompts, LLM-generated responses, and human-annotated hallucination spans.

## Implemented Experiments

- Downloaded and inspected the RAGTruth dataset
- Implemented safe text normalization
- Preserved case, punctuation, numbers, dates, named entities, and negation
- Generated claim-level datasets with source-local evidence chunks
- Evaluated a TF-IDF retrieval baseline
- Evaluated a TinyBERT MNLI evidence-verification baseline
- Evaluated a hybrid logistic-regression detector using retrieval, NLI, and factual-consistency features

## Test Results

Unsupported claims are the positive class. Scores are on 18,969 held-out claims.

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 14.81% | 55.96% | 23.43% | 0.6890 |
| TinyBERT NLI | 13.41% | 48.91% | 21.05% | 0.6691 |
| Hybrid | 23.35% | 41.09% | 29.78% | 0.7676 |

### Claim and response F1

Run `python src/audit_test_metrics.py` from the project folder to verify split IDs
and recompute positive-class F1 from the saved test predictions. A response is
positive if any of its claims is unsupported. The same rule aggregates predictions.
The script uses the saved decisions from each experiment without changing cutoffs.

The saved DeBERTa + LoRA hybrid reaches **42.96% claim F1** and **67.45% response
F1** on 18,969 claims from 2,675 responses. The 70% target remains unmet on both
metrics for this run. Only 1,560 test claims (8.22%) are unsupported, so accuracy
can be high even when unsupported-claim F1 is low.

The external LettuceDetect base model was trained on RAGTruth. Its authors report
76.8% **response F1** using their own evaluation. The local
`evaluate_lettuce_claims.py` evaluates it with the original RAGTruth prompt and
projects token scores onto the project's claim spans at a fixed cutoff of 0.5.
See the [LettuceDetect benchmarks](https://krlabsorg.github.io/LettuceDetect/benchmarks/).

## Initial Results

- Source records: 2,965
- LLM responses: 17,790
- Good-quality responses: 17,617
- Responses containing unsupported spans: 7,641
- Initial hallucination rate: 43.37%

## Next Experiment: DeBERTa NLI

`src/run_deberta_experiments.ps1` preserves the existing TinyBERT outputs and creates
separate DeBERTa baseline and DeBERTa-hybrid result files. It uses
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, then freezes a threshold selected on the
validation split before evaluating the test split.

# Data

This project uses the RAGTruth dataset.

Download the dataset from:

https://github.com/ParticleMedia/RAGTruth

The raw `.jsonl` files are intentionally excluded from this repository.
They can be found in the downloaded RAGTruth repository under:

RAGTruth/dataset/
