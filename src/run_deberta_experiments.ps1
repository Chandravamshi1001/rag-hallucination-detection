# Run from the repository root after Git LFS has materialized data/processed/*.jsonl.
# The first command evaluates DeBERTa alone. The second runs the full hybrid with DeBERTa.

$model = 'MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli'

python .\src\nli_evidence_baseline.py `
  --model $model `
  --run-name deberta `
  --display-name DeBERTa `
  --batch-size 8 `
  --threads 4

python .\src\hybrid_evidence_detector.py `
  --model $model `
  --run-name deberta_hybrid `
  --nli-predictions deberta_test_predictions.csv `
  --nli-display-name DeBERTa `
  --batch-size 8 `
  --threads 4
