#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

SEEDS=("$@")
if [[ ${#SEEDS[@]} -eq 0 ]]; then
  SEEDS=(42 123 2026)
fi

BATCH_SIZES=(16 64)
OUTPUT_ROOT="models/acne_severity/seed_runs"

echo "Running EfficientNet-B0 CE batch-size seed comparison"
echo "Project root: ${PROJECT_ROOT}"
echo "Seeds: ${SEEDS[*]}"
echo "Batch sizes: ${BATCH_SIZES[*]}"

for batch_size in "${BATCH_SIZES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    output_dir="${OUTPUT_ROOT}/efficientnet_b0_ce_bs${batch_size}_seed${seed}"
    echo
    echo "==> batch_size=${batch_size} seed=${seed}"
    python scripts/train_acne_classifier.py \
      --architecture efficientnet_b0 \
      --loss ce \
      --sampler none \
      --label-smoothing 0.0 \
      --lr 3e-4 \
      --epochs 10 \
      --batch-size "${batch_size}" \
      --num-workers 8 \
      --seed "${seed}" \
      --output-dir "${output_dir}"
  done
done

echo
echo "Summary:"
python - <<'PY'
import json
from pathlib import Path

root = Path("models/acne_severity/seed_runs")
rows = []
for metrics_path in sorted(root.glob("efficientnet_b0_ce_bs*_seed*/acne_severity_efficientnet_b0_metrics.json")):
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    name = metrics_path.parent.name
    rows.append(
        {
            "run": name,
            "best_epoch": metrics["best_epoch"],
            "best_val_macro_f1": metrics["best_val_macro_f1"],
        }
    )

for row in rows:
    print(
        f"{row['run']}: "
        f"best_epoch={row['best_epoch']} "
        f"best_val_macro_f1={row['best_val_macro_f1']:.4f}"
    )
PY
