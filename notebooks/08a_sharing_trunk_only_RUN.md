# Run instructions - 08a trunk-only sharing

Run from the SharlockFed work root:

```bash
cd ~/Desktop/Thesis/Codes/SharlockFed
SHARLOCK_DATA_ROOT=/home/amir/Desktop/Thesis/DataSets \
SHARLOCK_WORK_ROOT=/home/amir/Desktop/Thesis/Codes/SharlockFed \
jupyter nbconvert --to notebook --execute notebooks/08a_sharing_trunk_only.ipynb \
  --output /tmp/opencode/08a_executed.ipynb \
  --ExecutePreprocessor.timeout=3600 \
  --ExecutePreprocessor.kernel_name=python3
```

This executes the notebook top-to-bottom (CPU or CUDA selected by repository config; deterministic seed 42) and writes:

- `reports/sharing_trunk_only_20261231/summary.md`
- `reports/sharing_trunk_only_20261231/arm_metrics.csv`
- `reports/sharing_trunk_only_20261231/per_cell_image_auroc.csv`
- `reports/sharing_trunk_only_20261231/round_log.csv`
- `reports/sharing_trunk_only_20261231/metadata.json`
- `runs/sharing_trunk_only_20261231/` (config, verification, validation history, best-round checkpoint)

The final notebook cell prints only the compact verdict, arm table, bootstrap CIs, and 0.005-margin decision. Paste that final-cell output back.
