# Dynamic Soft-Thresholding (Adaptive Prox-Grad) for Sparse Regression

This mini-project implements a **dynamic soft-thresholding proximal gradient** method for feature selection in high-dimensional regression and benchmarks it against **Ridge** and **standard LASSO** on the **Kaggle House Prices: Advanced Regression Techniques** dataset.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset (Kaggle House Prices)

Download `train.csv` (and optionally `test.csv`) from Kaggle and place them at:

- `data/raw/train.csv`
- `data/raw/test.csv` (optional)

This project only needs `train.csv` to run the experiments.

## Run experiments (one command)

```bash
python -m scripts.run_experiment --data_dir data/raw --out_dir outputs
```

Outputs are written to:

- `outputs/results.csv`
- `outputs/grid_results.json`
- `outputs/best_summary.json`
- `outputs/preprocess_info.json`
- `outputs/run_config.json`
- `outputs/plots/`

## What gets compared

- **Ridge** (`sklearn.linear_model.Ridge`)
- **LASSO** (`sklearn.linear_model.Lasso`)
- **Dynamic LASSO (ours)**: proximal gradient with **coordinate-wise adaptive thresholds** and **global annealing** for early pruning + late fine-tuning.

## Notes on reproducibility

- Fixed random seeds
- Deterministic CV folds
- Same preprocessing for all methods (impute/scale + one-hot)

## Report template

See `docs/TECHNICAL_REPORT_OUTLINE.md` for a ready-to-fill technical documentation structure.

