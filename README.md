# Hermes Colab BTC ML

`hermes-colab-btc-ml` is a small standalone Python project extracted from the BTC mean-reversion research flow in `HermesBacktest`.

Its job is narrow on purpose:

- download public 1-minute Bitcoin candles from Binance Vision
- build the same feature-engineered BTC mean-reversion dataset
- train the same lightweight logistic regression model
- train the same small pure-Python MLP model
- run cleanly on Google Colab or any Python 3 environment without Go, Alpaca credentials, or external ML libraries

This repository does **not** include the Go-based judging and backtest loop. It is focused on the Python-only artifact generation stage so it stays easy to move between your machine and Colab.

## Why this exists

The original research flow in `HermesBacktest` mixes:

- Python dataset generation
- Python model training
- Go-based evaluation commands
- Alpaca-backed data access for some judge flows

That is a reasonable setup on a local dev machine, but it is awkward in Google Colab. This project strips things down to the portable part of the pipeline so you can:

- run long training jobs in a disposable notebook
- avoid installing Go
- avoid copying Alpaca API credentials into Colab
- produce portable dataset and model JSON artifacts that can later be downloaded or judged elsewhere

## Project layout

```text
hermes-colab-btc-ml/
├── README.md
├── requirements.txt
├── .gitignore
└── scripts/
    ├── download_binance_btc.py
    ├── build_ml_dataset_from_binance.py
    ├── train_logreg.py
    └── train_mlp.py
```

Generated files are written under `artifacts/`:

```text
artifacts/
├── external/binance/
│   └── BTCUSDT-1m.csv
└── ml/
    ├── *.csv
    └── *.json
```

## Requirements

- Python 3.10+ recommended
- no third-party Python dependencies
- internet access for Binance Vision downloads
- enough disk for 1-minute BTC history CSV files

Because the scripts use only the Python standard library, `requirements.txt` is intentionally minimal.

## Quick start locally

From the repository root:

```bash
python3 scripts/download_binance_btc.py \
  --start-month 2024-01 \
  --end-month 2024-12
```

Then build a dataset:

```bash
python3 scripts/build_ml_dataset_from_binance.py \
  --input artifacts/external/binance/BTCUSDT-1m.csv \
  --output artifacts/ml/BTC_USD_mean_reversion_dataset.csv
```

Train the logistic model:

```bash
python3 scripts/train_logreg.py \
  --dataset artifacts/ml/BTC_USD_mean_reversion_dataset.csv \
  --output artifacts/ml/BTC_USD_mean_reversion_logreg.json
```

Train the MLP model:

```bash
python3 scripts/train_mlp.py \
  --dataset artifacts/ml/BTC_USD_mean_reversion_dataset.csv \
  --output artifacts/ml/BTC_USD_mean_reversion_mlp.json
```

## Google Colab workflow

This project is designed to work well in Colab because it avoids non-Python tooling.

### Option 1: clone the repo in Colab

In a Colab cell:

```bash
!git clone https://github.com/YOUR_USERNAME/hermes-colab-btc-ml.git
%cd hermes-colab-btc-ml
```

Download BTC candles:

```bash
!python3 scripts/download_binance_btc.py \
  --start-month 2024-01 \
  --end-month 2024-12
```

Build a dense candidate dataset:

```bash
!python3 scripts/build_ml_dataset_from_binance.py \
  --input artifacts/external/binance/BTCUSDT-1m.csv \
  --output artifacts/ml/BTC_dense_t0.25_dataset.csv \
  --horizon-bars 60 \
  --target-return-pct 0.25 \
  --candidate-mode dense \
  --candidate-cooldown-bars 5
```

Train the dense MLP candidate:

```bash
!python3 scripts/train_mlp.py \
  --dataset artifacts/ml/BTC_dense_t0.25_dataset.csv \
  --output artifacts/ml/BTC_dense_t0.25_mlp.json \
  --epochs 4000 \
  --hidden-sizes 64,32 \
  --learning-rate 0.01 \
  --l2 0.0005 \
  --seed 42
```

Download the trained model artifact from Colab:

```python
from google.colab import files
files.download("artifacts/ml/BTC_dense_t0.25_mlp.json")
```

### Option 2: upload a zip to Colab

If you do not want to clone from GitHub:

1. zip this repository
2. upload it into Colab
3. unzip it in `/content`
4. run the same commands as above

### Colab notes

- CPU runtime is enough for these scripts
- GPU does not materially help because the trainers are hand-written Python, not PyTorch or TensorFlow
- long date ranges can make the raw BTC CSV quite large
- Colab storage is ephemeral, so download important artifacts before the session ends

## Scripts

### `scripts/download_binance_btc.py`

Purpose:

- downloads public monthly `BTCUSDT` 1-minute candles from Binance Vision
- verifies remote SHA-256 checksums by default
- merges all selected months into a single CSV
- adds UTC ISO timestamps alongside raw exchange timestamps

Example:

```bash
python3 scripts/download_binance_btc.py \
  --start-month 2023-01 \
  --end-month 2025-12 \
  --output artifacts/external/binance/BTCUSDT-1m.csv
```

Arguments:

- `--start-month`: first month in `YYYY-MM`
- `--end-month`: last month in `YYYY-MM`
- `--output`: combined CSV output path
- `--skip-checksum`: skip Binance checksum verification

Output columns:

- `open_time`
- `open_time_utc`
- `open`
- `high`
- `low`
- `close`
- `volume`
- `close_time`
- `close_time_utc`
- `quote_asset_volume`
- `trade_count`
- `taker_buy_base_volume`
- `taker_buy_quote_volume`
- `ignore`

### `scripts/build_ml_dataset_from_binance.py`

Purpose:

- reads the merged Binance BTC CSV
- computes the same handcrafted mean-reversion features used in the original project
- labels each candidate row by future return over a configurable horizon
- writes a training CSV for the Python models

Main engineered features:

- `band_width_pct`
- `trend_pct`
- `regime_score`
- `reclaim_pct`
- `rsi_delta`
- `pierce_pct`
- `price_to_mean_pct`
- `volume_ratio`
- `volatility_pct`

Candidate modes:

- `strict`: tight recovery conditions
- `balanced`: middle-ground filter
- `dense`: looser candidate generation for broader training sweeps

Example:

```bash
python3 scripts/build_ml_dataset_from_binance.py \
  --input artifacts/external/binance/BTCUSDT-1m.csv \
  --output artifacts/ml/BTC_dense_t0.30_dataset.csv \
  --horizon-bars 60 \
  --target-return-pct 0.30 \
  --candidate-mode dense \
  --candidate-cooldown-bars 5
```

Important arguments:

- `--input`: raw Binance CSV
- `--output`: labeled ML dataset CSV
- `--horizon-bars`: prediction horizon in 1-minute bars
- `--target-return-pct`: positive-label threshold
- `--mean-period`: rolling mean lookback
- `--band-multiplier`: Bollinger-style band multiplier
- `--min-band-width-pct`: minimum volatility gate
- `--min-trend-pct`: minimum trend gate
- `--rsi-period`: RSI lookback
- `--rsi-lower`: RSI oversold threshold
- `--candidate-mode`: `strict`, `balanced`, or `dense`
- `--candidate-cooldown-bars`: minimum spacing between accepted candidates

Dataset output columns:

- `timestamp`
- `symbol`
- `future_return_pct`
- `label`
- `band_width_pct`
- `trend_pct`
- `regime_score`
- `reclaim_pct`
- `rsi_delta`
- `pierce_pct`
- `price_to_mean_pct`
- `volume_ratio`
- `volatility_pct`

### `scripts/train_logreg.py`

Purpose:

- trains a small logistic regression classifier in pure Python
- standardizes features using training-set statistics
- writes a JSON model artifact with weights, bias, normalization stats, and holdout metrics

Example:

```bash
python3 scripts/train_logreg.py \
  --dataset artifacts/ml/BTC_dense_t0.25_dataset.csv \
  --output artifacts/ml/BTC_dense_t0.25_logreg.json \
  --epochs 800 \
  --learning-rate 0.1
```

Key arguments:

- `--dataset`: labeled dataset CSV
- `--output`: JSON model artifact
- `--epochs`: training epochs
- `--learning-rate`: gradient step size
- `--train-ratio`: train/test split fraction

### `scripts/train_mlp.py`

Purpose:

- trains the same hand-written MLP from the original research flow
- supports configurable hidden layer sizes
- includes L2 regularization and deterministic seeding
- writes a JSON artifact with layer weights, biases, normalization stats, and holdout metrics

Example:

```bash
python3 scripts/train_mlp.py \
  --dataset artifacts/ml/BTC_dense_t0.30_dataset.csv \
  --output artifacts/ml/BTC_dense_t0.30_mlp.json \
  --epochs 4000 \
  --hidden-sizes 64,32 \
  --learning-rate 0.01 \
  --l2 0.0005 \
  --seed 42
```

Key arguments:

- `--dataset`: labeled dataset CSV
- `--output`: JSON model artifact
- `--epochs`: training epochs
- `--hidden-sizes`: comma-separated hidden layer widths
- `--learning-rate`: gradient step size
- `--l2`: weight decay factor
- `--seed`: random seed
- `--train-ratio`: train/test split fraction

## Recommended experiment recipes

### Baseline dataset and models

```bash
python3 scripts/download_binance_btc.py \
  --start-month 2024-01 \
  --end-month 2024-12

python3 scripts/build_ml_dataset_from_binance.py \
  --input artifacts/external/binance/BTCUSDT-1m.csv \
  --output artifacts/ml/BTC_USD_mean_reversion_dataset.csv

python3 scripts/train_logreg.py \
  --dataset artifacts/ml/BTC_USD_mean_reversion_dataset.csv \
  --output artifacts/ml/BTC_USD_mean_reversion_logreg.json

python3 scripts/train_mlp.py \
  --dataset artifacts/ml/BTC_USD_mean_reversion_dataset.csv \
  --output artifacts/ml/BTC_USD_mean_reversion_mlp.json
```

### Dense candidate MLP at target `0.25`

```bash
python3 scripts/build_ml_dataset_from_binance.py \
  --input artifacts/external/binance/BTCUSDT-1m.csv \
  --output artifacts/ml/BTC_dense_t0.25_dataset.csv \
  --horizon-bars 60 \
  --target-return-pct 0.25 \
  --candidate-mode dense \
  --candidate-cooldown-bars 5

python3 scripts/train_mlp.py \
  --dataset artifacts/ml/BTC_dense_t0.25_dataset.csv \
  --output artifacts/ml/BTC_dense_t0.25_mlp.json \
  --epochs 4000 \
  --hidden-sizes 64,32 \
  --learning-rate 0.01 \
  --l2 0.0005 \
  --seed 42
```

### Dense candidate MLP at target `0.30`

```bash
python3 scripts/build_ml_dataset_from_binance.py \
  --input artifacts/external/binance/BTCUSDT-1m.csv \
  --output artifacts/ml/BTC_dense_t0.30_dataset.csv \
  --horizon-bars 60 \
  --target-return-pct 0.30 \
  --candidate-mode dense \
  --candidate-cooldown-bars 5

python3 scripts/train_mlp.py \
  --dataset artifacts/ml/BTC_dense_t0.30_dataset.csv \
  --output artifacts/ml/BTC_dense_t0.30_mlp.json \
  --epochs 4000 \
  --hidden-sizes 64,32 \
  --learning-rate 0.01 \
  --l2 0.0005 \
  --seed 42
```

## Artifacts

Typical outputs:

- raw merged candles:
  - `artifacts/external/binance/BTCUSDT-1m.csv`
- labeled datasets:
  - `artifacts/ml/BTC_USD_mean_reversion_dataset.csv`
  - `artifacts/ml/BTC_dense_t0.25_dataset.csv`
  - `artifacts/ml/BTC_dense_t0.30_dataset.csv`
- trained models:
  - `artifacts/ml/BTC_USD_mean_reversion_logreg.json`
  - `artifacts/ml/BTC_USD_mean_reversion_mlp.json`
  - `artifacts/ml/BTC_dense_t0.25_mlp.json`
  - `artifacts/ml/BTC_dense_t0.30_mlp.json`

## What is intentionally missing

This project does not include:

- Go commands
- Alpaca API usage
- local cache management outside generated files
- backtest or judge orchestration
- hyperparameter sweep scripts

Those can live in another repository or be added later if you decide you want a second, more complete remote workflow.

## Troubleshooting

### Download is slow or fails

- try a smaller month range first
- retry later if Binance Vision is rate-limiting or temporarily unavailable
- use `--skip-checksum` only if you understand the integrity tradeoff

### Colab session ran out of space

- shorten the date range
- delete old artifacts between runs
- download finished model JSON files and restart with a fresh runtime

### Training seems slow

- that is expected for the pure-Python MLP on larger datasets
- reduce the date range for iteration
- reduce `--epochs` while tuning
- use the logistic model for faster smoke tests

### I want to evaluate the model in the original Hermes flow

Use this repository to generate the dataset and model JSON artifacts, then move those artifacts into the backtesting environment that runs the Go judge commands.

## Suggested next step

If you publish this as a separate GitHub repository, the fastest first Colab test is:

1. clone the repo
2. download 6 to 12 months of BTC data
3. build one dense dataset
4. train one MLP candidate
5. download the resulting JSON artifact back to your machine
