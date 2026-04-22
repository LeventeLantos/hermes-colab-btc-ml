#!/usr/bin/env python3
import argparse
import csv
import json
import math
import sys
from pathlib import Path

FEATURES = [
    "band_width_pct",
    "trend_pct",
    "regime_score",
    "reclaim_pct",
    "rsi_delta",
    "pierce_pct",
    "price_to_mean_pct",
    "volume_ratio",
    "volatility_pct",
]


def read_rows(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def mean(values):
    return sum(values) / len(values) if values else 0.0


def std(values, mu):
    if not values:
        return 1.0
    var = sum((v - mu) ** 2 for v in values) / len(values)
    return math.sqrt(var) or 1.0


def sigmoid(x):
    if x < -50:
        return 0.0
    if x > 50:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def render_progress(current, total):
    width = 28
    ratio = current / total if total else 1.0
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\rtraining [{bar}] {current}/{total}", end="", file=sys.stderr, flush=True)
    if current >= total:
        print(file=sys.stderr)


def train(rows, learning_rate, epochs):
    matrix = [[float(row[name]) for name in FEATURES] for row in rows]
    labels = [float(row["label"]) for row in rows]
    means = [mean([r[i] for r in matrix]) for i in range(len(FEATURES))]
    scales = [std([r[i] for r in matrix], means[i]) for i in range(len(FEATURES))]
    norm = [[(r[i] - means[i]) / scales[i] for i in range(len(FEATURES))] for r in matrix]

    weights = [0.0 for _ in FEATURES]
    bias = 0.0
    n = float(len(rows))
    update_every = max(1, epochs // 40)

    for epoch in range(epochs):
        grad_w = [0.0 for _ in FEATURES]
        grad_b = 0.0
        for x, y in zip(norm, labels):
            pred = sigmoid(sum(w * xv for w, xv in zip(weights, x)) + bias)
            err = pred - y
            for i, xv in enumerate(x):
                grad_w[i] += err * xv
            grad_b += err
        for i in range(len(weights)):
            weights[i] -= learning_rate * grad_w[i] / n
        bias -= learning_rate * grad_b / n
        if (epoch + 1) % update_every == 0 or epoch + 1 == epochs:
            render_progress(epoch + 1, epochs)

    return means, scales, weights, bias


def evaluate(rows, model):
    means, scales, weights, bias = model
    correct = 0
    total = len(rows)
    tp = fp = tn = fn = 0
    for row in rows:
        x = [(float(row[name]) - means[i]) / scales[i] for i, name in enumerate(FEATURES)]
        pred = sigmoid(sum(w * xv for w, xv in zip(weights, x)) + bias)
        label = int(row["label"])
        guess = 1 if pred >= 0.5 else 0
        if guess == label:
            correct += 1
        if guess == 1 and label == 1:
            tp += 1
        elif guess == 1 and label == 0:
            fp += 1
        elif guess == 0 and label == 0:
            tn += 1
        else:
            fn += 1
    return {
        "accuracy": correct / total if total else 0.0,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "rows": total,
    }


def main():
    parser = argparse.ArgumentParser(description="Train a lightweight logistic regression model for BTC mean reversion")
    parser.add_argument("--dataset", required=True, help="CSV training dataset")
    parser.add_argument("--output", required=True, help="JSON model output path")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    args = parser.parse_args()

    rows = read_rows(args.dataset)
    if len(rows) < 20:
        raise SystemExit("dataset is too small")

    split = max(1, min(len(rows) - 1, int(len(rows) * args.train_ratio)))
    train_rows = rows[:split]
    test_rows = rows[split:]

    model = train(train_rows, args.learning_rate, args.epochs)
    metrics = evaluate(test_rows, model)
    means, scales, weights, bias = model

    payload = {
        "version": "v1",
        "strategy": "mean-reversion-ml-filter",
        "feature_names": FEATURES,
        "means": means,
        "scales": scales,
        "weights": weights,
        "bias": bias,
        "metadata": {
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "metrics": metrics,
        },
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"model written to {output}")


if __name__ == "__main__":
    main()
