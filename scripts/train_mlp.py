#!/usr/bin/env python3
import argparse
import csv
import json
import math
import random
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


def relu(x):
    return x if x > 0 else 0.0


def render_progress(current, total):
    width = 28
    ratio = current / total if total else 1.0
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\rtraining [{bar}] {current}/{total}", end="", file=sys.stderr, flush=True)
    if current >= total:
        print(file=sys.stderr)


def normalize_rows(rows):
    matrix = [[float(row[name]) for name in FEATURES] for row in rows]
    means = [mean([r[i] for r in matrix]) for i in range(len(FEATURES))]
    scales = [std([r[i] for r in matrix], means[i]) for i in range(len(FEATURES))]
    norm = [[(r[i] - means[i]) / scales[i] for i in range(len(FEATURES))] for r in matrix]
    labels = [float(row["label"]) for row in rows]
    return norm, labels, means, scales


def parse_hidden_sizes(raw):
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return [32, 16]
    sizes = [int(part) for part in parts]
    if any(size <= 0 for size in sizes):
        raise ValueError("hidden sizes must be positive")
    return sizes


def init_network(layer_sizes, seed):
    random.seed(seed)
    weights = []
    biases = []
    for in_size, out_size in zip(layer_sizes[:-1], layer_sizes[1:]):
        limit = math.sqrt(2.0 / max(1, in_size))
        weights.append([[random.uniform(-limit, limit) for _ in range(in_size)] for _ in range(out_size)])
        biases.append([0.0 for _ in range(out_size)])
    return weights, biases


def forward(weights, biases, x):
    activations = [x]
    pre_activations = []
    current = x
    for layer_index, (layer_weights, layer_biases) in enumerate(zip(weights, biases)):
        z = []
        next_values = []
        is_output = layer_index == len(weights) - 1
        for neuron_weights, bias in zip(layer_weights, layer_biases):
            value = bias + sum(weight * current[i] for i, weight in enumerate(neuron_weights))
            z.append(value)
            next_values.append(sigmoid(value) if is_output else relu(value))
        pre_activations.append(z)
        activations.append(next_values)
        current = next_values
    return activations, pre_activations


def train(rows, learning_rate, epochs, hidden_sizes, l2, seed):
    inputs, labels, means, scales = normalize_rows(rows)
    layer_sizes = [len(FEATURES)] + hidden_sizes + [1]
    weights, biases = init_network(layer_sizes, seed)
    n = float(len(rows))
    update_every = max(1, epochs // 40)

    for epoch in range(epochs):
        grad_weights = [[[0.0 for _ in neuron] for neuron in layer] for layer in weights]
        grad_biases = [[0.0 for _ in layer] for layer in biases]

        for x, y in zip(inputs, labels):
            activations, pre_activations = forward(weights, biases, x)
            deltas = [None for _ in weights]
            output = activations[-1][0]
            deltas[-1] = [output - y]

            for layer_index in range(len(weights) - 2, -1, -1):
                next_delta = deltas[layer_index + 1]
                next_weights = weights[layer_index + 1]
                current_delta = []
                for neuron_index in range(len(weights[layer_index])):
                    backprop = 0.0
                    for next_neuron_index, next_neuron_weights in enumerate(next_weights):
                        backprop += next_neuron_weights[neuron_index] * next_delta[next_neuron_index]
                    relu_grad = 1.0 if pre_activations[layer_index][neuron_index] > 0 else 0.0
                    current_delta.append(backprop * relu_grad)
                deltas[layer_index] = current_delta

            for layer_index in range(len(weights)):
                prev_activation = activations[layer_index]
                for neuron_index in range(len(weights[layer_index])):
                    delta = deltas[layer_index][neuron_index]
                    grad_biases[layer_index][neuron_index] += delta
                    for input_index in range(len(weights[layer_index][neuron_index])):
                        grad_weights[layer_index][neuron_index][input_index] += delta * prev_activation[input_index]

        for layer_index in range(len(weights)):
            for neuron_index in range(len(weights[layer_index])):
                for input_index in range(len(weights[layer_index][neuron_index])):
                    grad = grad_weights[layer_index][neuron_index][input_index] / n + l2 * weights[layer_index][neuron_index][input_index]
                    weights[layer_index][neuron_index][input_index] -= learning_rate * grad
                biases[layer_index][neuron_index] -= learning_rate * grad_biases[layer_index][neuron_index] / n

        if (epoch + 1) % update_every == 0 or epoch + 1 == epochs:
            render_progress(epoch + 1, epochs)

    return means, scales, weights, biases


def predict_row(row, model):
    means, scales, weights, biases = model
    x = [(float(row[name]) - means[i]) / scales[i] for i, name in enumerate(FEATURES)]
    activations, _ = forward(weights, biases, x)
    return activations[-1][0]


def evaluate(rows, model):
    correct = 0
    total = len(rows)
    tp = fp = tn = fn = 0
    for row in rows:
        pred = predict_row(row, model)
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
    parser = argparse.ArgumentParser(description="Train a small multi-layer MLP model for BTC mean reversion")
    parser.add_argument("--dataset", required=True, help="CSV training dataset")
    parser.add_argument("--output", required=True, help="JSON model output path")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=4000)
    parser.add_argument("--hidden-sizes", default="64,32")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--l2", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = read_rows(args.dataset)
    if len(rows) < 20:
        raise SystemExit("dataset is too small")

    split = max(1, min(len(rows) - 1, int(len(rows) * args.train_ratio)))
    train_rows = rows[:split]
    test_rows = rows[split:]
    hidden_sizes = parse_hidden_sizes(args.hidden_sizes)

    model = train(train_rows, args.learning_rate, args.epochs, hidden_sizes, args.l2, args.seed)
    metrics = evaluate(test_rows, model)
    means, scales, weights, biases = model

    payload = {
        "version": "mlp-v2",
        "strategy": "mean-reversion-mlp-filter",
        "feature_names": FEATURES,
        "means": means,
        "scales": scales,
        "layer_weights": weights,
        "layer_biases": biases,
        "metadata": {
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "learning_rate": args.learning_rate,
            "epochs": args.epochs,
            "hidden_sizes": hidden_sizes,
            "l2": args.l2,
            "seed": args.seed,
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
