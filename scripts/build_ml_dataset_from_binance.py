#!/usr/bin/env python3
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Bar:
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float


def load_bars(path: Path) -> list[Bar]:
    bars: list[Bar] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bars.append(
                Bar(
                    timestamp=row["open_time_utc"],
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row["volume"]),
                )
            )
    return bars


def sma(values: list[float], index: int, period: int) -> float:
    start = max(0, index - period + 1)
    window = values[start : index + 1]
    return sum(window) / len(window)


def stddev(values: list[float], index: int, period: int, mean: float) -> float:
    start = max(0, index - period + 1)
    window = values[start : index + 1]
    return (sum((v - mean) ** 2 for v in window) / len(window)) ** 0.5


def rsi(closes: list[float], index: int, period: int) -> float:
    if index <= 0:
        return 50.0
    start = max(1, index - period + 1)
    gains = 0.0
    losses = 0.0
    for i in range(start, index + 1):
        diff = closes[i] - closes[i - 1]
        if diff > 0:
            gains += diff
        else:
            losses -= diff
    if losses == 0:
        return 100.0
    rs = gains / losses if losses else 0.0
    return 100.0 - (100.0 / (1.0 + rs))


def score_regime(
    closes: list[float],
    index: int,
    mean_period: int,
    band_multiplier: float,
    min_band_width_pct: float,
    min_trend_pct: float,
) -> tuple[float, float, float, float]:
    mean_val = sma(closes, index - 1, mean_period)
    std = stddev(closes, index - 1, mean_period, mean_val)
    band_width_pct = (std * band_multiplier * 2 / mean_val) * 100 if mean_val > 0 else 0.0
    if min_band_width_pct > 0 and band_width_pct < min_band_width_pct:
        return 0.0, 0.0, 0.0, band_width_pct

    trend_pct = 0.0
    trend_lookback = max(mean_period * 3, 60)
    if index >= trend_lookback + 5:
        trend_sma = sma(closes, index - 1, trend_lookback)
        prior_trend_sma = sma(closes, index - 6, trend_lookback)
        if trend_sma > 0 and prior_trend_sma > 0:
            trend_pct = (trend_sma - prior_trend_sma) / prior_trend_sma * 100
    if min_trend_pct != 0 and trend_pct < min_trend_pct:
        return 0.0, trend_pct, 0.0, band_width_pct

    start = max(1, index - max(mean_period, 30) + 1)
    returns = []
    for i in range(start, index + 1):
        prev = closes[i - 1]
        if prev <= 0:
            continue
        returns.append((closes[i] - closes[i - 1]) / prev * 100)

    volatility_pct = 0.0
    if len(returns) > 1:
        avg = sum(returns) / len(returns)
        volatility_pct = (sum((r - avg) ** 2 for r in returns) / len(returns)) ** 0.5

    score = 1.0
    if band_width_pct < min_band_width_pct + 0.20:
        score -= 0.15
    if band_width_pct >= min_band_width_pct + 0.60:
        score += 0.05
    if volatility_pct < 0.05:
        score -= 0.20
    if volatility_pct > 0.60:
        score -= min(0.25, (volatility_pct - 0.60) * 0.80)
    if trend_pct > 0.40:
        score -= min(0.20, (trend_pct - 0.40) * 0.60)
    score = max(0.0, min(1.0, score))
    return score, trend_pct, volatility_pct, band_width_pct


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a mean-reversion ML dataset from the Binance BTC CSV")
    parser.add_argument("--input", default="artifacts/external/binance/BTCUSDT-1m.csv")
    parser.add_argument("--output", default="artifacts/ml/BTC_USD_mean_reversion_dataset.csv")
    parser.add_argument("--horizon-bars", type=int, default=15)
    parser.add_argument("--target-return-pct", type=float, default=0.20)
    parser.add_argument("--mean-period", type=int, default=60)
    parser.add_argument("--band-multiplier", type=float, default=2.0)
    parser.add_argument("--min-band-width-pct", type=float, default=1.30)
    parser.add_argument("--min-trend-pct", type=float, default=-0.05)
    parser.add_argument("--rsi-period", type=int, default=14)
    parser.add_argument("--rsi-lower", type=float, default=36.0)
    parser.add_argument("--candidate-mode", choices=["strict", "balanced", "dense"], default="strict")
    parser.add_argument("--candidate-cooldown-bars", type=int, default=0)
    args = parser.parse_args()

    bars = load_bars(Path(args.input))
    closes = [b.close for b in bars]
    volumes = [b.volume for b in bars]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    rows = 0
    last_candidate_index = -10_000
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "timestamp",
                "symbol",
                "future_return_pct",
                "label",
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
        )
        for i in range(max(args.mean_period, args.rsi_period), len(bars) - args.horizon_bars):
            mean_val = sma(closes, i - 1, args.mean_period)
            std = stddev(closes, i - 1, args.mean_period, mean_val)
            lower_band = mean_val - (std * args.band_multiplier)
            prev_close = closes[i - 1]
            current_close = closes[i]
            prev_rsi = rsi(closes, i - 1, args.rsi_period)
            current_rsi = rsi(closes, i, args.rsi_period)
            reclaim_pct = (current_close - lower_band) / lower_band * 100 if lower_band > 0 else 0.0
            rsi_delta = current_rsi - prev_rsi
            regime_score, trend_pct, volatility_pct, band_width_pct = score_regime(
                closes,
                i,
                args.mean_period,
                args.band_multiplier,
                args.min_band_width_pct,
                args.min_trend_pct,
            )
            if regime_score <= 0:
                continue

            pierce_pct = (lower_band - prev_close) / lower_band * 100 if lower_band > 0 else 0.0
            price_to_mean_pct = (mean_val - current_close) / current_close * 100 if current_close > 0 else 0.0
            vol_mean = sma(volumes, i - 1, args.mean_period)
            volume_ratio = bars[i].volume / vol_mean if vol_mean > 0 else 1.0

            if args.candidate_mode == "strict":
                candidate = (
                    prev_close < lower_band
                    and current_close > lower_band
                    and current_rsi > prev_rsi
                    and prev_rsi <= args.rsi_lower
                    and reclaim_pct >= 0.05
                    and rsi_delta >= 1.25
                )
            elif args.candidate_mode == "balanced":
                candidate = (
                    current_close <= mean_val
                    and price_to_mean_pct >= 0.15
                    and prev_rsi <= args.rsi_lower + 8.0
                    and current_rsi >= prev_rsi
                    and reclaim_pct >= -0.10
                    and rsi_delta >= 0.25
                )
            else:
                candidate = (
                    current_close <= mean_val
                    and price_to_mean_pct >= 0.10
                    and prev_rsi <= args.rsi_lower + 12.0
                    and current_rsi >= prev_rsi - 0.50
                    and reclaim_pct >= -0.25
                    and rsi_delta >= -0.50
                )

            if not candidate:
                continue
            if args.candidate_cooldown_bars > 0 and i - last_candidate_index < args.candidate_cooldown_bars:
                continue

            future_return_pct = (
                (closes[i + args.horizon_bars] - current_close) / current_close * 100 if current_close > 0 else 0.0
            )
            label = 1 if future_return_pct >= args.target_return_pct else 0
            writer.writerow(
                [
                    bars[i].timestamp,
                    "BTC/USD",
                    f"{future_return_pct:.6f}",
                    str(label),
                    f"{band_width_pct:.6f}",
                    f"{trend_pct:.6f}",
                    f"{regime_score:.6f}",
                    f"{reclaim_pct:.6f}",
                    f"{rsi_delta:.6f}",
                    f"{pierce_pct:.6f}",
                    f"{price_to_mean_pct:.6f}",
                    f"{volume_ratio:.6f}",
                    f"{volatility_pct:.6f}",
                ]
            )
            rows += 1
            last_candidate_index = i

    print(f"wrote {rows} ML rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
