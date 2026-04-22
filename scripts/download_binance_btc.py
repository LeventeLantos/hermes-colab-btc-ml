#!/usr/bin/env python3
import argparse
import csv
import hashlib
import io
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m"


def parse_month(value: str) -> tuple[int, int]:
    parts = value.split("-")
    if len(parts) != 2:
        raise ValueError(f"invalid month {value!r}, expected YYYY-MM")
    year, month = int(parts[0]), int(parts[1])
    if month < 1 or month > 12:
        raise ValueError(f"invalid month {value!r}")
    return year, month


def iter_months(start: str, end: str):
    year, month = parse_month(start)
    end_year, end_month = parse_month(end)
    while (year, month) <= (end_year, end_month):
        yield f"{year:04d}-{month:02d}"
        month += 1
        if month == 13:
            month = 1
            year += 1


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as resp:
        return resp.read()


def verify_checksum(zip_bytes: bytes, checksum_text: str, name: str) -> None:
    expected = checksum_text.strip().split()[0]
    actual = hashlib.sha256(zip_bytes).hexdigest()
    if expected != actual:
        raise RuntimeError(f"checksum mismatch for {name}: expected {expected}, got {actual}")


def parse_exchange_timestamp(raw: str) -> tuple[str, str]:
    value = int(raw)
    if value >= 10**15:
        seconds = value / 1_000_000
    else:
        seconds = value / 1_000
    return raw, datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def write_rows(writer: csv.writer, zip_bytes: bytes) -> int:
    rows = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        members = [name for name in zf.namelist() if name.endswith(".csv")]
        if not members:
            raise RuntimeError("zip file did not contain a CSV payload")
        with zf.open(members[0]) as f:
            text = io.TextIOWrapper(f, encoding="utf-8")
            reader = csv.reader(text)
            for row in reader:
                if not row:
                    continue
                if row[0].lower().startswith("open_time"):
                    continue
                open_raw, open_iso = parse_exchange_timestamp(row[0])
                close_raw, close_iso = parse_exchange_timestamp(row[6])
                writer.writerow([open_raw, open_iso, *row[1:6], close_raw, close_iso, *row[7:]])
                rows += 1
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download public BTCUSDT 1m klines from Binance Vision and combine them into one CSV"
    )
    parser.add_argument("--start-month", required=True, help="first month to download, YYYY-MM")
    parser.add_argument("--end-month", required=True, help="last month to download, YYYY-MM")
    parser.add_argument(
        "--output",
        default="artifacts/external/binance/BTCUSDT-1m.csv",
        help="combined output CSV path",
    )
    parser.add_argument("--skip-checksum", action="store_true", help="skip remote checksum verification")
    args = parser.parse_args()

    months = list(iter_months(args.start_month, args.end_month))
    if not months:
        raise SystemExit("no months selected")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    header = [
        "open_time",
        "open_time_utc",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "close_time_utc",
        "quote_asset_volume",
        "trade_count",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "ignore",
    ]

    total_rows = 0
    with output.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for month in months:
            name = f"BTCUSDT-1m-{month}.zip"
            zip_url = f"{BASE_URL}/{name}"
            print(f"downloading {zip_url}", file=sys.stderr)
            zip_bytes = fetch(zip_url)
            if not args.skip_checksum:
                checksum_bytes = fetch(f"{zip_url}.CHECKSUM")
                verify_checksum(zip_bytes, checksum_bytes.decode("utf-8"), name)
            rows = write_rows(writer, zip_bytes)
            total_rows += rows
            print(f"  wrote {rows} rows for {month}", file=sys.stderr)

    print(f"wrote {total_rows} rows to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
