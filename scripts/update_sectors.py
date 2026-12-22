"""
One-off helper script to enrich placeholder country values (e.g. 'USA', 'Canada', 'Germany')
in tickers.csv with real GICS sectors from yfinance.

Usage:
    python scripts/update_sectors.py --dry-run
    python scripts/update_sectors.py

Leaves valid sectors and tickers like SPCX untouched.
"""

import argparse
import json
import time
from typing import Dict, Set

import pandas as pd

COUNTRY_PLACEHOLDERS: Set[str] = {
    "",
    "USA",
    "US",
    "UNITED STATES",
    "CANADA",
    "GERMANY",
    "FRANCE",
    "IRELAND",
    "CHINA",
    "BRAZIL",
    "NETHERLANDS",
    "SWITZERLAND",
    "UK",
    "UNITED KINGDOM",
    "JAPAN",
    "POLAND",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Update placeholder sectors in tickers.csv or sectors_cache.json via yfinance.")
    parser.add_argument("--csv", default="tickers.csv", help="Path to tickers.csv")
    parser.add_argument("--output-cache", default="sectors_cache.json", help="Optional JSON cache path to write enriched sectors")
    parser.add_argument("--dry-run", action="store_true", help="Do not write changes back to disk")
    parser.add_argument("--sleep", type=float, default=0.15, help="Delay between yfinance calls (seconds)")
    args = parser.parse_args()

    try:
        import yfinance as yf  # type: ignore
    except ImportError:
        print("ERROR: yfinance is not installed.")
        return 1

    df = pd.read_csv(args.csv)
    updated = 0
    skipped = 0
    cache: Dict[str, str] = {}

    for idx, row in df.iterrows():
        sector = str(row.get("sector", "")).strip()
        ticker = str(row.get("ticker", "")).strip()
        if sector.upper() not in COUNTRY_PLACEHOLDERS:
            continue

        try:
            info = yf.Ticker(ticker).info or {}
            new_sector = str(info.get("sector") or info.get("category") or "").strip()
            if new_sector:
                print(f"[{ticker}] {sector!r} -> {new_sector!r}")
                df.at[idx, "sector"] = new_sector
                cache[ticker.upper()] = new_sector
                updated += 1
            else:
                skipped += 1
        except Exception as exc:
            print(f"[{ticker}] ERROR: {exc}")
            skipped += 1

        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"Done. Updated: {updated}, skipped/unchanged: {skipped}.")
    if not args.dry_run and updated > 0:
        df.to_csv(args.csv, index=False)
        print(f"Saved {args.csv}.")
        if args.output_cache:
            with open(args.output_cache, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=2, ensure_ascii=False)
            print(f"Saved {args.output_cache}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
