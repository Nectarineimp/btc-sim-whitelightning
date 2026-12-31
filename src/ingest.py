#!/usr/bin/env python3
"""
btc-sim-whitelightning: Ingestion Engine
Fetches raw price history (CoinMetrics historical backbone + Deribit live daily stitch)
and central bank liquidity plumbing (FRED).
"""

import argparse
import io
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests

from config import RAW_DIR, PROCESSED_DIR, CALIBRATION_END_DATE

DERIBIT_CHART_URL = "https://www.deribit.com/api/v2/public/get_tradingview_chart_data"


def ensure_directories():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def fetch_deribit_daily_tail(start_date: pd.Timestamp, force_refresh: bool = False) -> pd.DataFrame:
    """
    Fetches daily BTC-PERPETUAL closes from Deribit from `start_date` through today (UTC),
    chunked in 365-day windows so it remains safe to run on any future date.
    """
    raw_path = RAW_DIR / "btc_deribit_daily.csv"
    now_utc = pd.Timestamp(datetime.now(timezone.utc).date())

    if start_date > now_utc:
        return pd.DataFrame(columns=["date", "price"])

    if raw_path.exists() and not force_refresh:
        cached = pd.read_csv(raw_path, parse_dates=["date"])
        if not cached.empty and cached["date"].max() >= (now_utc - pd.Timedelta(days=1)):
            return cached[["date", "price"]]

    print(
        f"[*] Stitching live daily BTC closes from Deribit "
        f"({start_date.strftime('%Y-%m-%d')} -> {now_utc.strftime('%Y-%m-%d')})..."
    )

    records = []
    chunk_start = start_date
    headers = {"User-Agent": "btc-sim-whitelightning/1.0"}

    while chunk_start <= now_utc:
        chunk_end = min(chunk_start + pd.Timedelta(days=365), now_utc)
        start_ms = int(chunk_start.tz_localize("UTC").timestamp() * 1000)
        end_ms = int((chunk_end + pd.Timedelta(days=1)).tz_localize("UTC").timestamp() * 1000)

        params = {
            "instrument_name": "BTC-PERPETUAL",
            "start_timestamp": start_ms,
            "end_timestamp": end_ms,
            "resolution": "1D",
        }
        try:
            resp = requests.get(DERIBIT_CHART_URL, params=params, headers=headers, timeout=20)
            resp.raise_for_status()
            result = resp.json().get("result", {})
            ticks = result.get("ticks", [])
            closes = result.get("close", [])
            for ts_ms, close_px in zip(ticks, closes):
                dt = pd.to_datetime(ts_ms, unit="ms", utc=True).tz_convert(None).normalize()
                records.append({"date": dt, "price": float(close_px)})
        except Exception as e:
            print(f"    [!] Deribit daily stitch warning ({chunk_start.date()}–{chunk_end.date()}): {e}")

        chunk_start = chunk_end + pd.Timedelta(days=1)

    if not records:
        if raw_path.exists():
            print("    [!] Falling back to cached Deribit daily tail.")
            return pd.read_csv(raw_path, parse_dates=["date"])[["date", "price"]]
        return pd.DataFrame(columns=["date", "price"])

    tail_df = (
        pd.DataFrame(records)
        .dropna()
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    tail_df.to_csv(raw_path, index=False)
    print(f"    [✓] Stitched {len(tail_df)} daily closes from Deribit through {tail_df['date'].max().strftime('%Y-%m-%d')}")
    return tail_df


def fetch_btc_daily_prices(force_refresh: bool = False) -> pd.DataFrame:
    """
    Fetches continuous daily Bitcoin prices:
      1. New Liberty Standard (2009–2010)
      2. CoinMetrics historical backbone (2010–2026-05-23)
      3. Deribit BTC-PERPETUAL daily closes (post-CoinMetrics -> today)
    """
    raw_path = RAW_DIR / "btc_coinmetrics_raw.csv"

    if raw_path.exists() and not force_refresh:
        df = pd.read_csv(raw_path)
    else:
        url = "https://raw.githubusercontent.com/coinmetrics/data/master/csv/btc.csv"
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(resp.text)
        df = pd.read_csv(io.StringIO(resp.text))

    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    df["price"] = pd.to_numeric(df["PriceUSD"], errors="coerce")
    df = df[["date", "price"]].dropna().sort_values("date").reset_index(drop=True)

    nls_records = [
        {"date": pd.Timestamp("2009-10-05"), "price": 0.00099},
        {"date": pd.Timestamp("2009-10-12"), "price": 0.00100},
        {"date": pd.Timestamp("2010-02-20"), "price": 0.01000},
        {"date": pd.Timestamp("2010-07-17"), "price": 0.08000},
    ]
    nls_df = pd.DataFrame(nls_records)
    min_date = df["date"].min()
    max_cm_date = df["date"].max()

    tail_df = fetch_deribit_daily_tail(
        start_date=max_cm_date + pd.Timedelta(days=1),
        force_refresh=force_refresh,
    )

    frames = [nls_df[nls_df["date"] < min_date], df]
    if not tail_df.empty:
        frames.append(tail_df[tail_df["date"] > max_cm_date])

    combined = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
    )
    combined = combined.set_index("date").resample("D").interpolate(method="time").reset_index()

    if CALIBRATION_END_DATE is not None:
        combined = combined[combined["date"] <= CALIBRATION_END_DATE].reset_index(drop=True)

    return combined


# NOTE: FRED (fred.stlouisfed.org) times out over VPN connections.
# Disable VPN before running with --refresh.
def fetch_fred_series(series_id: str, force_refresh: bool = False) -> pd.DataFrame:
    """Pulls public FRED economic series, handling 'observation_date', 'DATE', or 'date'."""
    raw_path = RAW_DIR / f"{series_id}.csv"

    def _normalize_fred_df(df: pd.DataFrame) -> pd.DataFrame:
        date_col = next(
            (c for c in df.columns if c.lower() in ("observation_date", "date")),
            df.columns[0],
        )
        df = df.rename(columns={date_col: "date"})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
        return df[["date", series_id]].dropna().sort_values("date").reset_index(drop=True)

    if raw_path.exists() and not force_refresh:
        try:
            df = pd.read_csv(raw_path)
            if series_id in df.columns:
                df = _normalize_fred_df(df)
                df.to_csv(raw_path, index=False)
                return df
        except Exception as e:
            print(f"    [!] Cache read issue for {series_id} ({e}), re-fetching...")

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()

        if "<html" in resp.text.lower():
            raise ValueError(f"FRED endpoint returned HTML instead of CSV for {series_id}")

        df = pd.read_csv(io.StringIO(resp.text))
        df = _normalize_fred_df(df)
        df.to_csv(raw_path, index=False)
        return df

    except Exception as e:
        print(f"    [!] Note: Online FRED pull for {series_id} unavailable ({e}). Using synthetic baseline.")
        return pd.DataFrame()


def build_unified_dataset(force_refresh: bool = False) -> pd.DataFrame:
    """Generates the unified continuous dataset ready for simulation."""
    ensure_directories()
    print("[*] Ingesting continuous daily price series...")
    price_df = fetch_btc_daily_prices(force_refresh=force_refresh)

    print("[*] Ingesting Fed Net Liquidity components...")
    walcl = fetch_fred_series("WALCL", force_refresh=force_refresh)
    wtregen = fetch_fred_series("WTREGEN", force_refresh=force_refresh)
    rrpontsyd = fetch_fred_series("RRPONTSYD", force_refresh=force_refresh)

    if not walcl.empty and not wtregen.empty and not rrpontsyd.empty:
        liq_df = pd.DataFrame({"date": price_df["date"]})
        liq_df = (
            liq_df.merge(walcl, on="date", how="left")
            .merge(wtregen, on="date", how="left")
            .merge(rrpontsyd, on="date", how="left")
        )
        liq_df = liq_df.sort_values("date").ffill().bfill()

        walcl_bn = liq_df["WALCL"] / 1000.0
        tga_bn = np.where(liq_df["WTREGEN"].median() > 10000, liq_df["WTREGEN"] / 1000.0, liq_df["WTREGEN"])
        rrp_bn = liq_df["RRPONTSYD"].fillna(0.0)

        liq_df["net_liquidity"] = walcl_bn - tga_bn - rrp_bn
    else:
        liq_df = pd.DataFrame({"date": price_df["date"]})
        liq_df["net_liquidity"] = 6000.0  # Normalized $6.0T baseline in Billions

    unified = price_df.merge(liq_df[["date", "net_liquidity"]], on="date", how="left")
    unified["net_liquidity"] = unified["net_liquidity"].interpolate(method="linear")

    out_path = PROCESSED_DIR / "btc_macro_unified.csv"
    unified.to_csv(out_path, index=False)
    max_date_str = unified["date"].max().strftime("%Y-%m-%d")
    print(f"[✓] Unified dataset saved: {out_path} ({len(unified):,} records up through {max_date_str})")
    return unified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refresh BTC and Fed Net Liquidity data for WhiteLightning.")
    parser.add_argument("--refresh", action="store_true", help="Force re-download of BTC and FRED CSVs.")
    args = parser.parse_args()
    build_unified_dataset(force_refresh=args.refresh)
