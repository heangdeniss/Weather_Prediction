"""
Micro-batch retraining script.

Usage:
    python live_retrain.py

This script:
- Reads the last processed timestamp from model/last_retrain.txt (if present)
- Queries new labeled rows from `silver.weather_current_clean` where `condition_text` is not null
- Deduplicates by last_updated and feature values before appending
- Appends new rows to `training_data.csv`
- Invokes the training script to retrain and save model artifacts
- Updates `model/last_retrain.txt` with the newest `last_updated` processed

Run this periodically (cron, scheduler, or CI) to keep models updated on new data.
"""

import os
from datetime import datetime
import time

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.pool import QueuePool

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5433")
POSTGRES_DB = os.getenv("POSTGRES_DB", "postgres")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "123")

ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_CSV = os.path.join(ROOT, "training_data.csv")
MODEL_DIR = os.path.join(ROOT, "model")
LAST_TS_FILE = os.path.join(MODEL_DIR, "last_retrain.txt")


def read_last_ts():
    if not os.path.exists(LAST_TS_FILE):
        return None
    with open(LAST_TS_FILE, "r", encoding="utf-8") as f:
        txt = f.read().strip()
        if not txt:
            return None
        return datetime.fromisoformat(txt)


def write_last_ts(ts: datetime):
    os.makedirs(MODEL_DIR, exist_ok=True)
    tmp = LAST_TS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(ts.isoformat())
    os.replace(tmp, LAST_TS_FILE)


def get_engine():
    """Create engine with connection pooling and timeouts."""
    return create_engine(
        f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
        poolclass=QueuePool,
        pool_size=5,
        max_overflow=10,
        pool_recycle=3600,  # Recycle connections every hour
        pool_pre_ping=True,  # Test connection before using
        connect_args={"connect_timeout": 10}
    )


def filter_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Filter out duplicate data based on last_updated and feature values.
    
    Step 1: Removes duplicates based on last_updated, keeping the last occurrence
    Step 2: Removes rows with identical feature values (different timestamps, same weather)
    
    Args:
        df: DataFrame with 'last_updated' column
        
    Returns:
        tuple: (deduplicated_dataframe, number_of_rows_removed)
    """
    before = len(df)
    
    # Step 1: Deduplicate by last_updated (keep last occurrence)
    df_dedup = df.drop_duplicates(subset=["last_updated"], keep="last")
    removed_by_ts = before - len(df_dedup)
    
    # Step 2: Deduplicate by feature values (all columns except last_updated)
    # This catches cases where different timestamps have identical weather data
    feature_cols = [c for c in df_dedup.columns if c != "last_updated"]
    df_dedup = df_dedup.drop_duplicates(subset=feature_cols, keep="last")
    removed_by_features = removed_by_ts + (before - removed_by_ts - len(df_dedup))
    
    return df_dedup, removed_by_features


def fetch_new_rows(last_ts: datetime | None) -> pd.DataFrame:
    cols = [
        "temp_c",
        "feelslike_c",
        "humidity",
        "wind_kph",
        "wind_degree",
        "pressure_mb",
        "precip_mm",
        "cloud",
        "uv",
        "visibility_km",
        "dewpoint_c",
        "windchill_c",
        "heatindex_c",
        "gust_kph",
        "is_day",
        "condition_text",
        "last_updated",
    ]

    where = "WHERE condition_text IS NOT NULL"
    params = {}
    if last_ts is not None:
        where += " AND last_updated > %(last_ts)s"
        params["last_ts"] = last_ts.isoformat()

    query = f"""
    SELECT {', '.join(cols)}
    FROM silver.weather_current_clean
    {where}
    ORDER BY last_updated ASC;
    """

    engine = get_engine()
    df = pd.read_sql(query, engine, params=params)
    return df


def append_to_training_csv(df: pd.DataFrame):
    # Drop last_updated before saving to training CSV to keep schema stable
    if "last_updated" in df.columns:
        df_save = df.drop(columns=["last_updated"]).copy()
    else:
        df_save = df.copy()

    # Drop rows with nulls in condition_text or required features
    feature_cols = [c for c in df_save.columns if c != "condition_text"]
    df_save = df_save.dropna(subset=["condition_text"] + feature_cols)

    if os.path.exists(TRAIN_CSV):
        df_save.to_csv(TRAIN_CSV, mode="a", header=False, index=False)
    else:
        df_save.to_csv(TRAIN_CSV, index=False)


def main():
    max_retries = 3
    last_ts = read_last_ts()
    print(f"Last processed timestamp: {last_ts}")

    # Retry logic for fetching new rows
    for attempt in range(max_retries):
        try:
            new_df = fetch_new_rows(last_ts)
            break
        except Exception as exc:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"Fetch failed (attempt {attempt + 1}/{max_retries}): {exc}")
                print(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"Failed to fetch rows after {max_retries} attempts. Giving up.")
                raise
    
    if new_df.empty:
        print("No new labeled rows to process.")
        return

    print(f"Fetched {len(new_df):,} new rows")

    # Remove duplicates before appending
    new_df, removed = filter_duplicates(new_df)
    if removed:
        print(f"Removed {removed:,} duplicate rows")
    if new_df.empty:
        print("No unique rows remaining after deduplication.")
        return
    print(f"Appending {len(new_df):,} unique rows to training CSV")

    append_to_training_csv(new_df)

    # Retrain using existing training script
    print("Retraining model using updated training CSV...")
    try:
        import train_model

        train_model.main()
    except Exception as exc:
        print("Retrain failed:", exc)
        raise

    # Persist last timestamp processed
    max_ts = pd.to_datetime(new_df["last_updated"]).max()
    write_last_ts(pd.to_datetime(max_ts).to_pydatetime())
    print(f"Updated last retrain timestamp to: {max_ts}")


if __name__ == "__main__":
    main()
