"""
Extract weather data from PostgreSQL silver layer and save as a training CSV.
Full refresh on every run — deduplicates by last_updated before writing.

Usage:
    python prepare_training_data.py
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

OUTPUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data.csv")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
LAST_REFRESH_FILE = os.path.join(MODEL_DIR, "last_data_refresh.txt")
LAST_RETRAIN_FILE = os.path.join(MODEL_DIR, "last_retrain.txt")

QUERY = """
SELECT
    last_updated,
    temp_c,
    feelslike_c,
    humidity,
    wind_kph,
    wind_degree,
    pressure_mb,
    precip_mm,
    cloud,
    uv,
    visibility_km,
    dewpoint_c,
    windchill_c,
    heatindex_c,
    gust_kph,
    is_day,
    condition_text
FROM silver.weather_current_clean
WHERE condition_text IS NOT NULL
  AND temp_c IS NOT NULL
ORDER BY last_updated ASC;
"""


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


def get_engine():
    """Create engine with connection pooling and timeouts."""
    return create_engine(
        f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
        f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
        poolclass=QueuePool,
        pool_size=5,
        max_overflow=10,
        pool_recycle=3600,  # Recycle connections every hour
        pool_pre_ping=True,  # Test connection before using
        connect_args={"connect_timeout": 10}
    )


def main():
    max_retries = 3
    for attempt in range(max_retries):
        try:
            engine = get_engine()
            print("Connecting to PostgreSQL and extracting data...")
            df = pd.read_sql(QUERY, engine)
            print(f"Extracted {len(df):,} rows")
            break
        except Exception as exc:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                print(f"Connection failed (attempt {attempt + 1}/{max_retries}): {exc}")
                print(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"Failed to connect after {max_retries} attempts. Giving up.")
                raise

    if df.empty:
        print("No labeled rows in silver.weather_current_clean yet; keeping existing training CSV.")
        return

    # Remove duplicate last_updated entries before writing
    df, removed = filter_duplicates(df)
    if removed:
        print(f"Removed {removed:,} duplicate last_updated entries")
    print(f"Unique timestamps: {len(df):,}")

    # Capture latest timestamp before dropping last_updated so incremental retrain stays in sync
    max_ts = pd.to_datetime(df["last_updated"]).max()

    # Drop last_updated — not a model feature, only used for deduplication
    df = df.drop(columns=["last_updated"])

    feature_cols = [c for c in df.columns if c != "condition_text"]
    df = df.dropna(subset=["condition_text"] + feature_cols)
    print(f"After dropping nulls: {len(df):,} rows")

    print(f"\nUnique conditions: {df['condition_text'].nunique()}")
    print("Top conditions:")
    print(df["condition_text"].value_counts().head(15).to_string())

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved → {OUTPUT_CSV}")

    # Record the timestamp of last successful refresh
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(LAST_REFRESH_FILE, "w", encoding="utf-8") as f:
        f.write(datetime.now().isoformat())
    if pd.notna(max_ts):
        with open(LAST_RETRAIN_FILE, "w", encoding="utf-8") as f:
            f.write(max_ts.to_pydatetime().isoformat())
    print(f"Recorded refresh timestamp → {LAST_REFRESH_FILE}")


if __name__ == "__main__":
    main()
