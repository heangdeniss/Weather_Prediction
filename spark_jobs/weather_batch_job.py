import json
import os
from datetime import datetime, timezone
from typing import Any, Optional

import psycopg2
import requests
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, current_timestamp, from_json, lit, to_timestamp
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)


WEATHER_API_KEY = os.getenv("WEATHER_API_KEY")
WEATHER_API_BASE_URL = os.getenv("WEATHER_API_BASE_URL", "http://api.weatherapi.com/v1/current.json")
AQI = os.getenv("WEATHER_AQI", "no")
BATCH_CITIES = [
    city.strip()
    for city in os.getenv("BATCH_CITIES", "London,Phnom Penh,New York").split(",")
    if city.strip()
]

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres_dw")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "postgres")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "123")

JDBC_URL = f"jdbc:postgresql://{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"

weather_schema = StructType(
    [
        StructField(
            "location",
            StructType(
                [
                    StructField("name", StringType()),
                    StructField("region", StringType()),
                    StructField("country", StringType()),
                    StructField("lat", DoubleType()),
                    StructField("lon", DoubleType()),
                    StructField("tz_id", StringType()),
                    StructField("localtime_epoch", LongType()),
                    StructField("localtime", StringType()),
                ]
            ),
        ),
        StructField(
            "current",
            StructType(
                [
                    StructField("last_updated_epoch", LongType()),
                    StructField("last_updated", StringType()),
                    StructField("temp_c", DoubleType()),
                    StructField("temp_f", DoubleType()),
                    StructField("is_day", IntegerType()),
                    StructField(
                        "condition",
                        StructType(
                            [
                                StructField("text", StringType()),
                                StructField("icon", StringType()),
                                StructField("code", IntegerType()),
                            ]
                        ),
                    ),
                    StructField("wind_mph", DoubleType()),
                    StructField("wind_kph", DoubleType()),
                    StructField("wind_degree", IntegerType()),
                    StructField("wind_dir", StringType()),
                    StructField("pressure_mb", DoubleType()),
                    StructField("pressure_in", DoubleType()),
                    StructField("precip_mm", DoubleType()),
                    StructField("precip_in", DoubleType()),
                    StructField("humidity", IntegerType()),
                    StructField("cloud", IntegerType()),
                    StructField("feelslike_c", DoubleType()),
                    StructField("feelslike_f", DoubleType()),
                    StructField("windchill_c", DoubleType()),
                    StructField("heatindex_c", DoubleType()),
                    StructField("dewpoint_c", DoubleType()),
                    StructField("vis_km", DoubleType()),
                    StructField("uv", DoubleType()),
                    StructField("gust_kph", DoubleType()),
                ]
            ),
        ),
    ]
)


def require_api_key() -> None:
    if not WEATHER_API_KEY or WEATHER_API_KEY == "PUT_YOUR_WEATHERAPI_KEY_HERE":
        raise RuntimeError("WEATHER_API_KEY is missing. Set it in your .env file.")


def fetch_city(city: str) -> dict:
    response = requests.get(
        WEATHER_API_BASE_URL,
        params={"key": WEATHER_API_KEY, "q": city, "aqi": AQI},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()
    payload["_metadata"] = {
        "source": "weatherapi_current_batch",
        "city_requested": city,
        "batch_ingested_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return {
        "kafka_key": city.lower().replace(" ", "_"),
        "raw_json": json.dumps(payload),
        "source": "weatherapi_current_batch",
        "kafka_timestamp": datetime.now(timezone.utc).isoformat(),
    }


def write_jdbc(df: DataFrame, table_name: str, mode: str = "append") -> None:
    (
        df.write.format("jdbc")
        .option("url", JDBC_URL)
        .option("dbtable", table_name)
        .option("user", POSTGRES_USER)
        .option("password", POSTGRES_PASSWORD)
        .option("driver", "org.postgresql.Driver")
        .mode(mode)
        .save()
    )


def pg_connect():
    return psycopg2.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def safe_value(row: Any, name: str) -> Optional[Any]:
    return row[name]


def upsert_gold(silver_df: DataFrame, batch_id: int) -> None:
    rows = (
        silver_df.select(
            "location_name",
            "region",
            "country",
            "lat",
            "lon",
            "timezone_id",
            "last_updated",
            "condition_text",
            "condition_code",
            "temp_c",
            "feelslike_c",
            "humidity",
            "wind_kph",
            "pressure_mb",
            "precip_mm",
            "cloud",
            "uv",
            "visibility_km",
        )
        .where(col("location_name").isNotNull() & col("last_updated").isNotNull())
        .dropDuplicates(["location_name", "region", "country", "last_updated"])
        .collect()
    )

    if not rows:
        return

    conn = pg_connect()
    try:
        with conn:
            with conn.cursor() as cur:
                for row in rows:
                    cur.execute(
                        """
                        INSERT INTO gold.dim_location (
                            location_name, region, country, lat, lon, timezone_id
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (location_name, region, country, lat, lon, timezone_id)
                        DO UPDATE SET timezone_id = EXCLUDED.timezone_id
                        RETURNING location_id;
                        """,
                        (
                            safe_value(row, "location_name"),
                            safe_value(row, "region"),
                            safe_value(row, "country"),
                            safe_value(row, "lat"),
                            safe_value(row, "lon"),
                            safe_value(row, "timezone_id"),
                        ),
                    )
                    location_id = cur.fetchone()[0]

                    cur.execute(
                        """
                        INSERT INTO gold.dim_condition (condition_text, condition_code)
                        VALUES (%s, %s)
                        ON CONFLICT (condition_text, condition_code)
                        DO UPDATE SET condition_text = EXCLUDED.condition_text
                        RETURNING condition_id;
                        """,
                        (
                            safe_value(row, "condition_text") or "Unknown",
                            safe_value(row, "condition_code"),
                        ),
                    )
                    condition_id = cur.fetchone()[0]


                    cur.execute(
                        """
                        INSERT INTO gold.fact_weather_current (
                            location_id,
                            condition_id,
                            observation_time,
                            temp_c,
                            feelslike_c,
                            humidity,
                            wind_kph,
                            pressure_mb,
                            precip_mm,
                            cloud,
                            uv,
                            visibility_km,
                            batch_id
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (location_id, observation_time)
                        DO UPDATE SET
                            condition_id = EXCLUDED.condition_id,
                            temp_c = EXCLUDED.temp_c,
                            feelslike_c = EXCLUDED.feelslike_c,
                            humidity = EXCLUDED.humidity,
                            wind_kph = EXCLUDED.wind_kph,
                            pressure_mb = EXCLUDED.pressure_mb,
                            precip_mm = EXCLUDED.precip_mm,
                            cloud = EXCLUDED.cloud,
                            uv = EXCLUDED.uv,
                            visibility_km = EXCLUDED.visibility_km,
                            batch_id = EXCLUDED.batch_id,
                            ingested_at = NOW();
                        """,
                        (
                            location_id,
                            condition_id,
                            safe_value(row, "last_updated"),
                            safe_value(row, "temp_c"),
                            safe_value(row, "feelslike_c"),
                            safe_value(row, "humidity"),
                            safe_value(row, "wind_kph"),
                            safe_value(row, "pressure_mb"),
                            safe_value(row, "precip_mm"),
                            safe_value(row, "cloud"),
                            safe_value(row, "uv"),
                            safe_value(row, "visibility_km"),
                            batch_id,
                        ),
                    )
    finally:
        conn.close()


def main() -> None:
    require_api_key()

    spark = (
        SparkSession.builder.appName("weatherapi-batch-postgres")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    raw_records = [fetch_city(city) for city in BATCH_CITIES]
    raw_df = spark.createDataFrame(raw_records)

    bronze_df = raw_df.select(
        "kafka_key",
        "raw_json",
        "source",
        to_timestamp(col("kafka_timestamp")).alias("kafka_timestamp"),
        current_timestamp().alias("ingested_at"),
    )
    write_jdbc(bronze_df, "bronze.weather_raw")

    parsed_df = raw_df.withColumn("json", from_json(col("raw_json"), weather_schema))


    silver_df = parsed_df.select(
        col("json.location.name").alias("location_name"),
        col("json.location.region").alias("region"),
        col("json.location.country").alias("country"),
        col("json.location.lat").alias("lat"),
        col("json.location.lon").alias("lon"),
        col("json.location.tz_id").alias("timezone_id"),
        to_timestamp(col("json.location.localtime"), "yyyy-MM-dd HH:mm").alias("localtime_ts"),
        to_timestamp(col("json.current.last_updated"), "yyyy-MM-dd HH:mm").alias("last_updated"),
        col("json.current.temp_c").alias("temp_c"),
        col("json.current.temp_f").alias("temp_f"),
        col("json.current.is_day").alias("is_day"),
        col("json.current.condition.text").alias("condition_text"),
        col("json.current.condition.code").alias("condition_code"),
        col("json.current.wind_mph").alias("wind_mph"),
        col("json.current.wind_kph").alias("wind_kph"),
        col("json.current.wind_degree").alias("wind_degree"),
        col("json.current.wind_dir").alias("wind_dir"),
        col("json.current.pressure_mb").alias("pressure_mb"),
        col("json.current.pressure_in").alias("pressure_in"),
        col("json.current.precip_mm").alias("precip_mm"),
        col("json.current.precip_in").alias("precip_in"),
        col("json.current.humidity").alias("humidity"),
        col("json.current.cloud").alias("cloud"),
        col("json.current.feelslike_c").alias("feelslike_c"),
        col("json.current.feelslike_f").alias("feelslike_f"),
        col("json.current.windchill_c").alias("windchill_c"),
        col("json.current.heatindex_c").alias("heatindex_c"),
        col("json.current.dewpoint_c").alias("dewpoint_c"),
        col("json.current.vis_km").alias("visibility_km"),
        col("json.current.uv").alias("uv"),
        col("json.current.gust_kph").alias("gust_kph"),
        current_timestamp().alias("ingested_at"),
    )

    write_jdbc(silver_df, "silver.weather_current_clean")
    upsert_gold(silver_df, batch_id=-1)

    print(f"Batch job finished for cities: {', '.join(BATCH_CITIES)}")
    spark.stop()


if __name__ == "__main__":
    main()
