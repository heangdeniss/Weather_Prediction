import os
from typing import Any, Optional

import psycopg2
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, current_timestamp, from_json, to_timestamp
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)


KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "weather_raw")

POSTGRES_HOST = os.getenv("POSTGRES_HOST", "postgres_dw")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "postgres")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "123")

CHECKPOINT_LOCATION = os.getenv("CHECKPOINT_LOCATION", "/tmp/checkpoints/weather_streaming")

JDBC_URL = f"jdbc:postgresql://{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
JDBC_PROPS = {
    "user": POSTGRES_USER,
    "password": POSTGRES_PASSWORD,
    "driver": "org.postgresql.Driver",
}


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
    value = row[name]
    return value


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
                        DO UPDATE SET
                            timezone_id = EXCLUDED.timezone_id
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

                    condition_text = safe_value(row, "condition_text") or "Unknown"
                    condition_code = safe_value(row, "condition_code")

                    cur.execute(
                        """
                        INSERT INTO gold.dim_condition (condition_text, condition_code)
                        VALUES (%s, %s)
                        ON CONFLICT (condition_text, condition_code)
                        DO UPDATE SET
                            condition_text = EXCLUDED.condition_text
                        RETURNING condition_id;
                        """,
                        (condition_text, condition_code),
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


def process_microbatch(batch_df: DataFrame, batch_id: int) -> None:
    if batch_df.rdd.isEmpty():
        return

    batch_df.persist()

    bronze_df = batch_df.select(
        col("kafka_key"),
        col("raw_json"),
        col("kafka_timestamp"),
        current_timestamp().alias("ingested_at"),
    )
    write_jdbc(bronze_df, "bronze.weather_raw")


    silver_df = (
        batch_df.select(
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
        .where(col("location_name").isNotNull())
    )

    write_jdbc(silver_df, "silver.weather_current_clean")
    upsert_gold(silver_df, batch_id)

    batch_df.unpersist()


def main() -> None:
    spark = (
        SparkSession.builder.appName("weatherapi-kafka-postgres-streaming")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    kafka_raw_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP_SERVERS)
        .option("subscribe", KAFKA_TOPIC)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed_df = kafka_raw_df.selectExpr(
        "CAST(key AS STRING) AS kafka_key",
        "CAST(value AS STRING) AS raw_json",
        "timestamp AS kafka_timestamp",
    ).withColumn("json", from_json(col("raw_json"), weather_schema))

    query = (
        parsed_df.writeStream.foreachBatch(process_microbatch)
        .option("checkpointLocation", CHECKPOINT_LOCATION)
        .option("failOnDataLoss", "false")
        .trigger(processingTime="30 seconds")
        .start()
    )

    query.awaitTermination()


if __name__ == "__main__":
    main()
