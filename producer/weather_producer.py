import json
import os
import time
from datetime import datetime, timezone

import requests
from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError, NoBrokersAvailable
# python prepare_training_data.py

API_KEY = os.getenv("WEATHER_API_KEY")
CITY = os.getenv("WEATHER_CITY", "London")
API_BASE_URL = os.getenv("WEATHER_API_BASE_URL", "http://api.weatherapi.com/v1/current.json")
AQI = os.getenv("WEATHER_AQI", "no")

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "weather_raw")
INTERVAL_SECONDS = int(os.getenv("PRODUCER_INTERVAL_SECONDS", "30"))


def require_api_key() -> None:
    if not API_KEY or API_KEY == "PUT_YOUR_WEATHERAPI_KEY_HERE":
        raise RuntimeError(
            "WEATHER_API_KEY is missing. Copy .env.example to .env and set WEATHER_API_KEY."
        )


def create_topic_if_needed() -> None:
    while True:
        try:
            admin = KafkaAdminClient(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                client_id="weather-topic-admin",
            )
            existing_topics = admin.list_topics()
            if KAFKA_TOPIC not in existing_topics:
                topic = NewTopic(name=KAFKA_TOPIC, num_partitions=1, replication_factor=1)
                try:
                    admin.create_topics([topic])
                    print(f"Created Kafka topic: {KAFKA_TOPIC}", flush=True)
                except TopicAlreadyExistsError:
                    pass
            admin.close()
            return
        except NoBrokersAvailable:
            print("Kafka is not ready yet. Retrying in 5 seconds...", flush=True)
            time.sleep(5)
        except Exception as exc:
            print(f"Topic creation check failed: {exc}. Retrying in 5 seconds...", flush=True)
            time.sleep(5)


def build_producer() -> KafkaProducer:
    while True:
        try:
            return KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                key_serializer=lambda v: v.encode("utf-8"),
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                linger_ms=100,
                retries=5,
            )
        except NoBrokersAvailable:
            print("Kafka producer cannot connect yet. Retrying in 5 seconds...", flush=True)
            time.sleep(5)


def fetch_weather() -> dict:
    response = requests.get(
        API_BASE_URL,
        params={"key": API_KEY, "q": CITY, "aqi": AQI},
        timeout=20,
    )
    response.raise_for_status()
    payload = response.json()

    # Add simple ingestion metadata while keeping the original API response structure.
    payload["_metadata"] = {
        "source": "weatherapi_current",
        "city_requested": CITY,
        "producer_ingested_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return payload


def main() -> None:
    require_api_key()
    create_topic_if_needed()
    producer = build_producer()

    print(
        f"Weather producer started. City={CITY}, Topic={KAFKA_TOPIC}, Interval={INTERVAL_SECONDS}s",
        flush=True,
    )

    while True:
        try:
            weather = fetch_weather()
            key = CITY.lower().replace(" ", "_")
            future = producer.send(KAFKA_TOPIC, key=key, value=weather)
            record_metadata = future.get(timeout=30)
            print(
                f"Sent weather event to Kafka topic={record_metadata.topic}, "
                f"partition={record_metadata.partition}, offset={record_metadata.offset}",
                flush=True,
            )
        except Exception as exc:
            print(f"Producer error: {exc}", flush=True)

        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
