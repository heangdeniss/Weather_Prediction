# WeatherAPI Real-Time ETL with Kafka, PySpark, PostgreSQL, and pgAdmin

This project implements this workflow:

```text
WeatherAPI current weather
        ↓
Python producer
        ↓
Kafka topic: weather_raw
        ↓
PySpark Structured Streaming
        ↓
PostgreSQL Data Warehouse
  ├── bronze.weather_raw
  ├── silver.weather_current_clean
  └── gold.dim_location, gold.dim_condition, gold.fact_weather_current
        ↓
pgAdmin
```

It also includes an optional PySpark batch job.

---

## 1. Requirements

Install:

- Docker Desktop
- Docker Compose plugin

Check:

```bash
docker --version
docker compose version
```

---

## 2. Configure your API key

Copy the example env file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
copy .env.example .env
```

Open `.env` and set:

```env
WEATHER_API_KEY=your_real_weatherapi_key_here
WEATHER_CITY=London
```

---

## 3. Start the full project

```bash
docker compose up --build
```

Keep this terminal open.

The services are:

| Service | Purpose |
|---|---|
| `weather_producer` | Calls WeatherAPI repeatedly and sends JSON to Kafka |
| `kafka` | Stores raw real-time weather events |
| `spark_streaming` | Reads Kafka and loads PostgreSQL warehouse |
| `postgres_dw` | Data warehouse database |
| `pgadmin` | Browser UI for PostgreSQL |
| `dashboard` | Streamlit dashboard for Bronze, Silver, and Gold visualization |

---

## 4. Open pgAdmin

Go to:

```text
http://localhost:5050
```

Login:

```text
Email: admin@admin.com
Password: admin
```

Add a new PostgreSQL server:

### General tab

```text
Name: weather_dw
```

### Connection tab

```text
Host name/address: postgres_dw
Port: 5432
Maintenance database: weather_dw
Username: postgres
Password: postgres
```

Then click **Save**.

Important: inside Docker, pgAdmin connects to PostgreSQL using host `postgres_dw` and port `5432`.
From your own computer terminal, use `localhost` and port `5433`.

## 4b. Open the Streamlit dashboard

Go to:

```text
http://localhost:8501
```

The dashboard includes:

- Bronze layer: raw Kafka/WeatherAPI ingestion preview
- Silver layer: cleaned weather trends and quality-friendly analytics
- Gold layer: star schema facts and reporting views

If you want to run the dashboard outside Docker instead:

```powershell
pip install -r dashboard\requirements.txt
streamlit run dashboard\app.py
```

When running outside Docker from your host machine, the app defaults to:

```text
localhost:5433 / weather_dw / postgres / postgres
```

---

## 5. SQL queries to view data

In pgAdmin, open Query Tool and run:

### Bronze layer: raw/staging

```sql
SELECT *
FROM bronze.weather_raw
ORDER BY ingested_at DESC
LIMIT 10;
```

### Silver layer: cleaned weather data

```sql
SELECT
    location_name,
    country,
    last_updated,
    temp_c,
    condition_text,
    humidity,
    wind_kph,
    ingested_at
FROM silver.weather_current_clean
ORDER BY ingested_at DESC
LIMIT 10;
```

### Gold layer: star schema

```sql
SELECT
    f.weather_id,
    l.location_name,
    l.country,
    c.condition_text,
    f.observation_time,
    f.temp_c,
    f.feelslike_c,
    f.humidity,
    f.wind_kph,
    f.pressure_mb,
    f.ingested_at
FROM gold.fact_weather_current f
JOIN gold.dim_location l
    ON f.location_id = l.location_id
LEFT JOIN gold.dim_condition c
    ON f.condition_id = c.condition_id
ORDER BY f.observation_time DESC
LIMIT 20;
```

---

## 6. Run optional PySpark batch job

The streaming service already runs automatically.

To run the batch job once for multiple cities:

```bash
docker compose run --rm \
  -e BATCH_CITIES="London,Phnom Penh,New York" \
  spark_streaming \
        /opt/spark/bin/spark-submit \
  --master local[*] \
  --packages org.postgresql:postgresql:42.7.3 \
  /opt/spark_jobs/weather_batch_job.py
```

Windows PowerShell version:

```powershell
docker compose run --rm `
  -e BATCH_CITIES="London,Phnom Penh,New York" `
  spark_streaming `
        /opt/spark/bin/spark-submit `
  --master local[*] `
  --packages org.postgresql:postgresql:42.7.3 `
  /opt/spark_jobs/weather_batch_job.py
```

---

## 7. Useful Docker commands

See running containers:

```bash
docker ps
```

See producer logs:

```bash
docker logs -f weather_producer
```

See Spark logs:

```bash
docker logs -f spark_streaming
```

Enter PostgreSQL directly:

```bash
docker exec -it postgres_dw psql -U postgres -d weather_dw
```

Inside psql:

```sql
\dt bronze.*
\dt silver.*
\dt gold.*
SELECT COUNT(*) FROM bronze.weather_raw;
SELECT COUNT(*) FROM silver.weather_current_clean;
SELECT COUNT(*) FROM gold.fact_weather_current;
```

Stop everything:

```bash
docker compose down
```

Stop and delete database data:

```bash
docker compose down -v
```

---

## 8. Notes

- Bronze keeps raw JSON as text.
- Silver stores cleaned and flattened weather fields.
- Gold stores a simple star schema:
  - `gold.dim_location`
  - `gold.dim_condition`
  - `gold.fact_weather_current`
- The streaming job uses a checkpoint volume, so it remembers Kafka offsets.
- If you change `postgres/init.sql` after the database volume already exists, run `docker compose down -v` before starting again.
