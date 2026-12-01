CREATE SCHEMA IF NOT EXISTS bronze;
CREATE SCHEMA IF NOT EXISTS silver;
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS bronze.weather_raw (
    id BIGSERIAL PRIMARY KEY,
    kafka_key TEXT,
    raw_json TEXT NOT NULL,
    source TEXT DEFAULT 'weatherapi_current',
    kafka_timestamp TIMESTAMPTZ,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS silver.weather_current_clean (
    id BIGSERIAL PRIMARY KEY,
    location_name TEXT,
    region TEXT,
    country TEXT,
    lat DOUBLE PRECISION,
    lon DOUBLE PRECISION,
    timezone_id TEXT,
    localtime_ts TIMESTAMP,
    last_updated TIMESTAMP,
    temp_c DOUBLE PRECISION,
    temp_f DOUBLE PRECISION,
    is_day INT,
    condition_text TEXT,
    condition_code INT,
    wind_mph DOUBLE PRECISION,
    wind_kph DOUBLE PRECISION,
    wind_degree INT,
    wind_dir TEXT,
    pressure_mb DOUBLE PRECISION,
    pressure_in DOUBLE PRECISION,
    precip_mm DOUBLE PRECISION,
    precip_in DOUBLE PRECISION,
    humidity INT,
    cloud INT,
    feelslike_c DOUBLE PRECISION,
    feelslike_f DOUBLE PRECISION,
    windchill_c DOUBLE PRECISION,
    heatindex_c DOUBLE PRECISION,
    dewpoint_c DOUBLE PRECISION,
    visibility_km DOUBLE PRECISION,
    uv DOUBLE PRECISION,
    gust_kph DOUBLE PRECISION,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS gold.dim_location (
    location_id SERIAL PRIMARY KEY,
    location_name TEXT NOT NULL,
    region TEXT,
    country TEXT,
    lat DOUBLE PRECISION,
    lon DOUBLE PRECISION,
    timezone_id TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (location_name, region, country, lat, lon, timezone_id)
);

CREATE TABLE IF NOT EXISTS gold.dim_condition (
    condition_id SERIAL PRIMARY KEY,
    condition_text TEXT NOT NULL,
    condition_code INT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (condition_text, condition_code)
);

CREATE TABLE IF NOT EXISTS gold.fact_weather_current (
    weather_id BIGSERIAL PRIMARY KEY,
    location_id INT NOT NULL REFERENCES gold.dim_location(location_id),
    condition_id INT REFERENCES gold.dim_condition(condition_id),
    observation_time TIMESTAMP NOT NULL,
    temp_c DOUBLE PRECISION,
    feelslike_c DOUBLE PRECISION,
    humidity INT,
    wind_kph DOUBLE PRECISION,
    pressure_mb DOUBLE PRECISION,
    precip_mm DOUBLE PRECISION,
    cloud INT,
    uv DOUBLE PRECISION,
    visibility_km DOUBLE PRECISION,
    batch_id BIGINT,
    ingested_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (location_id, observation_time)
);

CREATE INDEX IF NOT EXISTS idx_bronze_weather_raw_ingested_at
    ON bronze.weather_raw (ingested_at DESC);

CREATE INDEX IF NOT EXISTS idx_silver_weather_clean_last_updated
    ON silver.weather_current_clean (last_updated DESC);

CREATE INDEX IF NOT EXISTS idx_fact_weather_observation_time
    ON gold.fact_weather_current (observation_time DESC);
