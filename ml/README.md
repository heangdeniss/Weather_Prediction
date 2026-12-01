Micro-batch retraining

Run `live_retrain.py` periodically (cron, systemd timer, or scheduler) to pick up newly labeled rows from the Postgres `silver.weather_current_clean` table and retrain the model.

Example cron (every 15 minutes):

*/15 * * * * cd /path/to/Weather-Prediction/ml && /usr/bin/python3 live_retrain.py >> /var/log/ml_retrain.log 2>&1

Notes:
- `POSTGRES_*` env vars are read from the environment.
- The script writes a `model/last_retrain.txt` marker so it only fetches new rows.
- The script calls the existing `train_model.py` script to perform the training and save model artifacts.
