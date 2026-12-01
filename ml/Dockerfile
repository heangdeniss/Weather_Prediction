FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=10001:10001 *.py ./
COPY --chown=10001:10001 training_data.csv ./training_data.csv
COPY --chown=10001:10001 model/ ./model/

RUN mkdir -p /app/model && chown -R 10001:10001 /app
USER 10001:10001

CMD ["python", "schedule_data_refresh.py"]
