FROM apache/spark:3.5.1-python3

USER root

RUN pip install --no-cache-dir psycopg2-binary==2.9.9 requests==2.32.3

COPY spark_jobs /opt/spark_jobs
