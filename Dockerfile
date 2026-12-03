FROM python:3.11-slim
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY ai_service ./ai_service
COPY device_forecast.py demo_forecast.py ./
RUN python device_forecast.py generate --terminals 24 --days 21 --seed 42 \
    && python device_forecast.py train --events data/synthetic-xfs/events.jsonl \
    && useradd --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser
EXPOSE 8050
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8050/api/v1/health', timeout=3)"
CMD ["python", "demo_forecast.py", "--serve", "--host", "0.0.0.0", "--port", "8050"]
