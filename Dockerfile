FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY anuman ./anuman
RUN pip install --no-cache-dir . && useradd --system anuman
COPY forecasts ./forecasts
COPY registry ./registry
USER anuman
EXPOSE 8000
CMD ["python", "-m", "anuman", "serve", "--host", "0.0.0.0"]
