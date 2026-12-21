# Benchmark server: Flask application performing the timed
# encryption/decryption inside a resource-limited container.
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install pinned dependencies first to make use of the layer cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 5000

CMD ["python", "app.py"]