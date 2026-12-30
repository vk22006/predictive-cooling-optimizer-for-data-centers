# SPDX-License-Identifier: MIT
# Production Dockerfile for Predictive Cooling Optimizer FastAPI Backend
FROM python:3.11-slim

WORKDIR /app

# Install system utilities if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.txt

# Copy backend, core, data, and models
COPY backend/ ./backend/
COPY core/ ./core/
COPY data/ ./data/
COPY models/ ./models/

# Default environment configuration
ENV PYTHONUNBUFFERED=1 \
    PORT=8000 \
    ENVIRONMENT=production

# Application and model files remain owned by root.
USER 10001:10001

EXPOSE 8000

# Health check using the standardized health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS --max-time 4 "http://127.0.0.1:${PORT}/api/health" || exit 1

# Execute backend using uvicorn
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
