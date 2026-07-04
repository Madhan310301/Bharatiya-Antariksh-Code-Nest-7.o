# =============================================================================
# Dockerfile.ml — SatBridge ML Inference Server
#
# Builds a lightweight container for the FastAPI cross-modal retrieval API.
# Based on Python 3.11-slim with system dependencies for rasterio and FAISS.
#
# Build:   docker build -f Dockerfile.ml -t satbridge-ml .
# Run:     docker run -p 8000:8000 -v ./summer:/app/summer:ro satbridge-ml
# =============================================================================

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies required by rasterio (GDAL) and faiss-cpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgdal-dev \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (Docker layer caching)
COPY ml/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy ML source code
COPY ml/ ml/

# Copy model checkpoints (if available at build time)
COPY checkpoints/ checkpoints/

# Expose the API port
EXPOSE 8000

# Health check — probe the /health endpoint every 30s
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the inference server with a single worker
# (multiple workers would each load the model into memory)
CMD ["uvicorn", "ml.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
