# Hardware-Aware Model Optimizer — reproducible CPU benchmark environment
# Build:  docker build -t hamo .
# Run:    docker run --rm hamo python scripts/run_pipeline.py --model mobilenet_v3_small --modes fp32 int8_dynamic int8_static

FROM python:3.11-slim

WORKDIR /app

# System deps for OpenCV (future extension) and general build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

# Create results directory
RUN mkdir -p results/onnx

# Default: run the full benchmark
CMD ["python", "scripts/run_pipeline.py", \
     "--model", "mobilenet_v3_small", \
     "--modes", "fp32", "int8_dynamic", "int8_static", \
     "--export-onnx"]
