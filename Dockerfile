FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV HF_HUB_ENABLE_HF_TRANSFER=1

# System dependencies
RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu121 && \
    pip3 install --no-cache-dir \
    llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121 && \
    pip3 install --no-cache-dir \
    huggingface-hub hf_transfer \
    rich flask gunicorn \
    diffusers transformers accelerate safetensors \
    scipy xformers

# Copy app
COPY . .

# Models and outputs are volumes so they persist
RUN mkdir -p /app/models /app/outputs
VOLUME ["/app/models", "/app/outputs"]

EXPOSE 8000

# Default: run with gunicorn for production
CMD ["gunicorn", "server:app", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "1", \
     "--threads", "4", \
     "--timeout", "600"]
