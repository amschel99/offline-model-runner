#!/bin/bash
# ============================================
# Vast.ai Quick Setup for Offline Models
# ============================================
#
# HOW TO USE ON VAST.AI:
#
# 1. Rent a GPU instance on vast.ai
#    - Pick a template with PyTorch + CUDA (e.g. "PyTorch 2.x")
#    - Minimum: 1x GPU with 8GB+ VRAM, 16GB RAM
#    - Recommended: RTX 3090/4090 or A100 for big models
#
# 2. SSH into your instance:
#    ssh -p <port> root@<ip>
#
# 3. Clone and run this script:
#    git clone <your-repo-url> /app/offline-models
#    cd /app/offline-models
#    bash vastai-setup.sh
#
# 4. Or use the on-create script (paste in Vast.ai):
#    apt-get update && apt-get install -y git
#    git clone <your-repo-url> /app/offline-models
#    cd /app/offline-models && bash vastai-setup.sh
#
# ============================================

set -e

echo ""
echo "  =================================="
echo "  Offline Models - Vast.ai Setup"
echo "  =================================="
echo ""

cd "$(dirname "$0")"

# Install dependencies
echo "[1/4] Installing Python dependencies..."
pip install --no-cache-dir \
    llama-cpp-python \
    huggingface-hub hf_transfer \
    rich flask gunicorn \
    diffusers transformers accelerate safetensors \
    scipy 2>&1 | tail -5

# Try installing xformers for faster image gen (optional)
pip install --no-cache-dir xformers 2>/dev/null || echo "xformers not available for this CUDA version, skipping"

# Enable fast downloads
export HF_HUB_ENABLE_HF_TRANSFER=1

# Create dirs
mkdir -p models outputs

# Detect GPU
echo ""
echo "[2/4] Detecting GPU..."
python3 -c "
import torch
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    mem = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    print(f'  GPU: {name} ({mem} GB VRAM)')
else:
    print('  No GPU detected - running on CPU')
"

# Set password
echo ""
echo "[3/4] Security setup..."
if [ -z "$OFFLINE_MODELS_PASSWORD" ]; then
    # Generate a random password
    export OFFLINE_MODELS_PASSWORD=$(python3 -c "import secrets; print(secrets.token_urlsafe(16))")
    echo "  Generated password: $OFFLINE_MODELS_PASSWORD"
    echo "  (save this! you need it to access the UI)"
else
    echo "  Using password from OFFLINE_MODELS_PASSWORD env var"
fi

# Get the public IP/port
echo ""
echo "[4/4] Starting server..."
PUBLIC_IP=$(curl -s ifconfig.me 2>/dev/null || echo "your-vast-ip")

echo ""
echo "  =================================="
echo "  Server starting!"
echo "  =================================="
echo ""
echo "  URL: http://$PUBLIC_IP:8000"
echo "  Password: $OFFLINE_MODELS_PASSWORD"
echo ""
echo "  Go to Models tab to download models."
echo "  Downloads are fast on Vast.ai (1-10 Gbps)."
echo ""

# Run with gunicorn for production
gunicorn server:app \
    --bind 0.0.0.0:8000 \
    --workers 1 \
    --threads 4 \
    --timeout 600
