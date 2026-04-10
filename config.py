import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Generated outputs (images, audio, video)
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# Default text inference settings
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_THREADS = os.cpu_count() or 4

# GPU auto-detection
def _detect_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            return True
    except ImportError:
        pass
    return False

HAS_GPU = _detect_gpu()
DEFAULT_GPU_LAYERS = -1 if HAS_GPU else 0  # -1 = all layers on GPU
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 512

# Default image generation settings
DEFAULT_IMAGE_STEPS = 20
DEFAULT_IMAGE_WIDTH = 512
DEFAULT_IMAGE_HEIGHT = 512
DEFAULT_IMAGE_CFG = 7.5

# Model types
MODEL_TYPE_TEXT = "text"
MODEL_TYPE_IMAGE = "image"
MODEL_TYPE_AUDIO = "audio"
MODEL_TYPE_VIDEO = "video"

# Text models registry: name -> (HuggingFace repo, filename, description)
TEXT_MODEL_REGISTRY = {
    "tinyllama-1b": (
        "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        "Tiny & fast, good for testing (~670MB)",
    ),
    "phi-3-mini": (
        "bartowski/Phi-3.1-mini-4k-instruct-GGUF",
        "Phi-3.1-mini-4k-instruct-Q4_K_M.gguf",
        "Strong reasoning & code (~2.3GB)",
    ),
    "mistral-7b": (
        "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
        "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        "Best all-rounder (~4.1GB)",
    ),
    "llama3-8b": (
        "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "Top quality chat (~4.7GB)",
    ),
    "qwen2-7b": (
        "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "qwen2.5-7b-instruct-q4_k_m.gguf",
        "Great for code & multilingual (~4.4GB)",
    ),
    "gemma-2b": (
        "bartowski/gemma-2-2b-it-GGUF",
        "gemma-2-2b-it-Q4_K_M.gguf",
        "Small & capable (~1.5GB)",
    ),
}

# Image models registry: name -> (HuggingFace repo, description)
IMAGE_MODEL_REGISTRY = {
    "sd-1.5": (
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "Classic Stable Diffusion, good on CPU (~5GB)",
    ),
    "sd-turbo": (
        "stabilityai/sd-turbo",
        "Fast, fewer steps needed (~5GB)",
    ),
    "sdxl-turbo": (
        "stabilityai/sdxl-turbo",
        "Higher quality, needs more RAM (~7GB)",
    ),
    "openjourney": (
        "prompthero/openjourney-v4",
        "Midjourney-style art (~2GB)",
    ),
}

# Audio models registry: name -> (HuggingFace repo, description)
AUDIO_MODEL_REGISTRY = {
    "speecht5-tts": (
        "microsoft/speecht5_tts",
        "Text-to-speech, natural English voice (~1.5GB)",
    ),
    "bark-small": (
        "suno/bark-small",
        "Text-to-speech, expressive & multilingual (~2GB)",
    ),
    "whisper-tiny": (
        "openai/whisper-tiny",
        "Speech-to-text, fast transcription (~150MB)",
    ),
    "whisper-base": (
        "openai/whisper-base",
        "Speech-to-text, better accuracy (~290MB)",
    ),
    "whisper-small": (
        "openai/whisper-small",
        "Speech-to-text, good accuracy (~960MB)",
    ),
}

# Video models registry: name -> (HuggingFace repo, description)
VIDEO_MODEL_REGISTRY = {
    "modelscope-t2v": (
        "damo-vilab/text-to-video-ms-1.7b",
        "Text-to-video, small & CPU-friendly (~3.5GB)",
    ),
}

# Combined registry for backward compat (text only)
MODEL_REGISTRY = TEXT_MODEL_REGISTRY
