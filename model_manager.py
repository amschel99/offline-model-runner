"""Model manager - detects model types, capabilities, and handles loading."""

import json
from pathlib import Path

from config import (
    MODELS_DIR,
    MODEL_TYPE_TEXT, MODEL_TYPE_IMAGE, MODEL_TYPE_AUDIO, MODEL_TYPE_VIDEO,
)


def detect_model_type(path: Path) -> str | None:
    """Detect whether a model is text, image, audio, or video."""
    if path.is_file() and path.suffix == ".gguf":
        return MODEL_TYPE_TEXT

    if path.is_dir():
        # Diffusers models have model_index.json
        index_file = path / "model_index.json"
        if index_file.exists():
            try:
                index = json.loads(index_file.read_text())
                pipeline_class = index.get("_class_name", "")

                # Video pipelines
                video_keywords = ["Video", "AnimateDiff", "TextToVideo", "I2VGen"]
                if any(kw in pipeline_class for kw in video_keywords):
                    return MODEL_TYPE_VIDEO

                # Image pipelines (default for diffusers)
                return MODEL_TYPE_IMAGE
            except (json.JSONDecodeError, KeyError):
                return MODEL_TYPE_IMAGE

        # Transformers models have config.json
        config_file = path / "config.json"
        if config_file.exists():
            try:
                config = json.loads(config_file.read_text())
                architectures = config.get("architectures", [])
                model_type = config.get("model_type", "").lower()
                arch_str = str(architectures).lower()

                # Audio: TTS and ASR models
                audio_keywords = [
                    "whisper", "wav2vec", "hubert", "speech_to_text",
                    "vits", "speecht5", "bark", "parler", "seamless",
                    "encodec", "musicgen",
                ]
                if any(kw in model_type or kw in arch_str for kw in audio_keywords):
                    return MODEL_TYPE_AUDIO

                # Video models in transformers format
                video_keywords = ["videomae", "timesformer", "vivit"]
                if any(kw in model_type or kw in arch_str for kw in video_keywords):
                    return MODEL_TYPE_VIDEO

                # Image models in transformers format
                image_keywords = ["vit", "clip", "deit", "swin"]
                if any(kw in model_type for kw in image_keywords):
                    return MODEL_TYPE_IMAGE

                # Default: text model
                return MODEL_TYPE_TEXT
            except (json.JSONDecodeError, KeyError):
                pass

    return None


def detect_capabilities(path: Path, model_type: str) -> list[str]:
    """Detect what a model can do based on its type and config."""
    if model_type == MODEL_TYPE_TEXT:
        return ["chat", "text_completion"]

    if model_type == MODEL_TYPE_IMAGE:
        caps = ["image_generation"]
        index_file = path / "model_index.json"
        if index_file.exists():
            try:
                index = json.loads(index_file.read_text())
                pipeline_class = index.get("_class_name", "")
                if "Img2Img" in pipeline_class:
                    caps.append("image_to_image")
                elif "Inpaint" in pipeline_class:
                    caps.append("inpainting")
                else:
                    caps.append("image_to_image")
                if "XL" in pipeline_class or "SDXL" in str(path):
                    caps.append("high_resolution")
            except (json.JSONDecodeError, KeyError):
                pass
        return caps

    if model_type == MODEL_TYPE_AUDIO:
        caps = []
        config_file = path / "config.json"
        if config_file.exists():
            try:
                config = json.loads(config_file.read_text())
                model_t = config.get("model_type", "").lower()
                arch_str = str(config.get("architectures", [])).lower()

                tts_kw = ["vits", "speecht5", "bark", "parler", "seamless_m4t"]
                stt_kw = ["whisper", "wav2vec", "hubert", "speech_to_text"]
                music_kw = ["musicgen", "encodec"]

                if any(kw in model_t or kw in arch_str for kw in tts_kw):
                    caps.append("text_to_speech")
                if any(kw in model_t or kw in arch_str for kw in stt_kw):
                    caps.append("speech_to_text")
                if any(kw in model_t or kw in arch_str for kw in music_kw):
                    caps.append("music_generation")
            except (json.JSONDecodeError, KeyError):
                pass
        return caps or ["audio"]

    if model_type == MODEL_TYPE_VIDEO:
        return ["video_generation"]

    return []


def get_capability_labels(capabilities: list[str]) -> list[dict]:
    """Return human-readable labels with colors for capabilities."""
    labels = {
        "chat": {"label": "Chat", "color": "#7c6df5"},
        "text_completion": {"label": "Text Completion", "color": "#60a5fa"},
        "image_generation": {"label": "Image Generation", "color": "#4ade80"},
        "image_to_image": {"label": "Image to Image", "color": "#fb923c"},
        "inpainting": {"label": "Inpainting", "color": "#f472b6"},
        "high_resolution": {"label": "High Resolution", "color": "#a78bfa"},
        "text_to_speech": {"label": "Text to Speech", "color": "#fbbf24"},
        "speech_to_text": {"label": "Speech to Text", "color": "#34d399"},
        "music_generation": {"label": "Music Generation", "color": "#f97316"},
        "video_generation": {"label": "Video Generation", "color": "#ec4899"},
        "audio": {"label": "Audio", "color": "#fbbf24"},
    }
    return [labels.get(c, {"label": c, "color": "#999"}) for c in capabilities]


def scan_models() -> list[dict]:
    """Scan the models directory and return info about all models."""
    models = []

    # Scan GGUF files
    for f in sorted(MODELS_DIR.glob("*.gguf")):
        model_type = MODEL_TYPE_TEXT
        caps = detect_capabilities(f, model_type)
        models.append({
            "filename": f.name,
            "path": str(f),
            "size_gb": round(f.stat().st_size / (1024**3), 2),
            "type": model_type,
            "capabilities": caps,
            "capability_labels": get_capability_labels(caps),
        })

    # Scan directories (diffusers, transformers models)
    for d in sorted(MODELS_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_")):
            continue

        model_type = detect_model_type(d)
        if model_type is None:
            continue

        caps = detect_capabilities(d, model_type)
        size_bytes = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        models.append({
            "filename": d.name,
            "path": str(d),
            "size_gb": round(size_bytes / (1024**3), 2),
            "type": model_type,
            "capabilities": caps,
            "capability_labels": get_capability_labels(caps),
        })

    return models
