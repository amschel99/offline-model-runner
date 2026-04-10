"""Audio engine - text-to-speech and speech-to-text using transformers."""

import time
import uuid
from pathlib import Path

import torch
import numpy as np

from config import OUTPUTS_DIR


class AudioEngine:
    """Load a transformers audio model for TTS or STT."""

    def __init__(self, model_path: str | Path, verbose: bool = False):
        self.model_path = Path(model_path)
        self.verbose = verbose
        self._capabilities = []
        self._pipeline = None
        self._task = None

        if verbose:
            print(f"Loading audio model: {self.model_path}")

        # Detect what kind of audio model this is
        self._detect_and_load()

        if verbose:
            print(f"Audio model loaded. Capabilities: {self._capabilities}")

    def _detect_and_load(self):
        """Detect the audio model type and load the appropriate pipeline."""
        import json
        import torch
        from transformers import pipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        config_path = self.model_path / "config.json"
        if not config_path.exists():
            raise ValueError(f"No config.json found in {self.model_path}")

        config = json.loads(config_path.read_text())
        architectures = config.get("architectures", [])
        model_type = config.get("model_type", "").lower()

        # Detect TTS models
        tts_indicators = ["speech", "tts", "vits", "speecht5", "bark", "parler"]
        if any(ind in model_type for ind in tts_indicators) or \
           any(ind in str(architectures).lower() for ind in tts_indicators):
            self._task = "text-to-speech"
            self._capabilities = ["text_to_speech"]
            self._pipeline = pipeline(
                "text-to-speech",
                model=str(self.model_path),
                device=self.device,
            )
            return

        # Detect STT / ASR models
        stt_indicators = ["whisper", "wav2vec", "hubert", "speech_to_text"]
        if any(ind in model_type for ind in stt_indicators) or \
           any(ind in str(architectures).lower() for ind in stt_indicators):
            self._task = "automatic-speech-recognition"
            self._capabilities = ["speech_to_text"]
            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=str(self.model_path),
                device=self.device,
            )
            return

        raise ValueError(f"Could not detect audio model type from architectures: {architectures}")

    def text_to_speech(self, text: str) -> dict:
        """Generate audio from text. Returns path and metadata."""
        if "text_to_speech" not in self._capabilities:
            raise RuntimeError("This model doesn't support text-to-speech")

        start = time.time()
        result = self._pipeline(text)
        elapsed = round(time.time() - start, 1)

        # Save audio
        filename = f"tts_{int(time.time())}_{uuid.uuid4().hex[:6]}.wav"
        output_path = OUTPUTS_DIR / filename

        import scipy.io.wavfile
        sample_rate = result["sampling_rate"]
        audio_data = result["audio"]

        # Ensure proper shape and type
        if isinstance(audio_data, np.ndarray):
            if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
                audio_data = (audio_data * 32767).astype(np.int16)
            if len(audio_data.shape) > 1:
                audio_data = audio_data.squeeze()

        scipy.io.wavfile.write(str(output_path), sample_rate, audio_data)

        return {
            "path": str(output_path),
            "filename": filename,
            "text": text,
            "sample_rate": sample_rate,
            "time_seconds": elapsed,
        }

    def speech_to_text(self, audio_path: str) -> dict:
        """Transcribe audio to text."""
        if "speech_to_text" not in self._capabilities:
            raise RuntimeError("This model doesn't support speech-to-text")

        start = time.time()
        result = self._pipeline(audio_path)
        elapsed = round(time.time() - start, 1)

        return {
            "text": result["text"],
            "time_seconds": elapsed,
        }

    @property
    def capabilities(self) -> list[str]:
        return self._capabilities

    @property
    def metadata(self) -> dict:
        size_bytes = sum(
            f.stat().st_size for f in self.model_path.rglob("*") if f.is_file()
        )
        return {
            "path": str(self.model_path),
            "filename": self.model_path.name,
            "size_gb": round(size_bytes / (1024**3), 2),
            "type": "audio",
            "capabilities": self._capabilities,
        }
