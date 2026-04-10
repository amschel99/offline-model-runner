"""Inference engine wrapping llama-cpp-python."""

from pathlib import Path
from llama_cpp import Llama

from config import (
    MODELS_DIR,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_THREADS,
    DEFAULT_GPU_LAYERS,
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_TOKENS,
)


class InferenceEngine:
    """Load a GGUF model and run inference."""

    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = DEFAULT_CONTEXT_LENGTH,
        n_threads: int = DEFAULT_THREADS,
        n_gpu_layers: int = DEFAULT_GPU_LAYERS,
        verbose: bool = False,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            # Try resolving from models directory
            candidate = MODELS_DIR / self.model_path
            if candidate.exists():
                self.model_path = candidate
            else:
                raise FileNotFoundError(f"Model not found: {model_path}")

        self.llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
        )

    def complete(
        self,
        prompt: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        stop: list[str] | None = None,
        stream: bool = False,
    ):
        """Raw text completion."""
        return self.llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop or [],
            stream=stream,
        )

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        stream: bool = False,
    ):
        """Chat completion with messages format.

        messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
        """
        return self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=stream,
        )

    def chat_stream(
        self,
        messages: list[dict],
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ):
        """Streaming chat - yields content chunks."""
        for chunk in self.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        ):
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                yield delta["content"]

    @property
    def metadata(self) -> dict:
        """Return model metadata."""
        return {
            "path": str(self.model_path),
            "filename": self.model_path.name,
            "size_gb": round(self.model_path.stat().st_size / (1024**3), 2),
        }
