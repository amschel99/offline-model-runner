"""Image generation engine using diffusers."""

import time
import uuid
from pathlib import Path

import torch
from diffusers import (
    AutoPipelineForText2Image,
    AutoPipelineForImage2Image,
)

from config import (
    OUTPUTS_DIR,
    DEFAULT_IMAGE_STEPS,
    DEFAULT_IMAGE_WIDTH,
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_CFG,
)


class ImageEngine:
    """Load a diffusers model and generate images."""

    def __init__(self, model_path: str | Path, verbose: bool = False):
        self.model_path = Path(model_path)
        self.verbose = verbose

        if verbose:
            print(f"Loading image model: {self.model_path}")

        # Detect GPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Load the text-to-image pipeline
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            str(self.model_path),
            torch_dtype=dtype,
            local_files_only=True,
        )

        self.pipe.to(self.device)

        # Disable safety checker for research/testing
        if hasattr(self.pipe, 'safety_checker'):
            self.pipe.safety_checker = None
        if hasattr(self.pipe, 'feature_extractor'):
            self.pipe.feature_extractor = None

        # Optimizations
        try:
            if self.device == "cuda":
                self.pipe.enable_xformers_memory_efficient_attention()
            else:
                self.pipe.enable_attention_slicing()
        except Exception:
            try:
                self.pipe.enable_attention_slicing()
            except Exception:
                pass

        # Detect capabilities from pipeline
        self._capabilities = ["image_generation"]

        # Check if img2img is supported
        try:
            self._img2img_pipe = AutoPipelineForImage2Image.from_pipe(self.pipe)
            self._capabilities.append("image_to_image")
        except Exception:
            self._img2img_pipe = None

        if verbose:
            print(f"Image model loaded. Capabilities: {self._capabilities}")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int = DEFAULT_IMAGE_STEPS,
        width: int = DEFAULT_IMAGE_WIDTH,
        height: int = DEFAULT_IMAGE_HEIGHT,
        guidance_scale: float = DEFAULT_IMAGE_CFG,
        seed: int | None = None,
    ) -> dict:
        """Generate an image from a text prompt. Returns path and metadata."""
        if seed is not None:
            generator = torch.Generator(self.device).manual_seed(seed)
        else:
            seed = torch.randint(0, 2**32 - 1, (1,)).item()
            generator = torch.Generator(self.device).manual_seed(seed)

        start = time.time()

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance_scale=guidance_scale,
            generator=generator,
        )

        elapsed = round(time.time() - start, 1)
        image = result.images[0]

        # Save to outputs
        filename = f"{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
        output_path = OUTPUTS_DIR / filename
        image.save(str(output_path))

        return {
            "path": str(output_path),
            "filename": filename,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "steps": steps,
            "width": width,
            "height": height,
            "guidance_scale": guidance_scale,
            "seed": seed,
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
            "type": "image",
            "capabilities": self._capabilities,
        }
