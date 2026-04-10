"""Video engine - text-to-video generation using diffusers."""

import time
import uuid
from pathlib import Path

import torch

from config import OUTPUTS_DIR


class VideoEngine:
    """Load a diffusers video model and generate videos."""

    def __init__(self, model_path: str | Path, verbose: bool = False):
        self.model_path = Path(model_path)
        self.verbose = verbose
        self._capabilities = ["video_generation"]

        if verbose:
            print(f"Loading video model: {self.model_path}")

        from diffusers import DiffusionPipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.pipe = DiffusionPipeline.from_pretrained(
            str(self.model_path),
            torch_dtype=dtype,
            local_files_only=True,
        )
        self.pipe.to(self.device)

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

        if verbose:
            print(f"Video model loaded. Capabilities: {self._capabilities}")

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_frames: int = 16,
        steps: int = 25,
        width: int = 256,
        height: int = 256,
        guidance_scale: float = 7.5,
        seed: int | None = None,
    ) -> dict:
        """Generate a video from a text prompt. Returns path and metadata."""
        if seed is not None:
            generator = torch.Generator(self.device).manual_seed(seed)
        else:
            seed = torch.randint(0, 2**32 - 1, (1,)).item()
            generator = torch.Generator(self.device).manual_seed(seed)

        start = time.time()

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            num_frames=num_frames,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance_scale=guidance_scale,
            generator=generator,
        )

        elapsed = round(time.time() - start, 1)

        # Save as mp4
        filename = f"vid_{int(time.time())}_{uuid.uuid4().hex[:6]}.mp4"
        output_path = OUTPUTS_DIR / filename

        # Export frames to video
        frames = result.frames[0] if hasattr(result, 'frames') else result[0]
        self._save_video(frames, str(output_path), fps=8)

        return {
            "path": str(output_path),
            "filename": filename,
            "prompt": prompt,
            "num_frames": num_frames,
            "steps": steps,
            "width": width,
            "height": height,
            "seed": seed,
            "time_seconds": elapsed,
        }

    def _save_video(self, frames, path, fps=8):
        """Save frames as mp4 using imageio or PIL fallback."""
        try:
            # Try diffusers export utility
            from diffusers.utils import export_to_video
            export_to_video(frames, path, fps=fps)
        except ImportError:
            # Fallback: save as GIF
            from PIL import Image
            gif_path = path.replace(".mp4", ".gif")
            pil_frames = []
            for frame in frames:
                if not isinstance(frame, Image.Image):
                    import numpy as np
                    if isinstance(frame, np.ndarray):
                        frame = Image.fromarray(frame)
                    else:
                        frame = Image.fromarray(frame.numpy())
                pil_frames.append(frame)

            pil_frames[0].save(
                gif_path,
                save_all=True,
                append_images=pil_frames[1:],
                duration=int(1000 / fps),
                loop=0,
            )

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
            "type": "video",
            "capabilities": self._capabilities,
        }
