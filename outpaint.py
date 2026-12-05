"""Local outpainting with SDXL Inpainting, so SHARP sees a wider field of view.

The photo is centred on a larger canvas, SDXL paints the border, and the
original pixels are composited back untouched. Keeping the focal length fixed
means the wide image is just the same camera with a bigger sensor, so SHARP's
geometry for the original region stays consistent.
"""

from __future__ import annotations

import logging
import threading

import numpy as np
from PIL import Image, ImageFilter

LOGGER = logging.getLogger("outpaint")

MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
GEN_PIXELS = 1024 * 1024
PROMPT = (
    "a seamless continuation of the same photograph, same place, same lighting and colors, "
    "photorealistic, natural landscape detail, sharp focus"
)
NEGATIVE = (
    "frame, border, vignette, text, watermark, signature, people, person, face, duplicate, "
    "collage, split screen, blurry, cartoon, painting, distorted"
)


class Outpainter:
    def __init__(self) -> None:
        self._pipe = None
        self._lock = threading.Lock()

    def _load(self):
        import torch
        from diffusers import AutoPipelineForInpainting

        device = "mps" if torch.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device != "cpu" else torch.float32
        LOGGER.info("Loading SDXL inpainting on %s ...", device)
        pipe = AutoPipelineForInpainting.from_pretrained(MODEL_ID, torch_dtype=dtype, variant="fp16")
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        return pipe

    def outpaint(
        self,
        image: np.ndarray,
        expand: float = 1.5,
        steps: int = 30,
        seed: int = 0,
    ) -> tuple[np.ndarray, dict]:
        """Return the widened image and the original's rectangle inside it."""
        import torch

        h, w = image.shape[:2]
        W, H = int(round(w * expand / 2) * 2), int(round(h * expand / 2) * 2)
        x0, y0 = (W - w) // 2, (H - h) // 2
        src = Image.fromarray(image)

        padded = np.pad(image, ((y0, H - h - y0), (x0, W - w - x0), (0, 0)), mode="edge")
        init = Image.fromarray(padded)
        init.paste(src, (x0, y0))

        # Generate at ~1 MP with dimensions SDXL likes (multiples of 64).
        scale = (GEN_PIXELS / (W * H)) ** 0.5
        gw, gh = max(64, round(W * scale / 64) * 64), max(64, round(H * scale / 64) * 64)
        overlap = max(8, int(min(gw, gh) * 0.012))
        mask = Image.new("L", (gw, gh), 255)
        mx0, my0 = round(x0 * gw / W), round(y0 * gh / H)
        mx1, my1 = round((x0 + w) * gw / W), round((y0 + h) * gh / H)
        mask.paste(0, (mx0 + overlap, my0 + overlap, mx1 - overlap, my1 - overlap))

        with self._lock:
            pipe = self._pipe or self._load()
            generator = torch.Generator(device="cpu").manual_seed(seed)
            result = pipe(
                prompt=PROMPT,
                negative_prompt=NEGATIVE,
                image=init.resize((gw, gh), Image.LANCZOS),
                mask_image=mask,
                width=gw,
                height=gh,
                # Below 1.0 the blurred seed leaks through and SDXL paints more blur.
                strength=1.0,
                guidance_scale=7.0,
                num_inference_steps=steps,
                generator=generator,
            ).images[0]

        wide = result.resize((W, H), Image.LANCZOS)
        # Paste the untouched original back with a feathered edge to hide the seam.
        feather = max(4, int(min(w, h) * 0.02))
        alpha = Image.new("L", (w, h), 0)
        alpha.paste(255, (feather, feather, w - feather, h - feather))
        alpha = alpha.filter(ImageFilter.GaussianBlur(feather / 2))
        wide.paste(src, (x0, y0), alpha)
        return np.asarray(wide), {"x": x0, "y": y0, "w": w, "h": h}
