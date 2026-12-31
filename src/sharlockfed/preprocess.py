"""Pilot-exact image preprocessing for MedCLIP-ResNet50.

Matches the pilot (SharlockV2 notebooks + medclip 0.0.3 MedCLIPFeatureExtractor):
1. PIL open; if mode starts with "I", per-image min-max scale to uint8 0-255;
   else convert to grayscale "L".
2. Black square pad to max(width, height, 224), pasted centred.
3. Bicubic resize to 224x224; centre crop 224x224 (no-op after square resize).
4. Scale to [0, 1], normalize with ImageNet-style MedCLIP mean/std.
Returns a float32 tensor shaped (1, 224, 224); the encoder repeats to 3 channels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .config import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD


def read_image(path: Path | str) -> Image.Image:
    with Image.open(path) as image:
        if image.mode.startswith("I"):
            pixels = np.asarray(image, dtype=np.float32)
            low, high = pixels.min(), pixels.max()
            if high == low:
                raise ValueError(f"Constant image: {Path(path).name}")
            scaled = ((pixels - low) * (255.0 / (high - low))).clip(0, 255).astype("uint8")
            return Image.fromarray(scaled)
        return image.convert("L")


def pad_square(image: Image.Image, min_size: int = IMAGE_SIZE) -> Image.Image:
    x, y = image.size
    size = max(min_size, x, y)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(image, (int((size - x) / 2), int((size - y) / 2)))
    return canvas


def preprocess_image(path: Path | str) -> torch.Tensor:
    image = read_image(path)
    image = pad_square(image, IMAGE_SIZE)
    if image.size != (IMAGE_SIZE, IMAGE_SIZE):
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.BICUBIC)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (pixels - IMAGE_MEAN) / IMAGE_STD
    tensor = torch.from_numpy(pixels).unsqueeze(0).to(torch.float32)
    return tensor
