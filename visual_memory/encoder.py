"""Lazy CLIP loading: tests and database tools do not require PyTorch."""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import CLIP_MODEL, CLIP_WEIGHTS, EMBEDDING_ID


def load_image(source):
    """Apply phone-camera orientation and bound image dimensions."""
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1600, 1600))
        return image.copy()


class ClipEncoder:
    model_id = EMBEDDING_ID

    def __init__(self, device=None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        cache = Path(os.getenv("ANNIE_MODEL_CACHE", "data/model-cache"))
        cache.mkdir(parents=True, exist_ok=True)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_WEIGHTS, device=self.device,
            cache_dir=str(cache),
        )
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer(CLIP_MODEL)

    def image(self, image: Image.Image) -> np.ndarray:
        with self.torch.inference_mode():
            value = self.model.encode_image(
                self.preprocess(image).unsqueeze(0).to(self.device)
            )
        return value[0].float().cpu().numpy()

    def text(self, text: str) -> np.ndarray:
        with self.torch.inference_mode():
            value = self.model.encode_text(self.tokenize([text]).to(self.device))
        return value[0].float().cpu().numpy()
