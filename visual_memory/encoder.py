"""Lazy CLIP loading: tests and database tools do not require PyTorch."""
import os
from pathlib import Path
from threading import RLock
import warnings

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
        requested = device or os.getenv("ANNIE_DEVICE", "auto")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Install a CUDA-enabled PyTorch build or select cpu.")
        self.lock = RLock()
        cache = Path(os.getenv("ANNIE_MODEL_CACHE", "data/model-cache"))
        cache.mkdir(parents=True, exist_ok=True)
        self.fallback_reason = None
        self._create = lambda device: open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=CLIP_WEIGHTS, device=device, cache_dir=str(cache),
            precision="fp16" if device.startswith("cuda") else "fp32")
        try:
            self.model, _, self.preprocess = self._create(self.device)
        except RuntimeError as error:
            if not self._gpu_error(error):
                raise
            self._fallback(error)
        self.model.eval()
        self.tokenize = open_clip.get_tokenizer(CLIP_MODEL)

    def image(self, image: Image.Image) -> np.ndarray:
        return self.images([image])[0]

    def images(self, images) -> np.ndarray:
        """One bounded batch for a frame and a few object crops."""
        with self.lock, self.torch.inference_mode():
            def encode():
                # Preprocessing produces fp32, while CUDA weights may be fp16.
                dtype = next(self.model.parameters()).dtype
                batch = self.torch.stack([self.preprocess(image) for image in images]).to(
                    device=self.device, dtype=dtype)
                return self.model.encode_image(batch)
            value = self._with_recovery(encode)
        return value.float().cpu().numpy()

    def text(self, text: str) -> np.ndarray:
        with self.lock, self.torch.inference_mode():
            # Token IDs must remain integer even when model weights are fp16.
            value = self._with_recovery(lambda: self.model.encode_text(self.tokenize([text]).to(self.device)))
        return value[0].float().cpu().numpy()

    def _gpu_error(self, error):
        return self.device.startswith("cuda") and any(word in str(error).lower() for word in (
            "cuda", "cublas", "cudnn", "out of memory", "same dtype", "same type", "input type"))

    def _fallback(self, error):
        self.fallback_reason = str(error)
        # Recreate fp32 weights instead of keeping a partially converted CUDA model.
        self.model = None
        try:
            self.torch.cuda.empty_cache()
        except RuntimeError:
            pass
        self.device = "cpu"
        self.model, _, self.preprocess = self._create("cpu")
        self.model.eval()
        warnings.warn(f"CLIP fell back to CPU after GPU failure: {error}", RuntimeWarning)

    def _with_recovery(self, function):
        try:
            return function()
        except RuntimeError as error:
            if not self._gpu_error(error):
                raise
            self._fallback(error)
            return function()
