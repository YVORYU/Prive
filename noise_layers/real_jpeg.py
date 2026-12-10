"""Pillow JPEG forward with an explicitly approximate straight-through backward.

No differentiable JPEG implementation is claimed here: encoding/decoding runs on
CPU using Pillow, including coefficient quantization and chroma subsampling.
Only the backward uses an identity surrogate. This entails CPU transfers and is
slower than the historical DCT truncation layer.
"""

import io

import numpy as np
import torch
from PIL import Image
from torch import nn


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, received):
        return received

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def straight_through(source, received):
    """Keep the exact received forward values, use identity input gradients."""
    return _StraightThrough.apply(source, received)


class UInt8RoundTrip(nn.Module):
    """Publication PNG pixel round trip, without writing a file."""

    def forward(self, encoded_and_cover):
        image, cover = encoded_and_cover
        source = image.clamp(-1, 1)
        # Float32 matches publication preprocessing even under mixed precision.
        received = ((source.detach().float() + 1) / 2 * 255).round()
        received = (received / 255 * 2 - 1).to(image.dtype)
        return straight_through(source, received), cover


class RealJpeg(nn.Module):
    def __init__(self, quality_min=75, quality_max=None, subsampling=2):
        super().__init__()
        quality_max = quality_min if quality_max is None else quality_max
        if (not isinstance(quality_min, int) or not isinstance(quality_max, int)
                or not 1 <= quality_min <= quality_max <= 100):
            raise ValueError('JPEG qualities must be integers with 1 <= min <= max <= 100')
        if subsampling not in (0, 1, 2):
            raise ValueError('JPEG subsampling must be 0 (4:4:4), 1 (4:2:2) or 2 (4:2:0)')
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.subsampling = subsampling

    def forward(self, encoded_and_cover):
        image, cover = encoded_and_cover
        if image.ndim != 4 or image.shape[1] != 3 or image.shape[0] == 0:
            raise ValueError('RealJpeg expects a nonempty Bx3xHxW RGB tensor')
        if not image.is_floating_point() or not bool(torch.isfinite(image).all()):
            raise ValueError('RealJpeg expects finite floating-point pixels in [-1,1]')
        source = image.clamp(-1, 1)
        pixels = ((source.detach().float() + 1) / 2 * 255).round().to(torch.uint8)
        pixels = pixels.permute(0, 2, 3, 1).cpu().numpy()
        received = []
        for sample in pixels:
            quality = (self.quality_min if self.quality_min == self.quality_max else
                       int(np.random.randint(self.quality_min, self.quality_max + 1)))
            with io.BytesIO() as stream:
                Image.fromarray(sample).save(
                    stream, format='JPEG', quality=quality,
                    subsampling=self.subsampling, optimize=False, progressive=False)
                stream.seek(0)
                with Image.open(stream) as decoded:
                    array = np.array(decoded.convert('RGB'), copy=True)
            received.append(torch.from_numpy(array).permute(2, 0, 1))
        received = torch.stack(received).to(device=image.device, dtype=torch.float32)
        received = (received / 255 * 2 - 1).to(image.dtype)
        return straight_through(source, received), cover

    def extra_repr(self):
        return 'quality=({}, {}), subsampling={}, backward=identity_STE'.format(
            self.quality_min, self.quality_max, self.subsampling)
