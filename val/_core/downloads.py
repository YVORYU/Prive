"""Fetch missing official evaluation weights without using random substitutes."""

import os
from pathlib import Path
import uuid


DINO_URL = ("https://dl.fbaipublicfiles.com/dinov2/"
            "dinov2_vits14/dinov2_vits14_pretrain.pth")


def download_missing(url, destination, hash_prefix=None):
    destination = Path(destination)
    if destination.is_file():
        return destination
    import torch
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part-" + uuid.uuid4().hex)
    print("Downloading official weights: {} -> {}".format(url, destination), flush=True)
    try:
        torch.hub.download_url_to_file(url, str(temporary), hash_prefix=hash_prefix)
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("Empty weight download: " + url)
        if not destination.exists():
            os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def ensure_dino_weights(path):
    return download_missing(DINO_URL, path)
