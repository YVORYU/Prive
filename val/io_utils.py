"""Atomic evaluation JSON writes with bounded Windows sharing-violation retries."""

import json
import os
import time
import uuid
from pathlib import Path

from .safety import inside


def write_json(path, value):
    path = inside(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        for attempt in range(8):
            try:
                os.replace(temporary, path)
                return
            except PermissionError as error:
                # Indexers/viewers can briefly hold a Windows destination open.
                # Do not suppress permissions errors on other platforms, and
                # never accept a partial write or retry indefinitely.
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                    raise
                time.sleep(min(0.01 * 2 ** attempt, 0.1))
    finally:
        if temporary.exists():
            temporary.unlink()
