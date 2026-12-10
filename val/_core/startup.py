"""Offline guard for local-only model loading."""

import contextlib
import os
import socket


@contextlib.contextmanager
def offline_network(enabled):
    if not enabled:
        yield
        return

    def deny(*args, **kwargs):
        raise RuntimeError("Offline mode forbids network access; a required local model is missing")

    original = socket.create_connection, socket.socket.connect, socket.socket.connect_ex
    keys = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")
    previous = {key: os.environ.get(key) for key in keys}
    socket.create_connection = socket.socket.connect = socket.socket.connect_ex = deny
    os.environ.update({key: "1" for key in keys})
    try:
        yield
    finally:
        socket.create_connection, socket.socket.connect, socket.socket.connect_ex = original
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
