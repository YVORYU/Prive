"""Scoped deployment controls. Never change stored weights or training files."""

from contextlib import contextmanager


@contextmanager
def refinement_context(vs, r):
    cfg = vs.cfg
    old = {key: getattr(cfg, key) for key in
           ("prv_lowres_size", "dino_escape_margin_end", "dino_weight")}
    encoder = vs.encoder
    sentinel = object()
    instance_method = encoder.__dict__.get("_compute_texture_mask", sentinel)
    original = encoder._compute_texture_mask

    def mask(cover):
        # Match the model's quantile normalization exactly; replace only its floor.
        native = original(cover)
        if r["mask_floor"] == .15:
            return native
        normalized = ((native - .15) / .85).clamp(0, 1)
        return r["mask_floor"] + (1 - r["mask_floor"]) * normalized

    try:
        cfg.prv_lowres_size = r["field_size"]
        cfg.dino_escape_margin_end = r["margin"]
        cfg.dino_weight = r["dino_weight"]
        encoder._compute_texture_mask = mask
        yield
    finally:
        for key, value in old.items():
            setattr(cfg, key, value)
        if instance_method is sentinel:
            delattr(encoder, "_compute_texture_mask")
        else:
            encoder._compute_texture_mask = instance_method
