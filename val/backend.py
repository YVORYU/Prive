"""Read-only native models for the independent paper-reference evaluator."""

import contextlib
import importlib
import time
from pathlib import Path
from urllib.parse import urlparse

import torch

from ._core.revision_backend import Backend, image_from_tensor

from .protocol import sha256


@contextlib.contextmanager
def read_only_clip_load(weights=None, allow_download=False):
    """Load verified official CLIP weights, optionally fetching a missing file.

    The official URL contains the exact weight SHA256. Verify that digest before
    passing an existing file path to the unmodified public loader.
    """
    import clip
    implementation = importlib.import_module("clip.clip")
    original = clip.load

    def local_load(name, *args, **kwargs):
        if name != "ViT-B/32":
            raise ValueError("The paper protocol requires CLIP ViT-B/32")
        url = implementation._MODELS[name]
        url_path = Path(urlparse(url).path)
        path = Path(weights) if weights else Path.home() / ".cache" / "clip" / url_path.name
        if not path.is_file():
            if not allow_download:
                raise FileNotFoundError("Missing local official CLIP weights: " + str(path))
            from ._core.downloads import download_missing
            download_missing(url, path, hash_prefix=url_path.parent.name)
        if sha256(path) != url_path.parent.name:
            raise ValueError("Official CLIP ViT-B/32 weight SHA256 mismatch: " + str(path))
        return original(str(path), *args, **kwargs)

    clip.load = local_load
    try:
        yield
    finally:
        clip.load = original


class NativeReceiver:
    def __init__(self, name, adapter):
        self.name, self.adapter = name, adapter
        if name == "trustmark" and (not adapter.use_ecc or adapter.capacity != 61):
            raise ValueError("The paper reference requires TrustMark Q / BCH_5 / 61 data bits")

    @torch.no_grad()
    def decode(self, image, message):
        if self.name != "trustmark":
            result = self.adapter.decode(image, message)
            result["publication_feasible"] = bool(
                result["perfect_decode"] and result["native_packet_perfect"])
            return result
        adapter = self.adapter
        truth, padded, packet = adapter.packet(message)
        native = adapter.to_native_tensor(image_from_tensor(image)).unsqueeze(0).to(adapter.device)
        logits = adapter.tm.decoder.decoder(native)
        if logits.shape != (1, 100) or not bool(torch.isfinite(logits).all()):
            raise RuntimeError("TrustMark must return finite Bx100 native logits")
        raw = logits > 0
        raw_string = "".join(str(int(bit)) for bit in raw[0].cpu())
        predicted = raw_string[:30]
        errors = sum(a != b for a, b in zip(truth, predicted))
        data_errors = sum(a != b for a, b in zip(padded, raw_string[:61]))
        packet_errors = sum(a != b for a, b in zip(packet, raw_string))
        decoded, detected, _ = adapter.tm.ecc.decode_bitstream(
            raw.cpu().numpy(), MODE="binary")[0]
        ecc_full = bool(detected and decoded[:61] == padded)
        return {
            "bit_acc": 1 - errors / 30, "bit_errors": errors, "perfect_decode": errors == 0,
            "predicted_message": predicted,
            "raw_native_data_bit_acc": 1 - data_errors / 61,
            "raw_native_data_perfect": data_errors == 0,
            "native_packet_bit_acc": 1 - packet_errors / 100,
            "native_packet_perfect": packet_errors == 0,
            "ecc_detected": bool(detected), "ecc_full_data_perfect": ecc_full,
            "ecc_information_perfect": bool(detected and decoded[:30] == truth),
            "ecc_information_bit_acc": sum(a == b for a, b in zip(truth, decoded[:30])) / 30,
            # Paper: all raw data bits AND native BCH recovery, not all 100
            # coded bits. Primary bit accuracy still measures only the 30 info bits.
            "publication_feasible": bool(data_errors == 0 and ecc_full),
        }

    @staticmethod
    def feasible(metrics):
        return bool(metrics["publication_feasible"])

    def description(self):
        native = self.adapter.description()
        # These keys describe a different joint/low-res optimizer. Do not
        # copy them into this experiment's model identity.
        native = {key: value for key, value in native.items()
                  if not key.startswith("pgd_") and key not in (
                      "decode_selection_gate", "message_anchor_scale_caveat")}
        return {
            "native_model": native,
            "information_bits": 30,
            "protocol": "paper Section 5.10 extended to this native system",
            "pgd": "full-resolution zero-initialized pixel delta; CLIP-only Adam",
            "pgd_budget_reference": "extra delta from the native direct image, NOT from cover",
            "selection": ("all 61 raw data bits incl. 31 fixed zeros, plus BCH_5 recovery"
                          if self.name == "trustmark" else
                          "all 32 native bits incl. two fixed zeros; official predicted-mask receiver"),
            "fallback": "native direct image; measure real decoding even if fallback fails",
            "rate_caveat": "equal independent information, not equal native packet size or ECC",
        }


class PaperBackend(Backend):
    def __init__(self, protocol, device, threads):
        with read_only_clip_load(protocol["paths"].get("clip_weights"), allow_download=True):
            super().__init__(protocol, device, threads)
        self.paper_receivers = {}

    def receiver(self, name):
        if name not in self.paper_receivers:
            self.paper_receivers[name] = NativeReceiver(name, self.ensure_baseline(name))
        return self.paper_receivers[name]

    def decode(self, image, message, system="privsteg"):
        if system in ("trustmark", "wam", "maskmark"):
            return self.receiver(system).decode(image, message)
        return super().decode(image, message, system)

    def release_baseline(self, name):
        self.paper_receivers.pop(name, None)
        super().release_baseline(name)

    def publish_probe(self, cover, message, spec):
        """Same frozen model, objective/selection; only explicit deployment knobs vary.

        The learned start is projected into each tested feasible field. This avoids
        selecting an original 0.08 direct residual in a nominal 0.04 experiment.
        It is a component intervention, NOT a separately trained single-head model.
        """
        import torch.nn.functional as F
        from .probe_backend import refinement_context
        r = spec["refine"]
        self.sync()
        started = time.perf_counter()
        with torch.no_grad():
            initial = self.vs.encoder(cover, message, phase=2, prv_noise_ratio=0.0)
            original_mask = self.vs.encoder._compute_texture_mask(cover)
            original_budget = self.vs.encoder.prv_budget
        self.sync()
        encoder_sec = time.perf_counter() - started
        with refinement_context(self.vs, r):
            with torch.no_grad():
                mask = self.vs.encoder._compute_texture_mask(cover)
                if spec["initialization"] == "zero":
                    privacy = torch.zeros_like(initial[3])
                elif r["steps"] == 0:
                    privacy = initial[3]
                else:
                    ratio = (initial[3] / (original_budget * original_mask + 1e-8)).clamp(-.95, .95)
                    field = F.adaptive_avg_pool2d(torch.atanh(ratio), (r["field_size"],) * 2)
                    up = F.interpolate(field, size=cover.shape[-2:], mode="bicubic", align_corners=False)
                    privacy = r["budget"] * torch.tanh(up) * mask
                image = (cover + initial[2] + privacy).clamp(-1, 1)
                seed_encoding = (image, initial[1], initial[2], privacy)
            self.sync()
            initialized = time.perf_counter()
            if r["steps"]:
                image, trace = self.vs.refine_encoded_image(
                    cover, message, steps=r["steps"], lr=r["lr"], w_privacy=r["w_privacy"],
                    w_message=r["w_message"], w_visual=r["w_visual"], margin_end=r["margin"],
                    prv_budget=r["budget"], chroma_projection=r["chroma_projection"],
                    w_de=r["w_de"], de_tau=r["de_tau"], log_interval=r["candidate_interval"],
                    refine_mode=r["mode"], min_steps=r["min_steps"], patience=r["patience"],
                    min_delta=r["min_delta"], initial_encoding=seed_encoding,
                    synchronized_timing=True)
            else:
                trace = {"optimizer_updates": 0, "attempted_steps": 0,
                         "total_time_sec": 0., "stop_reason": "direct_no_refinement"}
            self.sync()
            finished = time.perf_counter()
        trace["probe_initialization"] = spec["initialization"]
        trace["learned_start_projection"] = "inverse tanh, pool to tested grid, upsample, tested budget/mask"
        return image.detach(), trace, {
            "direct_encoder_sec": encoder_sec,
            "probe_initialization_sec": initialized - started - encoder_sec,
            "refinement_sec": trace["total_time_sec"],
            "total_publication_compute_sec": finished - started,
            "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(self.device)
            if self.device.type == "cuda" else None,
            "timing_scope": "frozen encoder, projected initialization, shared {} refinement; no PNG/ranking".format(r["mode"])}
