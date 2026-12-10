"""Feature caching, paired statistics and channel disclosure for the local evaluator."""

import math
import os

import numpy as np

from .revision_utils import fingerprint, paired_test, read_json, sha256_file, write_json


def channel_configuration(protocol):
    from val.protocol import conditions
    common_resize = {"interpolation": "bilinear", "align_corners": False, "antialias": False,
                     "intermediate_size": "floor(image_size * ratio)", "restore_original_size": True}
    jpeg = lambda quality: {"operation": "real_jpeg", "quality": quality,
                            "subsampling": protocol["channels"]["jpeg_subsampling"],
                            "optimize": False, "progressive": False, "implementation": "Pillow"}
    resize = lambda ratio: {"operation": "resize", "ratio": ratio, **common_resize}
    training_jpeg = {"operation": "DCT truncation approximation", "block_size": 8,
                     "keep_yuv": [25, 9, 9], "standard_jpeg_quality": None,
                     "implementation": "noise_layers.jpeg_compression.JpegCompression",
                     "training_token": "jpeg"}
    operations = {
        "clean": [],
        "jpeg": [training_jpeg],
        "resize": [resize("uniform [0.8,1.2)")],
        "quant": [{"operation": "Fourier rounding", "terms": 10,
                   "mapping": "per-image dynamic min/max to [0,255] then back"}],
        "mixed": [{"operation": "random alternative", "choices": ["jpeg", "resize", "quant"],
                   "probabilities": [1/3, 1/3, 1/3]}],
        "jpeg50": [jpeg(50)], "jpeg75": [jpeg(75)], "jpeg90": [jpeg(90)],
        "resize08": [resize(.8)], "resize12": [resize(1.2)],
        "resize_dct": [resize(.8), training_jpeg],
        "resize_jpeg75": [resize(.8), jpeg(75)],
        "jpeg75_resize": [jpeg(75), resize(.8)],
    }
    return [{
        "channel": name, "trials_per_image": protocol["channels"]["random_samples"]
        if name in ("resize", "mixed") else 1,
        "requested_trials_per_image": protocol["channels"]["random_samples"]
        if name in ("jpeg", "resize", "quant", "mixed") else 1,
        "deterministic_repeat_equivalence": name in ("jpeg", "quant"),
        "ordered_operations": operations[name], "same_parameters_across_conditions": True,
        "conditions": [name for name, _ in conditions(protocol["settings"])],
        "backbones": protocol["backbones"], "input": "saved/reloaded PNG",
        "output": "same float tensor to all declared receiver pipelines",
        "seed_rule": "hash(channel_seed, image_id, channel, trial_index)",
        "image_size": protocol["model"]["image_size"],
    } for name in protocol["channels"]["names"]]


def cached_features(backend, protocol, output, run_id, name, label, paths):
    model = backend.ensure_backbone(name)
    identity = {"run_id": run_id, "backbone": model, "label": label,
                "inputs": [{"path": p.relative_to(output).as_posix(), "sha256": sha256_file(p)} for p in paths]}
    key = fingerprint(identity)
    path = output / "features" / "{}_{}_{}.npz".format(name, label, key[:20])
    metadata_path = path.with_suffix(".json")
    if path.exists() and metadata_path.exists():
        stored = read_json(metadata_path)
        if stored["identity"] != identity or stored["file_sha256"] != sha256_file(path):
            raise ValueError("Modified feature cache: " + str(path))
        with np.load(path, allow_pickle=False) as cache:
            features = cache["features"]
        print("Feature cache hit: {}/{}".format(name, label))
    else:
        print("Extracting {}/{}: {} images".format(name, label, len(paths)), flush=True)
        features = backend.features(name, paths, protocol["execution"]["feature_batch_size"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, features=features)
        os.replace(temporary, path)
        write_json(metadata_path, {"identity": identity, "file_sha256": sha256_file(path)})
    if features.ndim != 2 or len(features) != len(paths) or not np.isfinite(features).all():
        raise ValueError("Invalid cached features: " + str(path))
    return features


def annotate_retrieval_decoding(results):
    """Annotate decoding within each backbone; never combine backbone outcomes."""
    for data in results.values():
        for condition, rows in data["conditions"].items():
            for row in rows:
                row["evasion_and_perfect_decode"] = bool(row["evasion"] and row["perfect_decode"]) \
                    if condition != "cover" and row.get("perfect_decode") is not None else None


def similarity_target_summary(rows, protocol=None):
    """Saved cover similarities, never retrieval ranks."""
    refine = (protocol or {}).get("refine", {})
    clip_margin, dino_margin = refine.get("margin"), refine.get("dino_margin")
    tolerance = refine.get("early_stop_tolerance", .005)
    finite_number = lambda value: (not isinstance(value, bool) and isinstance(value, (int, float))
                                   and math.isfinite(value))
    available = (all(finite_number(value) and 0 < value < 1 for value in (clip_margin, dino_margin))
                 and finite_number(tolerance) and tolerance >= 0)
    result = {
        "available": available, "n_images": len(rows),
        "metric": "cosine similarity to the corresponding cover; NOT retrieval rank or evasion",
        "clip_target": 1 - clip_margin if available else None,
        "dino_target": 1 - dino_margin if available else None,
        "tolerance": tolerance if available else None,
        "metric_counts": {"clip": 0, "dino": 0},
        "denominator": "images with a finite saved similarity for the individual backbone",
        "decode": "perfect raw information-bit decoding; TrustMark ECC is reported separately",
    }
    if not available:
        result["unavailable_reason"] = "Locked protocol does not declare valid CLIP/DINO margins and tolerance"
    for policy, extra in (("strict", 0.), ("tolerant", tolerance if available else 0.)):
        vectors = {key: [] for key in result["metric_counts"]}
        if available:
            for row in rows:
                clip, dino = row.get("clip_sim"), row.get("dino_sim")
                clip_ok = dino_ok = None
                if finite_number(clip):
                    clip_ok = clip <= result["clip_target"] + extra
                    vectors["clip"].append(clip_ok)
                if finite_number(dino):
                    dino_ok = dino <= result["dino_target"] + extra
                    vectors["dino"].append(dino_ok)
        result[policy] = {key + "_rate": float(np.mean(values)) if values else None
                          for key, values in vectors.items()}
        if policy == "strict":
            result["metric_counts"] = {key: len(values) for key, values in vectors.items()}
    return result


def paired_image_metric(left, right, protocol, binary=False):
    keys = [key for key in left if key in right and left[key] is not None and right[key] is not None
            and math.isfinite(left[key]) and math.isfinite(right[key])]
    if not keys:
        return None
    result = paired_test([left[key] for key in keys], [right[key] for key in keys],
                         protocol["seeds"]["statistics"], protocol["statistics"]["bootstrap_samples"], binary=binary)
    result["image_ids"] = keys
    return result


class Tee:
    def __init__(self, terminal, logfile):
        self.terminal, self.logfile = terminal, logfile

    def write(self, text):
        self.terminal.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.logfile.flush()
