"""Paper settings and the user's explicit scale/channel amendments.

No model loading or downloads in protocol preparation.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

from .safety import ROOT, HOME, inside


SYSTEMS = ("privsteg", "trustmark", "wam", "maskmark")
SCHEMA = "val-reviewer-v10"
STAGES = ("encode", "trustmark", "wam", "maskmark", "retrieval", "channels", "ablations", "report")
BACKBONES = ("clip", "dino", "resnet50", "vit_b_16")
CHANNELS = ("clean", "jpeg", "resize", "quant", "mixed", "jpeg50", "jpeg75",
            "jpeg90", "resize08", "resize12", "resize_dct", "resize_jpeg75", "jpeg75_resize")
REVIEWER_CHANNELS = ("jpeg", "resize", "quant", "resize_dct")

# Explicit inference settings, not a saved training recipe or a provenance check.
MODEL_DEFAULTS = {
    "image_size": 256, "message_length": 30, "msg_budget": 0.04,
    "prv_budget": 0.08, "prv_lowres_size": 96,
    "texture_mask_strength": 3.0, "texture_mask_smooth_kernel": 5,
    "phase1_prv_noise_smooth_kernel": 7, "msg_clean_ratio_end": 0.5,
    "noise_config": "jpeg+resize(0.8,1.2)+quant",
}


def read_json(path):
    def reject(value):
        raise ValueError("Nonfinite JSON value: " + value)
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=reject)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def absolute(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def name_list(value):
    return [item.strip() for item in value.split(",") if item.strip()] if isinstance(value, str) else list(value)


def selected_stages(settings, value=None):
    requested = name_list(value if value is not None else settings["stages"])
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(STAGES):
        raise ValueError("Unknown/duplicate stages")
    # A reduced method selection remains explicit; irrelevant native stages are no-ops.
    return requested


def load_settings(config, overrides=None):
    settings = read_json(config)
    settings["model"] = {**MODEL_DEFAULTS, **settings.get("model", {})}
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        if "." in key:
            group, field = key.split(".", 1)
            settings[group][field] = value
        else:
            settings[key] = value
    if "channel_reference" in settings:
        raise ValueError("External channel configuration references are unsupported; use inline channel settings")
    # Legacy configuration paths are ignored: evaluation never opens these files.
    settings.pop("training_config", None)
    # There is one evaluation boundary. DINO follows CLIP, including overrides.
    settings["privsteg_refine"]["dino_margin"] = settings["privsteg_refine"]["margin"]
    if settings["information_bits"] != 30:
        raise ValueError("This protocol has exactly 30 independent information bits")
    if not settings["systems"] or len(set(settings["systems"])) != len(settings["systems"]):
        raise ValueError("Select nonempty, distinct systems")
    if set(settings["systems"]) - set(SYSTEMS):
        raise ValueError("Unsupported system")
    settings["backbones"] = name_list(settings["backbones"])
    if (not settings["backbones"] or len(set(settings["backbones"])) != len(settings["backbones"])
            or set(settings["backbones"]) - set(BACKBONES)):
        raise ValueError("Unknown/duplicate retrieval backbones")
    selected_stages(settings)
    if type(settings["bootstrap_samples"]) is not int or settings["bootstrap_samples"] < 1:
        raise ValueError("bootstrap_samples must be positive")
    for name in ("num_images", "num_queries", "batch_size", "torch_threads"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(name + " must be a positive integer")
    if settings["num_images"] < 2 or settings["num_queries"] > settings["num_images"]:
        raise ValueError("Need at least two gallery images and queries <= gallery size")
    for key in ("seed", "statistics_seed", "selection_seed", "message_seed", "refinement_seed"):
        if key in settings and (type(settings[key]) is not int or not 0 <= settings[key] < 2 ** 32):
            raise ValueError(key + " must be a nonnegative 32-bit integer")
    if type(settings["warmup"]) is not int or settings["warmup"] < 0:
        raise ValueError("warmup must be a nonnegative integer")
    for group in ("pgd", "privsteg_refine"):
        for key, value in settings[group].items():
            if key == "mode":
                if value != "clip":
                    raise ValueError("This evaluator uses CLIP-led refinement with weighted DINO auxiliary loss")
                continue
            if isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Invalid {}.{}".format(group, key))
        if type(settings[group]["steps"]) is not int or settings[group]["steps"] < 1:
            raise ValueError(group + ".steps must be a positive integer")
        if settings[group]["lr"] <= 0:
            raise ValueError(group + ".lr must be positive")
    if settings["pgd"]["cap"] <= 0 or settings["privsteg_refine"]["budget"] <= 0:
        raise ValueError("Perturbation budgets must be positive")
    if not -1 <= settings["pgd"]["target"] <= 1:
        raise ValueError("Invalid cosine target")
    if settings["privsteg_refine"]["candidate_interval"] < 1:
        raise ValueError("candidate_interval must be positive")
    settings["output_dir"] = str(inside(absolute(settings["output_dir"])))
    from .supplement_protocol import validate_suite
    validate_suite(settings)
    return settings


def channel_settings(settings):
    selected = settings.get("evaluation_channels", REVIEWER_CHANNELS)
    names = [x.strip() for x in selected.split(",")] if isinstance(selected, str) else list(selected)
    if not names or len(set(names)) != len(names) or set(names) - set(CHANNELS):
        raise ValueError("Unrecognized/duplicate channel names")
    samples = settings["channel_samples"]
    if type(samples) is not int or samples < 1:
        raise ValueError("channel_samples must be a positive integer")
    seed = settings["channel_seed"]
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("channel_seed must be a nonnegative 32-bit integer")
    subsampling = settings["jpeg_subsampling"]
    if type(subsampling) is not int or subsampling not in (0, 1, 2):
        raise ValueError("jpeg_subsampling must be 0, 1 or 2")
    return {
        "names": names, "random_samples": samples,
        "jpeg_subsampling": subsampling,
        "seed": seed,
        "configuration": "inline evaluator settings",
        "scope": "reviewer R3.6: training-token jpeg noise, resize(0.8,1.2), Fourier quantization separately; resize then DCT composition; no real JPEG by default",
        "implementation": "val._core.revision_backend.Backend.channel_parameters/apply_channel",
        "sampling": "resize: random_samples; every other selected reviewer condition: once",
        "deterministic_repetitions": "jpeg/quant are deterministic: one computation is equivalent to repeating the identical transform eight times",
        "historical_comparison": "per-channel estimates; NOT the paper's random-one-of-three eight-trial mixture mean",
    }


def conditions(settings):
    result = [("cover", "cover")]
    for system in settings["systems"]:
        variants = ("direct", "refined") if system == "privsteg" else (
            "direct", "pgd_matched", "pgd_free")
        result.extend((system + "_" + variant, system) for variant in variants)
    return result


def trials_per_image(channels):
    return sum(channels["random_samples"] if name in ("resize", "mixed") else 1
               for name in channels["names"])


def prepare_manifest(settings):
    """Directory-only selection, deterministic messages and gallery duplicate checks."""
    from ._core.revision_utils import prepare_images
    folder = absolute(settings["cover_dir"])
    rows = prepare_images(folder, settings["num_images"], settings.get("selection_seed", settings["seed"]),
                          settings.get("message_seed", settings["seed"]), 30)
    return [dict(row, index=i, query=i < settings["num_queries"]) for i, row in enumerate(rows)]


def build_protocol(settings, manifest):
    settings = copy.deepcopy(settings)
    settings["privsteg_refine"]["dino_margin"] = settings["privsteg_refine"]["margin"]
    model = copy.deepcopy(settings["model"])
    channels = channel_settings(settings)
    paths = {key: str(absolute(settings[key])) for key in (
        "checkpoint", "dino_weights", "cover_dir")}
    hashes = {key: sha256(paths[key]) for key in ("checkpoint", "dino_weights")}
    if settings.get("clip_weights"):
        paths["clip_weights"] = str(absolute(settings["clip_weights"]))
        hashes["clip_weights"] = sha256(paths["clip_weights"])
    paths["backbone_weights_dir"] = (str(absolute(settings["backbone_weights_dir"]))
                                    if settings.get("backbone_weights_dir") else None)
    r = copy.deepcopy(settings["privsteg_refine"])
    r.update(field_size=model["prv_lowres_size"], mask_floor=0.15,
             mask_smoothing_kernel=model["texture_mask_smooth_kernel"],
             clean_message_ratio=model["msg_clean_ratio_end"],
             early_stop_tolerance=0.005, decode_gate_enabled=True,
             redirect_enabled=False)
    locked_settings = copy.deepcopy(settings)
    locked_settings.pop("stages", None)  # Stage subsets can resume the same scientific protocol.
    code = {}
    for folder in (HOME, ROOT / "models", ROOT / "losses",
                   ROOT / "noise_layers"):
        for path in sorted(folder.rglob("*.py")):
            relative = path.relative_to(ROOT)
            if ("revision_baselines" in relative.parts or "__pycache__" in relative.parts
                    or (folder == HOME and path.relative_to(HOME).parts[0] in ("cache", "runs"))):
                continue
            code[relative.as_posix()] = sha256(path)
    for name in ("config.py", "noise_argparser.py"):
        code[name] = sha256(ROOT / name)
    paper = ROOT / "spic_submission" / "privsteg_spic_2col.pdf"
    protocol = {
        "schema": SCHEMA, "settings": locked_settings, "paths": paths,
        "file_sha256": hashes, "model": model,
        "seeds": {"selection": settings.get("selection_seed", settings["seed"]),
                  "messages": settings.get("message_seed", settings["seed"]),
                  "refinement": settings.get("refinement_seed", settings["seed"]),
                  "channels": channels["seed"], "statistics": settings["statistics_seed"]},
        "refine": r, "channels": channels, "manifest": manifest, "code_sha256": code,
        "images": manifest, "query_ids": [row["image_id"] for row in manifest if row["query"]],
        "num_gallery": len(manifest), "num_queries": settings["num_queries"],
        "backbones": settings["backbones"],
        "execution": {"feature_batch_size": settings["batch_size"], "warmup": settings["warmup"],
                      "torch_threads": settings["torch_threads"]},
        "statistics": {"bootstrap_samples": settings["bootstrap_samples"],
                       "bootstrap_unit": "image including all trials",
                       "scope": "fixed gallery/checkpoint; secondary tests unadjusted; not training-seed uncertainty"},
        "success_definition": {"evasion": "cover rank>1, evaluated independently for each backbone",
                               "decoding": "all images/trials; failed decoding never filters retrieval"},
        "paper": {"path": str(paper), "sha256": sha256(paper) if paper.is_file() else None,
                  "sections": ["4.3", "5.1", "5.10", "Table 5"],
                  "amendments": ["30 independent information bits",
                                 "1000 gallery images / 1000 queries by default",
                                  "paper-style CLIP-led refinement and perfect-clean-decode gates; DINO margin aligned to CLIP by revision",
                                  "per-backbone retrieval outcomes only",
                                  "30 independent information bits for native SOTA; external paper CLIP-only PGD",
                                  "per-channel estimates: eight random resize trials, deterministic jpeg/quant computed once; one resize-DCT composition"],
                  "not_exact_historical_reproduction": True},
    }
    for system, variant in (("trustmark", "Q"), ("wam", "coco"), ("maskmark", "D_32bits")):
        protocol[system] = {
            "enabled": system in settings["systems"], "variant": variant, "model": variant,
            "use_ecc": system == "trustmark",
            "pgd_steps": settings["pgd"]["steps"], "pgd_lr": settings["pgd"]["lr"],
            "pgd_budget": settings["pgd"]["cap"],
        }
        if system != "trustmark":
            protocol[system]["assets_dir"] = str(absolute(settings[system + "_assets_dir"]))
    from .supplement_protocol import prepare_suite
    protocol["reviewer_suite"] = prepare_suite(settings, r)
    return protocol
