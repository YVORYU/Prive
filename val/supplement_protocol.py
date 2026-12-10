"""Frozen, validation-only reviewer experiments; no training or source inference."""

import copy
import math
from .protocol import absolute


def validate_suite(settings):
    s = settings.get("reviewer_suite", {"enabled": False})
    if type(s.get("enabled")) is not bool:
        raise ValueError("reviewer_suite.enabled must be boolean")
    if not s["enabled"]:
        return
    for key in ("num_gallery", "num_queries"):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError("reviewer_suite." + key + " must be a positive integer")
    if s["num_gallery"] < 2 or s["num_queries"] > s["num_gallery"]:
        raise ValueError("Invalid validation gallery/query size")
    if s["backbones"] != ["clip", "dino"]:
        raise ValueError("Reviewer ablations use exactly CLIP and DINO, without transfer/channel repetition")
    if not set(s["backbones"]).issubset(settings["backbones"]):
        raise ValueError("Reviewer suite requires CLIP and DINO in the main protocol")
    if "privsteg" not in settings["systems"] or settings["privsteg_refine"]["mode"] != "clip":
        raise ValueError("Reviewer suite uses PrivSteg paper CLIP-led refinement, not joint optimization")
    if (not s["step_limits"] or len(set(s["step_limits"])) != len(s["step_limits"])
            or any(type(x) is not int or x < 1 for x in s["step_limits"])):
        raise ValueError("step_limits must contain distinct positive integers")
    if set(s["sensitivity"]) != {"budget", "margin", "field_size", "de_tau", "mask_floor"}:
        raise ValueError("Unknown/missing deployment sensitivity parameter")
    for key, values in s["sensitivity"].items():
        if len(values) < 3 or len(set(values)) != len(values):
            raise ValueError(key + ": at least three distinct prespecified values required")
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Invalid sensitivity value: " + key)
            if key == "field_size":
                valid = type(value) is int and 1 <= value <= 256
            elif key == "mask_floor":
                valid = 0 <= value < 1
            elif key == "margin":
                valid = 0 < value < 1
            else:
                valid = value > 0
            if not valid:
                raise ValueError("Out-of-range sensitivity value: " + key)


def prepare_suite(settings, refinement):
    s = copy.deepcopy(settings.get("reviewer_suite", {"enabled": False}))
    if not s["enabled"]:
        return s
    roots = {"val": absolute(s["validation_dir"]), "test": absolute(settings["cover_dir"])}
    # Never silently use the final test directory for sensitivity experiments.
    for left, a in roots.items():
        for right, b in roots.items():
            if left < right and (a == b or a in b.parents or b in a.parents):
                raise ValueError("Validation/test directories must be disjoint, non-nested paths")
    s["roots"] = {key: str(value) for key, value in roots.items()}
    from ._core.revision_utils import prepare_images
    s["validation_gallery"] = prepare_images(
        roots["val"], s["num_gallery"], settings.get("selection_seed", settings["seed"]),
        settings.get("message_seed", settings["seed"]), 30)
    s["steps"] = s.get("steps", refinement["steps"])
    if type(s["steps"]) is not int or s["steps"] < 1:
        raise ValueError("Reviewer refinement steps must be positive")
    s["variants"] = variants(refinement, s)
    s["scope"] = ("Fixed-checkpoint component interventions and deployment sensitivity; "
                  "NOT independently trained single-residual/no-distillation ablations")
    return s


def variants(refinement, suite):
    base = copy.deepcopy(refinement)
    base["dino_margin"] = base["margin"]
    base["steps"] = suite["steps"]
    result = []
    seen = set()

    def add(name, initial, changes=None):
        options = {**base, **(changes or {})}
        identity = (initial, tuple(sorted(options.items())))
        if identity not in seen:
            seen.add(identity)
            result.append({"name": name, "initialization": initial, "refine": options})

    add("message_only", "zero", {"steps": 0})
    add("learned_direct", "learned", {"steps": 0})
    add("learned_refined", "learned")
    add("zero_refined", "zero")
    for key, values in suite["sensitivity"].items():
        for value in values:
            changes = {key: value}
            if key == "margin":
                changes["dino_margin"] = value
            add("{}_{}".format(key, str(value).replace(".", "p")), "learned", changes)
    for limit in suite["step_limits"]:
        for initial in ("learned", "zero"):
            add("{}_steps_{}".format(initial, min(limit, suite["steps"])),
                initial, {"steps": min(limit, suite["steps"])})
    return result
