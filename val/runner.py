"""Independent full-stage evaluation, with paper PGD for native SOTA publication."""

import copy
from pathlib import Path

import numpy as np
import torch

from ._core.metrics import annotate_retrieval_decoding, cached_features
from ._core.revision_backend import save_png
from ._core.revision_utils import fingerprint, lock_json, rank_features, stable_seed

from .pgd import external_pgd
from .io_utils import write_json
from .protocol import SCHEMA, STAGES, absolute, conditions, selected_stages
from .runner_io import (channel_path, load_channel, load_record, load_retrieval,
                        retrieval_path)


def query_entries(protocol):
    return [entry for entry in protocol["manifest"] if entry["query"]]


def record_path(output, condition, entry):
    return Path(output) / "records" / condition / (entry["image_id"] + ".json")


def save_publication(backend, image, cover, message, system, condition, entry,
                     output, protocol_id, trace=None, timing=None, direct=None):
    target = Path(output) / "images" / condition / (entry["image_id"] + ".png")
    if not bool(torch.isfinite(image).all()):
        raise RuntimeError("Nonfinite image cannot be published")
    tensor_metrics = backend.measure(image, cover, message, system)
    digest = save_png(image, target)
    published = backend.tensor(target)
    metrics = backend.measure(published, cover, message, system)
    record = {
        "protocol_id": protocol_id, "condition": condition, "system": system,
        "image_id": entry["image_id"], "index": entry["index"], "message": entry["message"],
        "relative_path": entry["relative_path"],
        "png": target.relative_to(output).as_posix(), "png_sha256": digest,
        "tensor_metrics": tensor_metrics, "metrics": metrics,
        "trace": trace or {}, "timing": timing or {},
    }
    if direct is not None:
        record["additional_linf_tensor_minus1_1"] = float((image - direct).abs().max())
        record["additional_linf_png_vs_float_direct"] = float((published - direct).abs().max())
    write_json(record_path(output, condition, entry), record)
    return record


def prepare_covers(backend, protocol, output, run_id):
    paths = []
    for entry in protocol["manifest"]:
        record = load_record(output, "cover", entry, run_id)
        if record is None:
            source = Path(protocol["paths"]["cover_dir"]) / entry["relative_path"]
            image = backend.tensor(source)
            record = save_publication(backend, image, image, backend.message(entry["message"]),
                                      "cover", "cover", entry, output, run_id)
        paths.append(Path(output) / record["png"])
    return paths


def require_publications(protocol, output, run_id):
    result = {}
    for condition, _ in conditions(protocol["settings"]):
        rows = []
        for entry in query_entries(protocol):
            row = load_record(output, condition, entry, run_id)
            if row is None:
                raise ValueError("Missing publication {}/{}; run its publication stage first".format(
                    condition, entry["image_id"]))
            rows.append(row)
        result[condition] = rows
    return result


def publication_stage(stage, backend, protocol, output, run_id):
    prepare_covers(backend, protocol, output, run_id)
    system = "privsteg" if stage == "encode" else stage
    if system not in protocol["settings"]["systems"]:
        return
    names = [name for name, owner in conditions(protocol["settings"]) if owner == system]
    pending = [(entry, [name for name in names
                        if load_record(output, name, entry, run_id) is None])
               for entry in query_entries(protocol)]
    pending = [(entry, missing) for entry, missing in pending if missing]
    if not pending:
        if system != "privsteg" and not (Path(output) / (system + "_model.json")).exists():
            raise ValueError("Completed native publications lack model identity: " + system)
        return
    receiver = None
    try:
        if system != "privsteg":
            receiver = backend.receiver(system)
            lock_json(Path(output) / (system + "_model.json"), receiver.description())
        warmup(backend, system, protocol["execution"]["warmup"])
        for index, (entry, missing) in enumerate(pending, 1):
            write_json(Path(output) / "active_item.json", {
                "stage": stage, "image_id": entry["image_id"], "conditions": missing})
            cover_record = load_record(output, "cover", entry, run_id)
            cover = backend.tensor(Path(output) / cover_record["png"])
            message = backend.message(entry["message"])
            backend.seed(stable_seed(protocol["seeds"]["refinement"], entry["image_id"]))
            if backend.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(backend.device)
            if system == "privsteg":
                direct, refined, trace, timing = backend.publish(cover, message, entry["image_id"])
                publications = {
                    "privsteg_direct": (direct, {}, {"direct_encoder_sec": timing["direct_encoder_sec"]}, None),
                    "privsteg_refined": (refined, trace, timing, direct),
                }
            else:
                with torch.no_grad():
                    direct, timing = receiver.adapter.encode(cover, message)
                publications = {system + "_direct": (direct, {}, timing, None)}
                for variant in ("pgd_matched", "pgd_free"):
                    name = system + "_" + variant
                    if name not in missing:
                        continue
                    backend.seed(stable_seed(protocol["seeds"]["refinement"], entry["image_id"]))
                    options = copy.deepcopy(protocol["settings"]["pgd"])
                    if variant == "pgd_free":
                        options["cap"] = None
                    image, trace = external_pgd(
                        backend.vs.content_recognizer,
                        lambda value: receiver.decode(value, message), receiver.feasible,
                        direct, cover, options, sync=backend.sync)
                    pipeline = timing.get("native_encode_pipeline_sec", timing["direct_encoder_sec"])
                    publications[name] = (image, trace, {
                        **timing, "pgd_sec": trace["total_time_sec"],
                        "total_publication_compute_sec": pipeline + trace["total_time_sec"]}, direct)
            for name in missing:
                image, trace, timing, direct = publications[name]
                timing = {**timing, "peak_allocated_cuda_bytes":
                          torch.cuda.max_memory_allocated(backend.device) if backend.device.type == "cuda" else None,
                          "cuda_peak_scope": "image/system direct plus selected optimization conditions"}
                record = save_publication(backend, image, cover, message, system, name, entry,
                                          output, run_id, trace, timing, direct)
                print("[{}/{}] {}: CLIP={:.4f}, bit_acc={}".format(
                    index, len(pending), name, record["metrics"]["clip_sim"],
                    record["metrics"]["bit_acc"]), flush=True)
    finally:
        if receiver is not None:
            backend.release_baseline(system)


def galleries(backend, protocol, output, run_id):
    paths = prepare_covers(backend, protocol, output, run_id)
    result = {}
    checks = {}
    for name in protocol["backbones"]:
        write_json(Path(output) / "active_item.json", {"stage": "gallery", "backbone": name})
        gallery = cached_features(backend, protocol, Path(output), run_id, name, "gallery", paths)
        sanity = rank_features(gallery, gallery, list(range(len(gallery))))
        if any(row["rank"] != 1 for row in sanity):
            raise RuntimeError(name + " cover self-query top-1 must be 100%")
        checks[name] = {"top1_hit_rate": 1.0, "n_queries": len(gallery),
                        "gallery_size": len(gallery), "backbone": backend.model_info[name]}
        result[name] = gallery
    lock_json(Path(output) / "self_check.json", {"run_id": run_id, "backbones": checks})
    return result


def retrieval_stage(backend, protocol, output, run_id):
    publications = require_publications(protocol, output, run_id)
    names = [name for name, _ in conditions(protocol["settings"])]
    fixed = galleries(backend, protocol, output, run_id)
    results = {}
    for backbone in protocol["backbones"]:
        saved = load_retrieval(output, protocol, backbone, run_id, names)
        if saved is not None:
            results[backbone] = saved
            continue
        result = {"run_id": run_id, "backbone": backend.model_info[backbone],
                  "query_ids": protocol["query_ids"], "self_check_top1": 1.0, "conditions": {}}
        for name in names:
            rows = publications[name]
            paths = [Path(output) / row["png"] for row in rows]
            feature = cached_features(backend, protocol, Path(output), run_id, backbone, name, paths)
            ranked = rank_features(feature, fixed[backbone], [entry["index"] for entry in query_entries(protocol)])
            for row, publication in zip(ranked, rows):
                row.update(image_id=publication["image_id"], png_sha256=publication["png_sha256"],
                           perfect_decode=publication["metrics"]["perfect_decode"])
            result["conditions"][name] = ranked
        results[backbone] = result
    annotate_retrieval_decoding(results)
    for name, result in results.items():
        write_json(retrieval_path(output, name), result)


def channels_stage(backend, protocol, output, run_id):
    publications = require_publications(protocol, output, run_id)
    fixed = galleries(backend, protocol, output, run_id)
    fixed = {name: value.astype(np.float64) / np.linalg.norm(value.astype(np.float64), axis=1, keepdims=True)
             for name, value in fixed.items()}
    entries = query_entries(protocol)
    for system in ["cover"] + protocol["settings"]["systems"]:
        receiver = None
        try:
            for condition, owner in conditions(protocol["settings"]):
                if owner != system:
                    continue
                for entry, publication in zip(entries, publications[condition]):
                    pending = [name for name in protocol["channels"]["names"] if load_channel(
                        output, condition, entry, run_id, name, protocol["channels"],
                        protocol["backbones"], publication) is None]
                    if not pending:
                        continue
                    if system not in ("cover", "privsteg") and receiver is None:
                        receiver = backend.receiver(system)
                        lock_json(Path(output) / (system + "_model.json"), receiver.description())
                    cover_record = load_record(output, "cover", entry, run_id)
                    cover = backend.tensor(Path(output) / cover_record["png"])
                    image = backend.tensor(Path(output) / publication["png"])
                    message = backend.message(entry["message"])
                    for name in pending:
                        write_json(Path(output) / "active_item.json", {
                            "stage": "channels", "condition": condition, "image_id": entry["image_id"], "channel": name})
                        count = protocol["channels"]["random_samples"] if name in ("resize", "mixed") else 1
                        rows = []
                        for trial in range(count):
                            parameters = backend.channel_parameters(name, entry["image_id"], trial)
                            received = backend.apply_channel(image, cover, parameters)
                            metrics = backend.all_trial_metrics(
                                received, message, fixed, entry["index"], system, original=image, cover=cover)
                            rows.append({"trial": trial, "parameters": parameters, **metrics})
                        write_json(channel_path(output, condition, entry, name), {
                            "protocol_id": run_id, "condition": condition, "image_id": entry["image_id"],
                            "message": entry["message"], "png_sha256": publication["png_sha256"],
                            "channel": name, "trials": rows})
        finally:
            if receiver is not None:
                backend.release_baseline(system)


def run(protocol, backend, output, stages=None):
    if protocol["schema"] != SCHEMA:
        raise ValueError("Reviewer v10 computations require a fresh directory; old results are read-only")
    output = Path(output)
    run_id = fingerprint(protocol)
    requested = selected_stages({"stages": list(STAGES)}, stages)
    if backend is not None:
        environment = backend.environment()
        lock_json(output / "model_identity.json", environment)
        lock_json(output / "environment.json", environment)
    previous = {}
    status_path = output / "status.json"
    if status_path.exists():
        from .protocol import read_json
        previous = read_json(status_path).get("stages", {})
    summary = None
    for stage in requested:
        previous[stage] = "running"
        write_json(status_path, {"complete": False, "stages": previous, "active_stage": stage})
        if stage == "ablations":
            from .supplement import ablations_stage
            ablations_stage(protocol, backend, output, run_id)
        elif stage in ("encode", "trustmark", "wam", "maskmark"):
            publication_stage(stage, backend, protocol, output, run_id)
        elif stage == "retrieval":
            retrieval_stage(backend, protocol, output, run_id)
        elif stage == "channels":
            channels_stage(backend, protocol, output, run_id)
        else:
            from .report import generate_report
            summary = generate_report(output)
        previous[stage] = "complete"
        write_json(status_path, {"complete": bool(summary and summary["complete"]),
                                "requested_stages_finished": True, "stages": previous})
    write_json(output / "active_item.json", {"active": False})
    return summary


def warmup(backend, system, iterations):
    if not iterations:
        return
    if system == "privsteg":
        backend.warmup(iterations)
        return
    receiver = backend.receiver(system)
    generator = torch.Generator(device=backend.device).manual_seed(12345)
    cover = torch.rand((1, 3, 256, 256), generator=generator, device=backend.device) * 2 - 1
    message = torch.zeros(1, 30, device=backend.device)
    options = {**backend.protocol["settings"]["pgd"], "steps": 1}
    for _ in range(iterations):
        with torch.no_grad():
            direct, _ = receiver.adapter.encode(cover, message)
        external_pgd(backend.vs.content_recognizer, lambda value: receiver.decode(value, message),
                     receiver.feasible, direct, cover, options, sync=backend.sync)
