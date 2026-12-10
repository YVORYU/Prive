"""One bounded validation-only sweep, resumed per image/variant; no extra SOTA/channels."""

import copy
from pathlib import Path

import numpy as np
import torch

from ._core.metrics import cached_features, paired_image_metric
from ._core.revision_backend import save_png
from ._core.revision_utils import fingerprint, lock_json, rank_features, stable_seed, stats, write_csv

from .io_utils import write_json
from .protocol import read_json, sha256
from .runner_io import load_record


def child_protocol(protocol, output, run_id):
    suite = protocol["reviewer_suite"]
    gallery = [dict(row, index=i) for i, row in enumerate(suite["validation_gallery"])]
    selected = gallery[:suite["num_queries"]]
    result = copy.deepcopy(protocol)
    result["parent_run_id"] = run_id
    result["paths"]["cover_dir"] = suite["roots"]["val"]
    result["images"] = result["manifest"] = gallery
    result["query_ids"] = [row["image_id"] for row in selected]
    result["num_gallery"], result["num_queries"] = len(gallery), len(selected)
    result["backbones"] = suite["backbones"]
    result["scope"] = suite["scope"]
    return result


def validation_galleries(backend, protocol, output, child, child_id):
    paths = []
    for entry in child["manifest"]:
        target = output / "covers" / (entry["image_id"] + ".png")
        meta = target.with_suffix(".json")
        if meta.exists():
            info = read_json(meta)
            if (info.get("run_id") != child_id or info.get("source_sha256") != entry["sha256"]
                    or not target.is_file() or info.get("png_sha256") != sha256(target)):
                raise ValueError("Changed validation canonical cover: " + str(target))
        else:
            source = Path(child["paths"]["cover_dir"]) / entry["relative_path"]
            if sha256(source) != entry["sha256"]:
                raise ValueError("Changed validation source: " + str(source))
            digest = save_png(backend.tensor(source), target)
            write_json(meta, {"run_id": child_id, "source_sha256": entry["sha256"], "png_sha256": digest})
        paths.append(target)
    galleries, checks = {}, {}
    for name in child["backbones"]:
        feature = cached_features(backend, child, output, child_id, name, "gallery", paths)
        checks[name] = rank_features(feature, feature, list(range(len(paths))))
        if any(row["rank"] != 1 for row in checks[name]):
            raise RuntimeError("Validation gallery self-query failed: " + name)
        galleries[name] = feature
    lock_json(output / "self_check.json", {
        "run_id": child_id, "top1": {name: 1.0 for name in checks},
        "gallery_size": len(paths), "models": {name: backend.model_info[name] for name in checks}})
    return galleries


def ablations_stage(protocol, backend, output, run_id):
    suite = protocol.get("reviewer_suite", {})
    if not suite.get("enabled"):
        return
    from .runner import save_publication
    root = Path(output)
    output = root / "supplement"
    child = child_protocol(protocol, root, run_id)
    child_id = fingerprint(child)
    lock_json(output / "protocol.json", child)
    galleries = validation_galleries(backend, protocol, output, child, child_id)
    selected = {row["image_id"] for row in child["manifest"] if row["image_id"] in child["query_ids"]}
    entries = [row for row in child["manifest"] if row["image_id"] in selected]
    write_csv(output / "queries.csv", entries)
    for spec in suite["variants"]:
        name = spec["name"]
        # Warmup is excluded; seed is reset for every paired image below.
        needs_work = any(load_record(output, name, entry, child_id) is None for entry in entries)
        if needs_work:
            for _ in range(protocol["execution"]["warmup"]):
                generator = torch.Generator(device=backend.device).manual_seed(12345)
                cover = torch.rand((1, 3, 256, 256), generator=generator, device=backend.device) * 2 - 1
                backend.publish_probe(cover, backend.message("0" * 30),
                                      {**spec, "refine": {**spec["refine"], "steps": min(1, spec["refine"]["steps"])}})
        for i, entry in enumerate(entries, 1):
            row = load_record(output, name, entry, child_id)
            if row is not None and set(row.get("retrieval", {})) == set(child["backbones"]):
                continue
            write_json(root / "active_item.json", {
                "stage": "ablations", "variant": name, "image_id": entry["image_id"]})
            cover = backend.tensor(output / "covers" / (entry["image_id"] + ".png"))
            message = backend.message(entry["message"])
            if row is None:
                backend.seed(stable_seed(protocol["seeds"]["refinement"], entry["image_id"]))
                if backend.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(backend.device)
                image, trace, timing = backend.publish_probe(cover, message, spec)
                row = save_publication(backend, image, cover, message, "privsteg", name,
                                       entry, output, child_id, trace, timing)
            image = backend.tensor(output / row["png"])
            row["retrieval"] = {}
            for backbone, fixed in galleries.items():
                with torch.no_grad():
                    feature = backend.tensor_features(backbone, image).detach().float().cpu().numpy()
                ranked = rank_features(feature, fixed, [entry["index"]])[0]
                row["retrieval"][backbone] = ranked
            row["spec"] = spec
            write_json(output / "records" / name / (entry["image_id"] + ".json"), row)
            print("Validation probe {}/{} {}: bit_acc={:.4f}".format(
                i, len(entries), name, row["metrics"]["bit_acc"]), flush=True)
    supplement_report(protocol, root, run_id)


def supplement_report(protocol, output, run_id):
    """Model-free, verifies PNG/hash pairing; never fills missing outcomes."""
    suite = protocol.get("reviewer_suite", {})
    if not suite.get("enabled"):
        return {"enabled": False, "complete": True}
    output = Path(output)
    result = {"enabled": True, "complete": False,
              "scope": suite["scope"], "conditions": {}, "paired": {},
               "not_completed": ["cross-checkpoint training-ablation aggregation (evaluate the five trained models in separate runs)",
                                 "independently trained single-residual comparison", "training-seed uncertainty"],
              "statistics": "fixed checkpoint and validation gallery; exploratory secondary comparisons unadjusted"}
    path = output / "supplement" / "protocol.json"
    if not path.exists():
        return result
    child = read_json(path)
    expected = child_protocol(protocol, output, run_id)
    if child != expected:
        raise ValueError("Validation child protocol differs from locked parent")
    child_id = fingerprint(child)
    result.update(num_queries=child["num_queries"], num_gallery=child["num_gallery"],
                  backbones=child["backbones"], validation_query_policy="fixed selection; queries are never filtered or replaced")
    root = output / "supplement"
    checks = read_json(root / "self_check.json") if (root / "self_check.json").exists() else None
    complete = bool(checks and checks.get("run_id") == child_id
                    and checks.get("top1") == {"clip": 1.0, "dino": 1.0})
    entries = [row for row in child["manifest"] if row["image_id"] in child["query_ids"]]
    details, table, vectors = [], [], {}
    for spec in suite["variants"]:
        name, rows = spec["name"], []
        vectors[name] = {}
        for entry in entries:
            row = load_record(root, name, entry, child_id)
            if row is None:
                complete = False
                continue
            if row.get("spec") != spec or set(row.get("retrieval", {})) != {"clip", "dino"}:
                raise ValueError("Incomplete/changed validation probe: " + name)
            if any(type(rank.get("rank")) is not int or not 1 <= rank["rank"] <= child["num_gallery"]
                   for rank in row["retrieval"].values()):
                raise ValueError("Invalid validation ranking")
            value = {**row["metrics"], **row["timing"],
                     "clip_evasion": row["retrieval"]["clip"]["rank"] > 1,
                     "dino_evasion": row["retrieval"]["dino"]["rank"] > 1,
                     "optimizer_updates": row["trace"].get("optimizer_updates")}
            for key, number in value.items():
                if isinstance(number, (int, float, bool)):
                    vectors[name].setdefault(key, {})[entry["image_id"]] = float(number)
            details.append({"variant": name, "image_id": entry["image_id"], **value,
                            "clip_rank": row["retrieval"]["clip"]["rank"],
                            "dino_rank": row["retrieval"]["dino"]["rank"], "png_sha256": row["png_sha256"]})
            rows.append(row)
        metrics = {key: stats(list(values.values())) for key, values in vectors[name].items()}
        result["conditions"][name] = {"n_images": len(rows), "spec": spec, "metrics": metrics}
        table.append({"variant": name, "initialization": spec["initialization"], "n_images": len(rows),
                      **{key: spec["refine"][key] for key in
                         ("steps", "budget", "margin", "dino_margin", "field_size", "de_tau", "mask_floor")},
                      **{key: metrics.get(key, {}).get("mean") for key in
                         ("bit_acc", "perfect_decode", "clip_evasion", "dino_evasion",
                          "psnr", "ssim", "dE_mean", "refinement_sec", "total_publication_compute_sec",
                          "optimizer_updates")}})
    pairs = [("learned_direct", "learned_refined"), ("message_only", "zero_refined"),
             ("zero_refined", "learned_refined"), ("message_only", "learned_direct")]
    pairs += [("learned_refined", spec["name"]) for spec in suite["variants"]
              if spec["name"] not in ("learned_refined", "message_only", "learned_direct", "zero_refined")]
    for left, right in pairs:
        result["paired"][right + "_minus_" + left] = {
            key: paired_image_metric(vectors[left].get(key, {}), vectors[right].get(key, {}), protocol,
                                     binary=key in ("clip_evasion", "dino_evasion", "perfect_decode"))
            for key in ("bit_acc", "perfect_decode", "clip_evasion", "dino_evasion",
                        "psnr", "ssim", "dE_mean", "refinement_sec")}
    result["complete"] = complete
    write_csv(root / "details.csv", details)
    write_csv(root / "comparison.csv", table)
    write_json(root / "summary.json", result)
    _render(root, result, table)
    return result


def _render(output, summary, table):
    keys = ("variant", "n_images", "bit_acc", "perfect_decode", "clip_evasion", "dino_evasion",
            "psnr", "dE_mean", "refinement_sec")
    def fmt(value):
        return "n/a" if value is None else "{:.5g}".format(value) if isinstance(value, float) else str(value)
    lines = ["# Validation-only reviewer ablations", "",
             "Complete: {}. Queries: {}. Gallery: {}.".format(
                 summary["complete"], summary["num_queries"], summary["num_gallery"]),
             "", summary["scope"], "",
             "Learned starts are reprojected to the tested grid/budget/mask before refinement. "
             "The unrefined learned_direct row is the native network output. "
              "All optimized rows use the same paper CLIP-led loss and perfect-clean-decode candidate policy except the named deployment parameter. "
               "Margin sweeps change CLIP and DINO together; the DINO weight stays at 0.5. "
               "Retrieval outcomes are reported independently per backbone. Failed decoding is never filtered.",
             "", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(fmt(row.get(key)) for key in keys) + " |" for row in table]
    lines += ["", "Step-limit rows are independent seeded runs with real published-PNG rankings, "
              "not ranks inferred from similarity traces. Native early stopping remains enabled.",
              "", "The supplied validation split, gallery and fixed query selection are unchanged.",
              "", "Paired effect differences/95% bootstrap intervals/McNemar: summary.json. "
              "Secondary tests are exploratory and unadjusted.",
              "", "Not completed: " + "; ".join(summary["not_completed"]) + "."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for index, backbone in enumerate(("clip", "dino")):
        metric = backbone + "_evasion"
        for row in table:
            if row["psnr"] is not None and row[metric] is not None:
                axes[index, 0].scatter(row["psnr"], row[metric], s=25)
                axes[index, 0].annotate(row["variant"], (row["psnr"], row[metric]), fontsize=5)
            if row["refinement_sec"] is not None and row[metric] is not None:
                axes[index, 1].scatter(row["refinement_sec"], row[metric], s=25)
        label = backbone.upper() + " evasion"
        axes[index, 0].set(xlabel="Mean PSNR (dB)", ylabel=label, title=backbone.upper() + " quality trade-off")
        axes[index, 1].set(xlabel="Mean refinement time (s/image)", ylabel=label,
                           title=backbone.upper() + " effect-cost trade-off")
    fig.tight_layout()
    fig.savefig(output / "tradeoffs.png", dpi=180)
    plt.close(fig)
