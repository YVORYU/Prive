"""Full four-backbone reports/statistics; no model loads or raw-record edits."""

import csv
import html
import json
from pathlib import Path

import numpy as np

from ._core.metrics import (annotate_retrieval_decoding, paired_image_metric,
                           similarity_target_summary)
from ._core.revision_utils import (bootstrap_mean, fingerprint, retrieval_summary,
                                     stats, write_csv)

from .channel_protocol import reviewer_channel_text
from .io_utils import write_json
from .protocol import SCHEMA, conditions, read_json
from .runner_io import load_channel, load_record, load_retrieval


QUALITY = ("bit_acc", "perfect_decode", "clip_sim", "dino_sim", "psnr", "ssim",
           "dE_mean", "dE_gt5_ratio", "total_linf_minus1_1", "native_packet_bit_acc",
           "native_packet_perfect", "ecc_information_bit_acc", "ecc_information_perfect",
           "ecc_full_data_perfect", "publication_feasible", "native_mask_fraction", "native_mask_empty")
DECODE = ("bit_acc", "perfect_decode", "native_packet_bit_acc", "native_packet_perfect",
          "native_mask_empty", "native_mask_fraction", "ecc_information_bit_acc",
          "ecc_information_perfect", "publication_feasible")


def summarize_metrics(rows):
    return {key: stats([float(row[key]) for row in rows if row.get(key) is not None])
            for key in QUALITY if any(row.get(key) is not None for row in rows)}


def condition_pairs(protocol):
    result = []
    if "privsteg" in protocol["settings"]["systems"]:
        result.append(("privsteg_refined_minus_direct", "privsteg_direct", "privsteg_refined"))
    for system in protocol["settings"]["systems"]:
        if system == "privsteg":
            continue
        for variant in ("pgd_matched", "pgd_free"):
            right = system + "_" + variant
            result.append((right + "_minus_direct", system + "_direct", right))
            if "privsteg" in protocol["settings"]["systems"]:
                result.append(("privsteg_refined_minus_" + right, right, "privsteg_refined"))
    return result


def estimate(values, protocol):
    array = list(values.values()) if isinstance(values, dict) else list(values)
    return {**stats(array), "mean": float(np.mean(array)) if array else None,
            "image_cluster_ci95": bootstrap_mean(array, protocol["seeds"]["statistics"],
                                                 protocol["statistics"]["bootstrap_samples"])}


def paired(vectors, protocol, keys, binary=()):
    return {label: {key: paired_image_metric(vectors[left].get(key, {}), vectors[right].get(key, {}),
                                             protocol, binary=key in binary)
                    for key in keys}
            for label, left, right in condition_pairs(protocol)}


def generate_report(output):
    output = Path(output)
    protocol = read_json(output / "protocol.json")
    if protocol.get("schema") != SCHEMA:
        raise ValueError("Archived protocol schema: read its existing report; use a new directory for reviewer v10.")
    run_id = fingerprint(protocol)
    entries = [entry for entry in protocol["manifest"] if entry["query"]]
    names = [name for name, _ in conditions(protocol["settings"])]
    summary = {"schema": SCHEMA, "protocol_id": run_id, "complete": True,
               "gallery_size": protocol["num_gallery"], "num_queries": protocol["num_queries"],
               "information_bits": 30, "conditions": {}, "retrieval": {}, "channels": {},
               "missing_records": [], "baselines": {},
               "statistics_notes": protocol["statistics"],
               "limitations": [
                    "PrivSteg uses CLIP-led refinement with weighted DINO auxiliary loss and perfect-clean-decode candidate/stop/projection gates.",
                    "DINO margin follows CLIP, an explicit revision of the paper's original DINO margin 0.20.",
                   "Only native SOTA publication uses paper CLIP-only pixel PGD with perfect native decode gating.",
                   "Equal information load is not equal native packet length, ECC, objective, initialization or total distortion.",
                   "ResNet-50 and ViT-B/16 are inference-only transfer retrievers, not optimization objectives.",
                   "Failed decoding never filters any primary retrieval or bit-accuracy denominator.",
                    "Similarity targets are not retrieval ranks. Evasion is measured separately for each backbone.",
                   "Fixed gallery/checkpoint; secondary tests unadjusted; no training-seed uncertainty or training ablations.",
               ]}
    publications, vectors, details, comparison, costs = {}, {}, [], [], []
    for condition, system in conditions(protocol["settings"]):
        rows = {}
        for entry in entries:
            record = load_record(output, condition, entry, run_id)
            if record is None:
                summary["missing_records"].append(condition + "/" + entry["image_id"])
                summary["complete"] = False
            else:
                rows[entry["image_id"]] = record
        publications[condition] = rows
        values = [row["metrics"] for row in rows.values()]
        timings = [row["timing"] for row in rows.values()]
        traces = [row["trace"] for row in rows.values()]
        metric_summary = summarize_metrics(values)
        timing = {key: stats([row[key] for row in timings if row.get(key) is not None])
                  for key in sorted({key for row in timings for key, value in row.items()
                                     if isinstance(value, (int, float)) and not isinstance(value, bool)})}
        optimization = {}
        for key in ("fallback_to_direct", "feasible_candidate_found", "reached_target",
                    "attempted_steps", "optimizer_updates", "invalid_updates", "selected_step",
                    "clip_target_reached", "dino_target_reached", "chroma_projection_applied"):
            data = [float(trace[key]) for trace in traces if trace.get(key) is not None]
            if data:
                optimization[key] = stats(data)
        optimization["stop_reason_counts"] = {
            reason: sum(trace.get("stop_reason") == reason for trace in traces)
            for reason in sorted({trace["stop_reason"] for trace in traces if "stop_reason" in trace})}
        for key in ("clip_sim", "bit_acc", "publication_feasible"):
            data = [float(trace["raw_terminal_metrics"][key]) for trace in traces
                    if trace.get("raw_terminal_metrics", {}).get(key) is not None]
            if data:
                optimization["raw_terminal_" + key] = stats(data)
        result = {
            "system": system, "n_images": len(rows), "metrics": metric_summary,
            "tensor_metrics": summarize_metrics([row["tensor_metrics"] for row in rows.values()]),
            "similarity_targets": similarity_target_summary(values, protocol),
            "psnr_infinite_count": sum(bool(row.get("psnr_infinite")) for row in values),
            "timing": timing, "optimization": optimization,
        }
        summary["conditions"][condition] = result
        vectors[condition] = {key: {image_id: record["metrics"].get(key) for image_id, record in rows.items()}
                              for key in QUALITY}
        for image_id, record in rows.items():
            details.append({"condition": condition, "image_id": image_id, "message": record["message"],
                            **record["metrics"], **record["timing"],
                            "png": record["png"], "png_sha256": record["png_sha256"],
                            **{"optimization_" + key: value for key, value in record["trace"].items()
                               if isinstance(value, (int, float, bool, str)) or value is None}})
        comparison.append({"condition": condition, "n_images": len(rows), "information_bits": 30,
                           **{key: metric_summary.get(key, {}).get("mean") for key in QUALITY}})
        costs.append({"condition": condition, "n_images": len(rows),
                      **{key + "_" + stat: value.get(stat) for key, value in timing.items()
                         for stat in ("mean", "std", "median", "p95")},
                      "scope_note": "neural/native pipeline overlap; never add them together; I/O/load/warmup/final metrics excluded"})
    summary["publication_complete"] = all(len(rows) == protocol["num_queries"] for rows in publications.values())
    summary["paired_quality"] = paired(vectors, protocol, QUALITY, binary=("perfect_decode",))
    retrieval = {}
    for backbone in protocol["backbones"]:
        data = load_retrieval(output, protocol, backbone, run_id, names)
        if data is None:
            summary["complete"] = False
        else:
            retrieval[backbone] = data
    annotate_retrieval_decoding(retrieval)
    flat_retrieval = []
    for backbone, data in retrieval.items():
        ranked_vectors = {}
        reported = {}
        for condition in names:
            rows = data["conditions"][condition]
            reported[condition] = retrieval_summary(rows)
            for key in ("evasion_and_perfect_decode",):
                reported[condition][key] = estimate([row[key] for row in rows if row.get(key) is not None], protocol)
            ranked_vectors[condition] = {
                key: {row["image_id"]: row.get(key) for row in rows}
                for key in ("evasion",)}
            flat_retrieval.extend({"backbone": backbone, "condition": condition,
                                   **{key: value for key, value in row.items() if not isinstance(value, list)}}
                                  for row in rows)
        summary["retrieval"][backbone] = {
            "complete": True, "self_check_top1": data["self_check_top1"], "backbone": data["backbone"],
            "conditions": reported,
            "paired": paired(ranked_vectors, protocol, ("evasion",), binary=("evasion",))}
    for row in comparison:
        condition = row["condition"]
        for backbone in protocol["backbones"]:
            row[backbone + "_evasion_rate"] = summary["retrieval"].get(backbone, {}).get(
                "conditions", {}).get(condition, {}).get("evasion_rate")
        summary["conditions"][condition]["retrieval"] = {
            backbone: data["conditions"][condition] for backbone, data in summary["retrieval"].items()}
    self_path = output / "self_check.json"
    if self_path.exists():
        summary["self_check"] = read_json(self_path)
        if (summary["self_check"]["run_id"] != run_id
                or set(summary["self_check"]["backbones"]) != set(protocol["backbones"])
                or any(row["top1_hit_rate"] != 1.0 for row in summary["self_check"]["backbones"].values())):
            raise ValueError("Self-check backbones differ from locked protocol")
    else:
        summary["complete"] = False
    _channels(output, protocol, publications, summary, run_id)
    summary["cost_comparison"] = costs
    write_csv(output / "details.csv", details)
    write_csv(output / "comparison.csv", comparison)
    write_csv(output / "cost_comparison.csv", costs)
    write_csv(output / "retrieval_details.csv", flat_retrieval)
    write_json(output / "results.json", {"run_id": run_id, "publications": publications})
    for system in protocol["settings"]["systems"]:
        if system == "privsteg":
            continue
        expected = [name for name, owner in conditions(protocol["settings"]) if owner == system]
        model_path = output / (system + "_model.json")
        identity = read_json(model_path) if model_path.exists() else None
        complete = identity is not None and all(len(publications[name]) == protocol["num_queries"] for name in expected)
        summary["baselines"][system] = {"complete": complete, "model": identity}
        summary["complete"] = summary["complete"] and complete
        write_csv(output / (system + "_details.csv"), [row for row in details if row["condition"] in expected])
    from .supplement import supplement_report
    summary["main_evaluation_complete"] = summary["complete"]
    if protocol.get("reviewer_suite", {}).get("enabled"):
        summary["reviewer_validation"] = supplement_report(protocol, output, run_id)
        summary["complete"] = bool(summary["complete"] and summary["reviewer_validation"]["complete"])
    else:
        summary["reviewer_validation"] = {"enabled": False, "complete": False,
                                         "reason": "explicit reduced protocol, no reviewer-suite evidence"}
    from .review import write_review_artifacts
    summary["fairness_audit"], summary["reviewer_coverage"] = write_review_artifacts(protocol, summary, output)
    write_json(output / "summary.json", summary)
    _render(output, protocol, summary, comparison)
    return summary


def _channels(output, protocol, publications, summary, run_id):
    names = [name for name, _ in conditions(protocol["settings"])]
    entries = [entry for entry in protocol["manifest"] if entry["query"]]
    fields = ["condition", "image_id", "backbone", "channel", "trial", "parameters",
              *DECODE, "rank", "evasion", "evasion_and_perfect_decode",
              "sim_to_cover", "sim_to_distractor", "competitive_margin",
              "psnr", "psnr_infinite", "ssim", "dE_mean", "dE_gt5_ratio", "total_linf_minus1_1",
              "clip_sim", "dino_sim", "pixel_change_max", "pixel_change_mse", "changed_pixel_fraction"]
    with (output / "channel_trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for channel in protocol["channels"]["names"]:
            channel_result = {"complete": True, "conditions": {},
                              "aggregation": "trial means within image, then image-level estimates/paired bootstrap"}
            vectors = {name: {backbone: {} for backbone in protocol["backbones"]} for name in names}
            for condition in names:
                quality_vectors, n_images, n_trials, infinite = {}, 0, 0, 0
                for entry in entries:
                    publication = publications[condition].get(entry["image_id"])
                    record = load_channel(output, condition, entry, run_id, channel, protocol["channels"],
                                          protocol["backbones"], publication) if publication else None
                    if record is None:
                        channel_result["complete"] = False
                        continue
                    n_images += 1
                    n_trials += len(record["trials"])
                    image_values = {backbone: {} for backbone in protocol["backbones"]}
                    quality_values = {}
                    for trial in record["trials"]:
                        decoding, quality = trial["decoding"], trial["quality"]
                        infinite += bool(quality.get("psnr_infinite"))
                        for key in ("psnr", "ssim", "dE_mean", "dE_gt5_ratio",
                                    "total_linf_minus1_1", "clip_sim", "dino_sim"):
                            if quality.get(key) is not None:
                                quality_values.setdefault(key, []).append(quality[key])
                        for backbone in protocol["backbones"]:
                            rank = trial["retrieval"][backbone]
                            measured = {**{key: decoding.get(key) for key in DECODE},
                                        "evasion": rank["evasion"],
                                        "evasion_and_perfect_decode": bool(rank["evasion"] and decoding["perfect_decode"])
                                        if condition != "cover" else None,
                                        **{key: rank.get(key) for key in (
                                            "sim_to_cover", "sim_to_distractor", "competitive_margin")},
                                        "top1_hit_rate": rank["rank"] <= 1, "top5_hit_rate": rank["rank"] <= 5,
                                        "top10_hit_rate": rank["rank"] <= 10, "mrr": 1 / rank["rank"]}
                            for key, value in measured.items():
                                if value is not None:
                                    image_values[backbone].setdefault(key, []).append(value)
                            writer.writerow({
                                "condition": condition, "image_id": entry["image_id"], "backbone": backbone,
                                "channel": channel, "trial": trial["trial"],
                                "parameters": json.dumps(trial["parameters"], sort_keys=True),
                                **decoding, **quality, **rank,
                                "evasion_and_perfect_decode": measured["evasion_and_perfect_decode"],
                                **{key: trial.get(key) for key in (
                                    "pixel_change_max", "pixel_change_mse", "changed_pixel_fraction")}})
                    for key, values in quality_values.items():
                        quality_vectors.setdefault(key, {})[entry["image_id"]] = float(np.mean(values))
                    for backbone, measured in image_values.items():
                        for key, values in measured.items():
                            vectors[condition][backbone].setdefault(key, {})[entry["image_id"]] = float(np.mean(values))
                channel_result["conditions"][condition] = {
                    "n_images": n_images, "n_trials": n_trials,
                    "quality": {key: estimate(values, protocol) for key, values in quality_vectors.items()},
                    "psnr_infinite_trials": infinite,
                    "backbones": {backbone: {key: estimate(values, protocol) for key, values in measured.items()}
                                  for backbone, measured in vectors[condition].items()}}
            channel_result["paired"] = {
                backbone: paired({name: vectors[name][backbone] for name in names}, protocol,
                                 ("bit_acc", "evasion"))
                for backbone in protocol["backbones"]}
            summary["channels"][channel] = channel_result
            summary["complete"] = summary["complete"] and channel_result["complete"]


def _render(output, protocol, summary, comparison):
    def fmt(value, percent=False):
        return "n/a" if value is None else ("{:.2%}" if percent else "{:.4f}").format(value)
    lines = ["# Full-stage validation with paper-protocol SOTA references", "",
             "**Complete: {}. Gallery: {}. Queries: {}.**".format(
                 summary["complete"], summary["gallery_size"], summary["num_queries"]), "",
              "Stages: encode, trustmark, wam, maskmark, retrieval, channels, ablations, report.",
               "PrivSteg refinement mode: {}. Retrieval outcomes are reported independently for each backbone.".format(protocol["refine"]["mode"]),
               "CLIP-led refinement retains weighted DINO auxiliary loss and perfect-clean-decode selection; both margins match. Native SOTA uses paper pixel PGD.",
             "Four-backbone evaluation is not four-backbone optimization.", "",
             "| Condition | Images | Bit accuracy | PSNR | CLIP evasion | DINO evasion | ResNet-50 evasion | ViT-B/16 evasion |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in comparison:
        rates = [fmt(row.get(name + "_evasion_rate"), True)
                 for name in ("clip", "dino", "resnet50", "vit_b_16")]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            row["condition"], row["n_images"], fmt(row["bit_acc"], True), fmt(row["psnr"]),
            *rates))
    lines.extend(["", "## All-backbone rankings", "",
                  "| Backbone | Condition | Top-1 hit | Top-5 hit | Top-10 hit | Evasion | MRR |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for backbone, data in summary["retrieval"].items():
        for condition, row in data["conditions"].items():
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                backbone, condition, *[fmt(row.get(key), True) for key in (
                    "top1_hit_rate", "top5_hit_rate", "top10_hit_rate", "evasion_rate")], fmt(row.get("mrr"))))
    lines.extend(["", "## Per-channel decoding and retrieval", "",
                  "| Channel | Condition | Backbone | Images | Bit accuracy | Evasion |",
                  "|---|---|---|---:|---:|---:|"])
    for channel, data in summary["channels"].items():
        for condition, measured in data["conditions"].items():
            for backbone, row in measured["backbones"].items():
                lines.append("| {} | {} | {} | {} | {} | {} |".format(
                    channel, condition, backbone, measured["n_images"],
                    fmt(row.get("bit_acc", {}).get("mean"), True), fmt(row.get("evasion", {}).get("mean"), True)))
    lines.extend(["", "## Interpretation and statistics", ""])
    lines.extend("- " + text for text in summary["limitations"])
    lines.extend([
        "- Native SOTA PGD has a decode gate for selection, not for filtering measured retrieval/decoding statistics.",
        "- Paired image bootstrap, effect differences and exact McNemar tests are in summary.json.",
        "- Channel CSV repeats decoding/quality per backbone; these are NOT independent samples.",
        "- Native pipeline includes neural encoding; do not add overlapping timers.",
        "- Small complete smoke protocols do not count as full 1000-query evidence.",
    ])
    text = reviewer_channel_text(protocol["channels"])
    (output / "channel_protocol.md").write_text(text, encoding="utf-8")
    lines.extend(["", text])
    for name in ("comparison_protocol.md", "fairness_audit.md", "reviewer_coverage.md"):
        lines.extend(["", (output / name).read_text(encoding="utf-8")])
    for name in ("supplement/report.md",):
        path = output / name
        if path.exists():
            lines.extend(["", path.read_text(encoding="utf-8")])
    text = "\n".join(lines) + "\n"
    (output / "report.md").write_text(text, encoding="utf-8")
    (output / "report.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Full-stage validation</title>'
        '<style>body{margin:2rem;font:14px/1.6 system-ui}pre{white-space:pre-wrap}</style>'
        '<pre>' + html.escape(text) + "</pre></html>", encoding="utf-8")
