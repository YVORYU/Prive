"""Evidence and protocol disclosure, including intentional SOTA differences."""

import json

from ._core.metrics import channel_configuration
from ._core.revision_utils import write_csv

from .protocol import conditions
from .io_utils import write_json


def write_review_artifacts(protocol, summary, output):
    r, p = protocol["refine"], protocol["settings"]["pgd"]
    disclosures = [{"system": "PrivSteg", "information_bits": 30, "native_neural_bits": 30,
                    "ECC": False, "objective": "CLIP-led escape + weighted DINO auxiliary with matching margins + message/visual/DeltaE anchors",
                    "field": "learned-initialized low-resolution tanh/texture field",
                    "lr": r["lr"], "steps": r["steps"], "matched_cap": r["budget"],
                    "decode_selection_gate": True, "free_budget_condition": False}]
    for system, baseline in summary["baselines"].items():
        native = ((baseline["model"] or {}).get("native_model") or {})
        disclosures.append({
            "system": system, "information_bits": 30,
            "native_neural_bits": native.get("native_neural_packet_bits"),
            "ECC": native.get("use_ecc"), "objective": "paper: CLIP cosine only; no decoder/visual/color loss",
            "field": "zero-initialized full-resolution pixel delta around native direct",
            "lr": p["lr"], "steps": p["steps"], "matched_cap": p["cap"],
            "decode_selection_gate": True, "free_budget_condition": True})
    write_csv(output / "comparison_protocol.csv", disclosures)
    def table(rows):
        if not rows:
            return ""
        keys = list(rows[0])
        return "\n".join(["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)] + [
            "| " + " | ".join(str(row.get(key, "n/a")) for key in keys) + " |" for row in rows])
    (output / "comparison_protocol.md").write_text(
        "# Cross-system protocol disclosure\n\n" + table(disclosures) + "\n", encoding="utf-8")
    audit = {
        "scope": "independent full-stage evaluation; native SOTA publication follows paper protocol",
        "same_information_bits": 30, "shared_optimizer_settings": False,
        "strict_equal_native_rate": False, "equal_total_distortion": False, "equal_quality": False,
        "differences": [
                         "PrivSteg CLIP-led escape with weighted DINO auxiliary vs external CLIP-only objective",
                         "PrivSteg selects perfect-clean-information-decode candidates; native SOTA selects perfect native packet/ECC recovery",
                        "low-resolution learned field vs full-resolution zero delta",
                        "PrivSteg lr={} vs native lr={}".format(r["lr"], p["lr"]),
                        "TrustMark BCH_5 retained; native packet lengths differ",
                        "native free-budget conditions have no additional delta cap"],
        "interpretation": "Intentional paper-reference comparison, NOT an optimizer-matched comparison or proof of superiority"}
    write_json(output / "fairness_audit.json", audit)
    (output / "fairness_audit.md").write_text(
        "# Fairness audit\n\n" + "\n".join("- " + item for item in audit["differences"])
        + "\n\n" + audit["interpretation"] + "\n", encoding="utf-8")
    channel_rows = channel_configuration(protocol)
    write_json(output / "channel_config.json", channel_rows)
    write_csv(output / "channel_config.csv", [
        {**row, "ordered_operations": json.dumps(row["ordered_operations"])} for row in channel_rows])
    (output / "channel_config.md").write_text(
        "# Channel configuration\n\n" + table([
             {"channel": row["channel"], "trials_per_image": row["trials_per_image"],
              "requested_trials_per_image": row["requested_trials_per_image"],
              "deterministic_repeat_equivalence": row["deterministic_repeat_equivalence"],
              "operations": json.dumps(row["ordered_operations"])} for row in channel_rows]) + "\n", encoding="utf-8")
    full = protocol["num_queries"] >= 1000 and protocol["num_gallery"] >= 1000
    ranking = full and all(summary["retrieval"].get(name, {}).get("complete", False)
                           for name in ("clip", "dino", "resnet50", "vit_b_16"))
    baselines = full and all(summary["baselines"].get(name, {}).get("complete", False)
                             for name in ("trustmark", "wam", "maskmark"))
    channels = full and bool(summary["channels"]) and all(row["complete"] for row in summary["channels"].values())
    costs = full and all(summary["conditions"].get(name, {}).get("timing", {}).get(key, {}).get("n") == protocol["num_queries"]
                         for name, key in (("privsteg_direct", "direct_encoder_sec"), ("privsteg_refined", "refinement_sec")))
    supplemental = bool(summary.get("reviewer_validation", {}).get("complete"))
    items = [
        {"review": "R2 / R3.3: more SOTA", "evidence_available": baselines,
         "scope": "Three native methods, direct/matched/free paper PGD; actual outcomes determine claims."},
        {"review": "R1.4: 30-bit comparison", "evidence_available": baselines,
         "scope": "Partial: matched independent information only; optimizer/ECC/parameterization differ intentionally."},
        {"review": "R3.1: 1000-query retrieval", "evidence_available": ranking,
         "scope": "Paired fixed gallery/messages and four-backbone self checks; no performance-based selection."},
        {"review": "R1.2 / R3.4: multiple calibrated and transfer spaces", "evidence_available": ranking,
         "scope": "CLIP and DINO retrieval are evaluated separately; ResNet/ViT measure transfer. Separate backbone rates do not establish simultaneous protection."},
        {"review": "R1.3: cost", "evidence_available": costs and baselines,
         "scope": "Partial: per-image direct/refinement/native PGD timing; not 1-vs-2-vs-3 optimized-encoder scaling."},
        {"review": "R2: significance", "evidence_available": full and summary["complete"],
         "scope": "Paired image bootstrap/McNemar; fixed gallery/checkpoint and unadjusted secondary tests."},
        {"review": "R3.6: channels", "evidence_available": channels,
         "scope": "Training jpeg noise (JpegCompression), resize(0.8,1.2) and Fourier quantization separately; resize then DCT composition; no extra dct condition and no real JPEG by default."},
        {"review": "R1.1 / R2: training ablations", "evidence_available": False,
         "scope": "This run evaluates one checkpoint; five-model training ablations require cross-run paired aggregation. Direct/refined alone is not a training ablation."},
        {"review": "R1.1 / R2: component/initialization interventions", "evidence_available": supplemental,
         "scope": "Frozen checkpoint, message-only vs learned privacy, matched zero/learned-start refinement; not architecture retraining."},
        {"review": "R1.5: deployment hyperparameter sweep", "evidence_available": supplemental,
         "scope": "Five deployment parameters, three values each; step-limit effect-cost rows; no teacher-step/redirection training sweep."},
        {"review": "R2: manuscript and figures", "evidence_available": False, "scope": "Requires manuscript revision, not inference."},
    ]
    coverage = {"full_size_1000": full, "planned_protocol_complete": summary["complete"], "items": items,
                "warning": "Evidence availability is not acceptance or proof of meaningful performance."}
    write_json(output / "reviewer_coverage.json", coverage)
    (output / "reviewer_coverage.md").write_text(
        "# Reviewer evidence coverage\n\n" + coverage["warning"] + "\n\n" + table(items) + "\n", encoding="utf-8")
    return audit, coverage
