"""Reviewer-scoped evaluation; missing official models download on use."""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from val.protocol import (absolute, build_protocol, channel_settings, conditions,
                          load_settings, prepare_manifest, selected_stages,
                          trials_per_image, STAGES)
from val.safety import exclusive_run, inside, configure_runtime


def parser():
    p = argparse.ArgumentParser(description=(
        "30-information-bit paper-reference evaluation. Output locations are unrestricted; "
        "missing official evaluation models download automatically. No training is launched."))
    p.add_argument("--config", default=str(Path(__file__).with_name("paper_protocol.json")))
    for name in ("checkpoint", "dino-weights", "clip-weights", "cover-dir",
                 "wam-assets-dir", "maskmark-assets-dir"):
        p.add_argument("--" + name)
    p.add_argument("-c", dest="checkpoint")
    for name in ("num-images", "num-queries", "channel-samples", "batch-size",
                 "warmup", "torch-threads", "pgd-steps", "refine-steps",
                 "bootstrap-samples", "statistics-seed"):
        p.add_argument("--" + name, type=int)
    p.add_argument("--systems", help="Explicit reduced protocol: comma-separated system names")
    p.add_argument("--stages", help=",".join(STAGES))
    p.add_argument("--backbones", help="clip,dino,resnet50,vit_b_16")
    p.add_argument("--backbone-weights-dir", help="Cache directory for exact torchvision official V1 weights")
    p.add_argument("--device", help="cuda, cuda:N, cpu or auto; no OOM fallback")
    p.add_argument("--allow-cpu", action="store_true", help="Allow full-size CPU evaluation")
    p.add_argument("-o", "--output-dir", help="Any new output directory, relative to project root or absolute")
    p.add_argument("--dry-run", action="store_true", help="Preview settings/combinations; no downloads or model loads")
    p.add_argument("--report-only", action="store_true", help="Re-read existing records; no downloads or model loads")
    p.add_argument("--validation-dir", help="Validation split for small fixed-checkpoint ablations")
    p.add_argument("--ablation-gallery-size", type=int)
    p.add_argument("--ablation-queries", type=int)
    p.add_argument("--ablation-steps", type=int, help="Explicit optimization cap for validation probes")
    p.add_argument("--skip-reviewer-suite", action="store_true", help="Skip the separate validation ablation suite")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    configure_runtime()
    if args.report_only:
        if not args.output_dir:
            raise ValueError("--report-only requires -o <existing-run>")
        output = inside(absolute(args.output_dir))
        from val.report import generate_report
        summary = generate_report(output)
        print("Report complete={}: {}".format(summary["complete"], output / "report.html"))
        return
    suite_flags = {"validation_dir": "validation_dir", "ablation_gallery_size": "num_gallery",
                   "ablation_queries": "num_queries", "ablation_steps": "steps"}
    overrides = {key: value for key, value in vars(args).items()
                 if key not in ("config", "dry_run", "report_only", "allow_cpu",
                                "pgd_steps", "refine_steps", "skip_reviewer_suite")
                 and key not in suite_flags}
    for key, field in suite_flags.items():
        overrides["reviewer_suite." + field] = getattr(args, key)
    if args.skip_reviewer_suite:
        overrides["reviewer_suite.enabled"] = False
    if args.systems is not None:
        overrides["systems"] = [name.strip() for name in args.systems.split(",") if name.strip()]
    overrides["pgd.steps"] = args.pgd_steps
    overrides["privsteg_refine.steps"] = args.refine_steps
    settings = load_settings(absolute(args.config), overrides)
    requested_stages = selected_stages(settings)
    channels = channel_settings(settings)
    if args.dry_run:
        import json
        from val.supplement_protocol import variants
        base = {**settings["privsteg_refine"],
                "field_size": settings["model"]["prv_lowres_size"], "mask_floor": .15}
        suite = settings["reviewer_suite"]
        specs = variants(base, {**suite, "steps": suite.get("steps", base["steps"])}) if suite["enabled"] else []
        print(json.dumps({
            "settings": settings, "channels": channels, "conditions": conditions(settings),
            "requested_stages": requested_stages, "backbones": settings["backbones"],
            "privsteg_refinement": settings["privsteg_refine"],
            "reviewer_validation": {
                "enabled": suite["enabled"], "variant_count": len(specs),
                "optimized_variants": sum(s["refine"]["steps"] > 0 for s in specs),
                "variants": [s["name"] for s in specs],
                "query_count": suite.get("num_queries"), "gallery_count": suite.get("num_gallery"),
                "repeats_full_evaluation": False,
                "scope": "validation only; CLIP+DINO, clean PNG; no SOTA/channels/transfer/training"},
            "channel_trials_per_image_condition": trials_per_image(channels),
            "expected_channel_csv_rows": settings["num_queries"] * len(conditions(settings))
                * trials_per_image(channels) * len(settings["backbones"]),
            "output_directory_restricted": False, "downloads": False,
            "automatic_model_downloads_on_execution": True,
            "pgd_objective": "CLIP cosine only; zero-init full-resolution pixel delta",
            "trustmark": "Q, BCH_5 retained; 30 independent + 31 zero data bits",
        }, ensure_ascii=False, indent=2))
        return
    import torch
    from val._core.downloads import ensure_dino_weights
    from val._core.revision_utils import lock_json, write_csv
    from val.io_utils import write_json
    device = settings["device"]
    requires_models = any(stage != "report" for stage in requested_stages)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if requires_models and torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu for a small smoke test")
    if requires_models and torch.device(device).type == "cpu" and settings["num_images"] > 20 and not args.allow_cpu:
        raise ValueError("Full CPU evaluation needs explicit --allow-cpu")
    settings["device"] = device
    output = inside(settings["output_dir"])
    if output.exists() and any(output.iterdir()) and not (output / "protocol.json").exists():
        raise ValueError("Nonempty unrecognized output directory; choose a new output path")
    if not absolute(settings["checkpoint"]).is_file():
        raise FileNotFoundError("Provide your trained PrivSteg checkpoint: " + settings["checkpoint"])
    manifest = prepare_manifest(settings)
    if requires_models:
        ensure_dino_weights(absolute(settings["dino_weights"]))
    protocol = build_protocol(settings, manifest)
    with exclusive_run(output):
        lock_json(output / "protocol.json", protocol)
        write_csv(output / "manifest.csv", manifest)
        from val.backend import PaperBackend
        from val.runner import run
        from val._core.metrics import Tee
        backend = None
        stdout, stderr = sys.stdout, sys.stderr
        with (output / "run.log").open("a", encoding="utf-8") as log:
            sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
            try:
                backend = PaperBackend(protocol, device, settings["torch_threads"]) if requires_models else None
                summary = run(protocol, backend, output, requested_stages)
                if (summary is not None and not summary["complete"] and
                        set(requested_stages) == set(STAGES)):
                    raise RuntimeError("Full-stage run lacks required records; see summary.json")
            except Exception as error:
                from val.protocol import read_json
                state = read_json(output / "status.json") if (output / "status.json").exists() else {}
                write_json(output / "status.json", {
                    **state, "complete": False, "error": type(error).__name__ + ": " + str(error)})
                raise
            finally:
                if backend is not None:
                    backend.close()
                sys.stdout, sys.stderr = stdout, stderr
    print("Finished: {}".format(output / "report.html"))


if __name__ == "__main__":
    main()
