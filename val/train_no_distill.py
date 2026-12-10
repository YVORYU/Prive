"""Optional ONE no-distillation run. Defaults to inspection; never used by evaluation."""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from val.protocol import absolute, read_json, sha256
from val.safety import exclusive_run, inside, configure_runtime


def check_phase1(checkpoint):
    if checkpoint.get("phase") != 1:
        raise ValueError("A genuine pre-distillation Phase 1 checkpoint is required. "
                         "Do not initialize from other/checkpoint_best.pth if it is Phase 2.")
    for key in ("encoder_state_dict", "decoder_state_dict", "optimizer_encoder_decoder"):
        if key not in checkpoint:
            raise ValueError("Phase 1 checkpoint is missing " + key)


def resolved_config(saved, data_dir, dino_weights, output, device):
    from config import Config
    cfg = Config()
    for key, value in saved.items():
        if hasattr(cfg, key) and not callable(getattr(cfg, key)):
            setattr(cfg, key, value)
    cfg.privacy_objective = saved.get("privacy_objective", "sum")
    if cfg.privacy_objective != "sum" or saved.get("lambda_color", 0):
        raise ValueError("The current training implementation cannot reconstruct this saved "
                         "joint/color training objective; use its matching training code.")
    if cfg.message_length != 30 or cfg.image_size != 256 or cfg.distill_inner_steps <= 0:
        raise ValueError("Reference must be a genuine 30-bit distilled-model training configuration")
    if any(saved.get(key, 0) for key in ("phase1_adv_start", "phase1_adv_mid", "phase1_adv_end", "phase2_adv")):
        raise ValueError("Cannot reconstruct a removed nonzero adversarial training objective")
    cfg.data_dir = str(absolute(data_dir or saved["data_dir"]))
    cfg.dino_model_path = str(absolute(dino_weights))
    cfg.num_epochs_phase1 = 0  # Reuse the completed common Phase 1.
    cfg.distill_inner_steps, cfg.distill_weight = 0, 0.
    cfg.checkpoint_dir, cfg.log_dir = str(output / "checkpoints"), str(output / "tensorboard")
    import torch
    cfg.device = torch.device(device)
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-config", default="other/config.json")
    p.add_argument("--phase1-checkpoint", required=True)
    p.add_argument("--data-dir")
    p.add_argument("--dino-weights", default="models/dinov2_vits14_pretrain.pth")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("-o", "--output-dir", default="val/training/no_distill_phase2")
    p.add_argument("--execute", action="store_true", help="Actually train; otherwise inspect only")
    p.add_argument("--confirm-matched-reference", action="store_true",
                   help="Author has verified same Phase-1 source, code, data, seed and Phase-2 recipe as reference")
    args = p.parse_args(argv)
    import torch
    source = absolute(args.phase1_checkpoint)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    check_phase1(checkpoint)
    output = inside(absolute(args.output_dir))
    saved = read_json(absolute(args.reference_config))
    cfg = resolved_config(saved, args.data_dir, args.dino_weights, output, args.device)
    plan = {
        "experiment": "optional no-distillation Phase 2; no new Phase 1",
        "phase1_checkpoint": str(source), "phase1_sha256": sha256(source),
        "source_phase": checkpoint["phase"], "source_epoch": checkpoint.get("epoch"),
        "reference_config": str(absolute(args.reference_config)),
        "reference_config_sha256": sha256(absolute(args.reference_config)), "seed": args.seed,
        "phase2_epochs": cfg.num_epochs_phase2, "sprint_epochs": cfg.phase2_sprint_epochs,
        "refine_epochs": cfg.phase2_refine_epochs, "noise": cfg.noise_config,
        "privacy_objective": cfg.privacy_objective,
        "scientific_changes": {"distill_inner_steps": [saved["distill_inner_steps"], 0],
                               "distill_weight": [saved.get("distill_weight"), 0]},
        "optimizer": "strict restore of common Phase-1 optimizer; no silent reset or parameter skipping",
        "output": str(output), "execute": args.execute,
        "warning": "Saved config does not prove historical-code equality. If current code differs from the "
                   "distilled reference, this is a reconstruction experiment, not a clean causal ablation."}
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if not args.execute:
        return
    if not args.confirm_matched_reference:
        p.error("--execute requires --confirm-matched-reference; do not claim an unmatched legacy reconstruction is controlled")
    if cfg.device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no automatic CPU fallback for training")
    if not Path(cfg.dino_model_path).is_file():
        raise FileNotFoundError(cfg.dino_model_path)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Training requires a new directory; use train.py continue for an existing run")
    configure_runtime()
    from val._core.startup import offline_network
    from val.backend import read_only_clip_load
    from val.io_utils import write_json
    with exclusive_run(output), offline_network(True):
        from train import set_seed, save_config, setup_logger, run_training_loop
        from trainer import Trainer
        set_seed(args.seed)
        for folder in (cfg.checkpoint_dir, cfg.log_dir):
            Path(folder).mkdir(parents=True, exist_ok=True)
        with read_only_clip_load():
            trainer = Trainer(cfg)
        trainer.encoder.load_state_dict(checkpoint["encoder_state_dict"], strict=True)
        trainer.decoder.load_state_dict(checkpoint["decoder_state_dict"], strict=True)
        trainer.optimizer_encoder_decoder.load_state_dict(checkpoint["optimizer_encoder_decoder"])
        for name in ("clip_memory_bank", "dino_memory_bank"):
            bank = getattr(trainer, name)
            if bank is not None and name in checkpoint:
                bank.load_state_dict(checkpoint[name])
        trainer.best_loss, trainer.best_loss_phase = float("inf"), None
        trainer.phase2_msg_head_frozen = False
        save_config(str(output / "config.json"), cfg)
        effective = read_json(output / "config.json")
        effective["dino_model_path"] = cfg.dino_model_path
        write_json(output / "config.json", effective)
        write_json(output / "ablation_plan.json", plan)
        log = str(output / "train.log")
        setup_logger(log, cfg)
        train_loader, val_loader = trainer.get_dataloaders()
        run_training_loop(trainer, train_loader, val_loader, cfg, 2, 1, log)


if __name__ == "__main__":
    main()
