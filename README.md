# PrivSteg

**Privacy-preserving deep image steganography.** PrivSteg embeds a 30-bit binary message into an
image while shifting the encoded image away from its cover in CLIP and DINOv2 feature space, so a
content-based image retrieval (CBIR) system can no longer link a published image back to its
source photograph.

Paper: *PrivSteg: Feature-Space Evasion for Deep Image Steganography against Content-Based Image
Retrieval* (Signal Processing: Image Communication).

## How it works

- **Dual-residual encoder** — a message head (`msg_head`) and a privacy head (`prv_head`) produce
  separate, budgeted residuals, so payload embedding and privacy evasion do not compete for one
  capacity budget.
- **Independent privacy branch** — `prv_trunk` uses dilated convolutions (rates 1/3/9/27, 81×81
  receptive field) on the cover image, bypassing the shared trunk that is trained only for the
  message objective and frozen in Phase 2.
- **Low-pass + texture-aware residual** — the privacy residual is constrained to a 96×96 field
  before bicubic upsampling (removes high-frequency stripes structurally) and weighted by a
  quantile-normalised texture mask.
- **Escape + directed redirection** — quadratic-hinge escape in CLIP and DINOv2 feature space,
  plus memory-bank hard-negative redirection so an escaped image does not land next to another
  sensitive image.
- **Two-phase training** — Phase 1 learns message embedding and channel robustness; Phase 2
  (Sprint → Balance → Refine) adds the privacy objective with inner-loop distillation, which
  transfers per-image escape directions into a single forward pass.
- **Publication-time refinement** — the evaluation pipeline can refine a 96×96 residual field per
  image under a 100% bit-accuracy gate and apply a gated low-frequency chroma projection.

## Repository layout

```
PrivSteg/
├── config.py                 # Hyperparameters, loss weights and schedules
├── train.py                  # Training CLI (new / continue)
├── trainer.py                # Trainer: freezing, distillation, recovery, memory banks
├── noise_argparser.py        # Parser for noise-layer strings
├── requirements.txt          # Python dependencies (training + evaluation)
├── models/
│   ├── encoder.py            # Dual-residual encoder (+ prv_trunk)
│   ├── decoder.py            # Message decoder
│   ├── content_recognizer.py # Frozen CLIP feature extractor
│   └── revision_baselines/   # Third-party WAM / MaskMark sources for comparison
├── losses/                   # SSIM loss and CLIP/DINOv2 escape-redirection loss
├── noise_layers/             # JPEG, resize, quantization, crop and dropout layers
├── data/                     # Dataset: recursive image loading + random messages
└── val/                      # Paper-reference evaluation and reports
    ├── paper_eval.py         # Main evaluation entry point
    ├── paper_protocol.json   # Protocol defaults (models, channels, refinement)
    └── README.md             # Evaluation protocol details (Chinese)
```

## Installation

Python ≥ 3.8 and PyTorch ≥ 2.0 are required.

```bash
git clone git@github.com:YVORYU/Prive.git PrivSteg
cd PrivSteg
pip install -r requirements.txt
```

`requirements.txt` covers training and evaluation (`val/requirements.txt` is the evaluation-only
subset). CLIP is not on PyPI, so it is installed from source:

```bash
pip install git+https://github.com/openai/CLIP.git
```

The DINOv2 ViT-S/14 weights are expected at `models/dinov2_vits14_pretrain.pth`. If the file is
missing, training warns and falls back to random initialisation; download the official Meta
weights for meaningful runs. Trained checkpoints are not stored in git — see the
[releases](https://github.com/YVORYU/Prive/releases) page.

## Data

Images are loaded recursively from the dataset root:

```
dataset/
├── train/    # training images
└── val/      # validation images
```

`.png`, `.jpg`, `.jpeg` and `.bmp` are supported. The paper uses MS COCO and CelebA, which must be
downloaded from their original sources.

## Training

```bash
# Train from scratch (deep-escape recipe is the default)
python train.py new --data-dir ./dataset --name my_experiment

# Warm-start from an existing checkpoint (weights only; this run's schedule applies)
python train.py new --data-dir ./dataset --name warm \
  --continue-from-folder ./experiments/my_experiment

# Resume an interrupted run (keeps epoch numbers)
python train.py continue --folder ./experiments/my_experiment

# CPU smoke test
python train.py new --data-dir ./dataset --name smoke \
  --epochs-phase1 1 --epochs-phase2 0 --batch-size 1 --num-workers 0
```

Common flags: `--size 256`, `--message 30`, `--epochs-phase1 150`, `--epochs-phase2 100`,
`--sprint-epochs 40`, `--refine-epochs 30`, `--prv-budget 0.08`, `--privacy-margin-end 0.50`,
`--distill-steps 10`, `--noise "jpeg+resize(0.8,1.2)+quant"`.

Training writes to `experiments/<name>/`:

```
config.json, train.log, checkpoints/ (latest, best, periodic), tensorboard/
```

The Phase 2 best checkpoint minimises `clip_sim + dino_sim` subject to bit accuracy ≥ 0.90.

## Evaluation

```bash
# Full paper-reference evaluation (writes to a new output directory)
python -B val/paper_eval.py -c other/checkpoint_best.pth --device cuda -o results/run_01

# Preview protocol and combinations without loading models
python -B val/paper_eval.py --dry-run

# Regenerate the report from an existing run
python -B val/paper_eval.py --report-only -o results/run_01
```

The default protocol evaluates 1000 test queries against a 1000-image gallery using 30
independent message bits, four retrieval backbones (CLIP, DINOv2, ResNet-50, ViT-B/16) and the
stages `encode`, `trustmark`, `wam`, `maskmark`, `retrieval`, `channels`, `ablations`, `report`.
Use `--stages`, `--systems`, `--skip-reviewer-suite` or `--num-images` to reduce a run. Each
checkpoint needs a fresh output directory. See [`val/README.md`](val/README.md) for the exact
channel, refinement and statistical protocol.

## Key configuration

| Parameter | Default | Meaning |
| --- | --- | --- |
| `image_size` | 256 | Image size |
| `message_length` | 30 | Embedded message bits |
| `msg_budget` / `prv_budget` | 0.04 / 0.08 | Residual amplitude budgets |
| `prv_lowres_size` | 96 | Low-resolution constraint for the privacy residual |
| `privacy_margin_end` | 0.50 | Final CLIP escape margin |
| `dino_escape_margin_end` | 0.20 | Final DINOv2 escape margin |
| `phase2_sprint_epochs` / `phase2_refine_epochs` | 40 / 30 | Phase 2 stage lengths |
| `distill_inner_steps` / `distill_weight` | 10 / 25.0 | Inner-loop distillation |
| `noise_config` | `jpeg+resize(0.8,1.2)+quant` | Training channel simulation |

## Scope

Evasion is calibrated against two frozen white-box encoders (CLIP ViT-B/32 and DINOv2 ViT-S/14);
it is not a guarantee against arbitrary retrieval backbones. Adversarial steganalysis is outside
the scope of this release.
