"""Parameter disclosure for reviewer R3.6; no extra model runs."""


def reviewer_channel_text(channels):
    names = channels["names"]
    samples = channels["random_samples"]
    qualities = sorted({int(name[4:]) for name in names
                        if name.startswith("jpeg") and name[4:].isdigit()}
                       | ({75} if "resize_jpeg75" in names or "jpeg75_resize" in names else set()))
    real_jpeg = (
        "- Optional actual JPEG: explicitly selected Q values={}, subsampling={} "
        "(2 means 4:2:0), Pillow encode/decode, optimize=False, progressive=False."
        .format(qualities, channels["jpeg_subsampling"]) if qualities else
        "- Actual JPEG encode/decode is NOT selected. No JPEG quality factor such as "
        "Q75 is assigned to the training JPEG noise.")
    compositions = []
    if "resize_dct" in names:
        compositions.append(
            "- Ordered composition (`resize_dct`): published PNG -> 0.8x bilinear resize "
            "(256 -> 204) -> bilinear restore (204 -> 256) -> DCT truncation approximation. "
            "The DCT operation uses RGB-to-YUV, 8x8 blocks, retains 25/9/9 coefficients "
            "for Y/U/V, then IDCT and RGB reconstruction. It has NO standard JPEG quality "
            "factor and is NOT actual JPEG compression.")
    if "resize_jpeg75" in names:
        compositions.append("- Ordered composition (`resize_jpeg75`): published PNG -> "
                            "0.8x bilinear resize -> restore -> actual JPEG Q75 encode/decode.")
    if "jpeg75_resize" in names:
        compositions.append("- Ordered composition (`jpeg75_resize`): published PNG -> "
                            "actual JPEG Q75 encode/decode -> 0.8x bilinear resize -> restore.")
    return """## Reviewer R3.6: channel specification

- Selected conditions: {names}. Clean published-PNG metrics are already in the
  main comparison; clean is not an additional distorted-channel trial.
- The training token `jpeg` uses noise_layers.jpeg_compression.JpegCompression:
  RGB-to-YUV, 8x8 block DCT, 25/9/9 retained Y/U/V coefficients, IDCT and RGB
  reconstruction. This is the SAME noise layer as training `jpeg`, not Pillow
  JPEG encoding, with NO standard JPEG quality factor. There is no extra
  standalone `dct` condition duplicating this `jpeg` measurement.
{real_jpeg}
- Independent resize: scale s ~ Uniform[0.8,1.2), then restore 256x256;
  PyTorch bilinear interpolation in BOTH passes, align_corners=False,
  antialias=False. Intermediate sides are floor(256*s). Each image has {samples}
  resize trial(s) (default eight). Deterministic jpeg and quant are computed
  once: repeating the SAME deterministic transform eight times yields identical
  per-image metrics, not eight independent samples. The named composition is once.
- Fourier-rounding quantization: per-image dynamic min/max normalization to
  [0,255], clamp, t + sum(k=1..10)[(-1)^k/(pi*k)*sin(2*pi*k*t)],
  then dynamic min/max normalization back to the original image range.
  The normalized-domain nominal step is 1 (256 nominal levels). This is NOT
  standard fixed-range uint8 rounding; PNG storage quantization is separate.
- Generation: each selected independent condition starts from the SAME reloaded
  published PNG, never from another condition's output. There is no serial
  JPEG-resize-quant chain hidden inside a single independent-condition trial.
  The default expression `jpeg+resize(0.8,1.2)+quant` names THREE SEPARATE
  evaluation conditions, not a random-one-of-three or serial evaluation.
  These per-channel estimates are NOT the paper's mean of eight random
  one-of-three mixture draws and must not be compared as the same aggregate.
  Channel seed={seed}; trial seed is stable_seed(seed, image_id, channel, trial);
  resize uses numpy.random.RandomState(trial_seed).uniform(0.8,1.2). The image
  ID is fingerprint(relative_path)[:20]. Parameters are paired across all
  systems and saved for every trial.
{compositions}
- Each selected composition has one trial per image; the intermediate tensor
  feeds the next operation. The default is resize -> DCT only, not a randomized
  order or an exhaustive test of all orders/re-encoding platforms.
- The optimization noiser is explicitly configured in model.noise_config. In
  `jpeg+resize(0.8,1.2)+quant`, `+` denotes uniform selection of ONE of the three
  layers per forward pass, not concatenation. Its `jpeg` token and the standalone
  evaluation `jpeg` condition now use the SAME JpegCompression implementation.
  Existing training and refinement objectives are unchanged. External paper PGD remains
  CLIP-only and does not introduce a noisy decoder loss.
- Report actual decoding accuracy and all selected backbone rankings after each independent
  condition and after the composition; retain failed decoding trials. Average
  repeated trials within image first, then across images. Whether successive
  transformations worsen results must be answered from the NEW measured table,
  not assumed from the transform definitions or filled from historical runs.
- Each backbone is evaluated separately: evasion means its cover rank exceeds
  one, with failed decoding retained in the denominator. ResNet-50 and ViT-B/16
  measure transfer only; four evaluation backbones do not mean four objectives.
""".format(names=", ".join(names), real_jpeg=real_jpeg, compositions="\n".join(compositions),
           samples=samples, seed=channels["seed"])
