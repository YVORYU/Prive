"""Pinned MaskMark-D/32 native inference and a disclosed TrustMark-style PGD anchor.

The official module imports all TRAINING distortions, including diffusion and
compression models, even for inference. We remove exactly that unused import
from its AST, retain the original file unchanged, and construct the official
Encoder/Decoder directly. Their state_dict keys match WatermarkModel strictly;
its parameter-free training Noise module is never constructed or substituted.
"""

import ast
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from .revision_assets import SOURCE_COMMITS, validate_baseline_assets
from .revision_baselines import decode_packet, padded_message, publish_external, refine_external
from .revision_wam import _asset_file


SOURCE_COMMIT = SOURCE_COMMITS['maskmark']
NATIVE_BITS = 32
RESOLUTION = 256
JND_FACTOR = 1.3


def _inference_classes(path):
    """Execute inspected official definitions without the unused training graph."""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    removed, retained = 0, []
    for node in tree.body:
        if (isinstance(node, ast.ImportFrom) and node.level == 1 and node.module == 'Noise'
                and [(n.name, n.asname) for n in node.names] == [('Noise', None)]):
            removed += 1
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = ([n.name for n in node.names] if isinstance(node, ast.Import) else [node.module])
            if any(name not in ('torch', 'torch.nn.functional') for name in modules):
                raise ImportError('Uninspected MaskMark inference import; review pinned source before execution')
        retained.append(node)
    if removed != 1:
        raise ValueError('Pinned MaskMark must contain exactly one unused .Noise import')
    tree.body = retained
    namespace = {'__name__': '_privsteg_maskmark_inference', '__file__': str(path)}
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace['Encoder'], namespace['Decoder']


def _build_model(root, manifest):
    from omegaconf import OmegaConf
    if manifest.get('source_commit') != SOURCE_COMMIT:
        raise ValueError('MaskMark requires the pinned official source commit')
    source = _asset_file(root, manifest, 'source/models/Mask_Model.py')
    config_file = _asset_file(root, manifest, manifest['config_path'])
    checkpoint = _asset_file(root, manifest, manifest['checkpoint_path'])
    params = OmegaConf.to_container(OmegaConf.load(config_file), resolve=True)
    expected = {
        'wm_enc_config': {'image_size': 256, 'message_length': 32, 'in_channels': 3,
                          'tp_channels': 3, 'mask_channel': 0, 'channels': 64, 'norm_type': 'group'},
        'wm_dec_config': {'image_size': 256, 'message_length': 32, 'in_channels': 3,
                          'tp_channels': 3, 'mask_channel': 1, 'channels': 128, 'norm_type': 'group'}}
    if params != expected:
        raise ValueError('MaskMark config must exactly select the official D_32bits architecture')
    Encoder, Decoder = _inference_classes(source)
    model = torch.nn.Module()
    model.encoder = Encoder(**params['wm_enc_config'])
    model.decoder = Decoder(**params['wm_dec_config'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not isinstance(state, dict) or not state or not all(
            isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()):
        raise ValueError('MaskMark checkpoint must be a plain tensor state_dict; no guessed unwrapping')
    model.load_state_dict(state, strict=True)
    if any(not bool(torch.isfinite(value).all()) for value in model.state_dict().values()):
        raise ValueError('Nonfinite MaskMark official weights')
    return model


def _check_image(image):
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3 or min(image.shape[-2:]) <= 0:
        raise ValueError('MaskMark expects a single BCHW RGB image')
    if not image.is_floating_point() or not bool(torch.isfinite(image).all()):
        raise ValueError('MaskMark input must be finite floating point')


class MaskMarkAdapter:
    def __init__(self, backend):
        self.backend, self.device = backend, backend.device
        self.config = backend.protocol['maskmark']
        self.message_length = backend.vs.cfg.message_length
        self.capacity, self.use_ecc = NATIVE_BITS, False
        if self.config.get('enabled') is not True or self.config.get('variant') != 'D_32bits':
            raise ValueError('MaskMark adapter requires enabled official D_32bits')
        if not 0 < self.message_length <= self.capacity:
            raise ValueError('MaskMark information message must fit its 32-bit packet')
        self.root, self.manifest = validate_baseline_assets(
            'maskmark', self.config['assets_dir'], variant='D_32bits')
        self.root = Path(self.root).resolve(strict=True)
        self.model = _build_model(self.root, self.manifest).to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def description(self):
        return {
            'system': 'MaskMark-D', 'variant': 'D_32bits', 'source_commit': SOURCE_COMMIT,
            'information_bits': self.message_length, 'native_data_capacity_bits': self.capacity,
            'native_neural_packet_bits': self.capacity,
            'fixed_zero_padding_bits': self.capacity - self.message_length,
            'use_ecc': False, 'ecc_scheme': None,
            'encoder_resolution': RESOLUTION, 'decoder_resolution': RESOLUTION,
            'embedding_scope': 'full image, one message; no externally supplied localization mask',
            'native_encode': 'official Encoder; bilinear 256 input, use_jnd=True, jnd_factor=1.3, '
                             'blue=True; bilinear residual upsample + cover, clamp [-1,1]',
            'native_decode': 'uint8 round/clamp, RGB [-1,1]; torchvision tensor bilinear resize '
                             '256 antialias=True; official predicted hard mask; regression value >0.5',
            'native_training_message_loss': 'MSE on unbounded regression values, NOT native logits',
            'pgd_gradient_decoder': 'same hard-mask forward as native receiver before uint8 rounding; '
                                    'piecewise input gradients through retained pixels only; no mask STE',
            'pgd_message_anchor': 'TrustMark-reference mean BCEWithLogits(raw_regression-0.5, '
                                  'information bits only), unit-temperature threshold-centered score; '
                                  'an optimization surrogate, not native logits/probabilities or native training MSE',
            'message_anchor_scale_caveat': 'Fixed link is disclosed, not fitted on the final test set. '
                                          'Equal BCE weights do not prove equal decoder gradient magnitudes.',
            'inference_loader': 'AST removes only unused .Noise training import; official Encoder/Decoder '
                                'definitions unchanged; strict whole encoder+decoder state_dict; no source edits',
            'code_license': 'MIT',
            'weights_license': 'Review preserved official Hugging Face model card/notices; '
                               'source MIT alone is not a separate checkpoint license assertion',
            'assets': self.manifest,
            'rate_comparison': 'same independent information load, NOT equal native packet/architecture',
            'pgd_budget_reference': 'additional residual about native MaskMark output, not total cover distortion'}

    def packet(self, message):
        if message.shape != (1, self.message_length):
            raise ValueError('MaskMark message must be batch 1 with the configured information length')
        return padded_message(message, self.capacity).to(self.device)

    @torch.no_grad()
    def encode(self, cover, message):
        _check_image(cover)
        if bool((cover.abs() > 1.000001).any()):
            raise ValueError('MaskMark canonical encoder input must be in [-1,1]')
        packet = self.packet(message)
        events = {}
        def before(module, args):
            self.backend.sync()
            events['start'] = time.perf_counter()
        def after(module, args, output):
            self.backend.sync()
            events['neural'] = time.perf_counter() - events['start']
        pre = self.model.encoder.register_forward_pre_hook(before)
        post = self.model.encoder.register_forward_hook(after)
        self.backend.sync()
        started = time.perf_counter()
        try:
            small = F.interpolate(cover, size=(RESOLUTION,) * 2, mode='bilinear', align_corners=False)
            encoded = self.model.encoder(small, packet, use_jnd=True, jnd_factor=JND_FACTOR, blue=True)
            if encoded.shape != small.shape or not bool(torch.isfinite(encoded).all()):
                raise RuntimeError('MaskMark encoder returned an invalid image')
            residual = F.interpolate(encoded - small, size=cover.shape[-2:],
                                     mode='bilinear', align_corners=False)
            direct = (cover + residual).clamp(-1, 1)
        finally:
            pre.remove()
            post.remove()
        self.backend.sync()
        elapsed = time.perf_counter() - started
        if 'neural' not in events:
            raise RuntimeError('MaskMark native encoder timing hook did not run')
        return direct, {'direct_encoder_sec': events['neural'], 'native_encode_pipeline_sec': elapsed,
                        'encoder_scope': 'official neural encoder forward including JND',
                        'native_pipeline_scope': 'tensor resize, neural encode/JND, residual resize, add/clamp'}

    def _outputs(self, image, native=False):
        _check_image(image)
        image = image.clamp(-1, 1)
        if native:
            from .revision_backend import image_from_tensor
            image = TF.to_tensor(image_from_tensor(image)).unsqueeze(0).to(self.device) * 2 - 1
        image = TF.resize(image, [RESOLUTION, RESOLUTION], antialias=True)
        raw, mask = self.model.decoder(image)  # Never supply the true/full mask to the receiver.
        if raw.shape != (1, self.capacity) or mask.ndim != 4 or mask.shape[0] != 1:
            raise RuntimeError('MaskMark native decoder returned incorrect shapes')
        if not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(mask).all()):
            raise RuntimeError('Nonfinite MaskMark decoder output')
        return raw, mask

    @torch.no_grad()
    def decode(self, image, message):
        packet = self.packet(message)
        raw, mask = self._outputs(image, native=True)
        result = decode_packet(raw > .5, message, packet)
        fraction = float((mask > .5).any(dim=1).float().mean())
        result.update(native_mask_fraction=fraction, native_mask_empty=fraction == 0.)
        return result

    def message_loss(self, image, message):
        self.packet(message)
        raw, _ = self._outputs(image)
        # Match the existing WAM threshold-centered BCE convention, not an
        # undocumented claim that an MSE-trained output is a native logit.
        return F.binary_cross_entropy_with_logits(raw[:, :self.message_length] - .5, message)

    def warmup(self, iterations):
        if not iterations:
            return
        cover = torch.zeros(1, 3, self.backend.vs.cfg.image_size,
                            self.backend.vs.cfg.image_size, device=self.device)
        message = torch.zeros(1, self.message_length, device=self.device)
        for _ in range(iterations):
            direct, _ = self.encode(cover, message)
            self.refine(direct, cover, message, steps=1)
        self.backend.sync()

    def refine(self, direct, cover, message, steps=None):
        return refine_external(self, direct, cover, message, steps=steps)

    def publish(self, cover, message, image_id):
        return publish_external(self, cover, message, image_id)
