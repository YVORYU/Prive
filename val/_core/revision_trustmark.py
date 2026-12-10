"""TrustMark comparison adapter, not a second evaluation CLI.

Default: the same information message as PrivSteg, padded to TrustMark's fixed
100 neural bits, ECC disabled. This is information-load matched, NOT a newly
trained 30-output-bit TrustMark or a claim of identical native coded rates.
"""

import hashlib
import importlib
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from losses.advanced_privacy_loss import FeatureRedirectionLoss
from .revision_models import (_delta_e_map, _project_out_chroma_lowfreq,
                             joint_escape_loss, joint_target_reached,
                             joint_candidate_score, RefinementStagnation)
from .revision_utils import sha256_file


def padded_information(message, capacity):
    if not message or any(bit not in '01' for bit in message) or len(message) > capacity:
        raise ValueError('Information message must be binary and fit the native packet')
    return message + '0' * (capacity - len(message))


class TrustMarkAdapter:
    def __init__(self, backend):
        try:
            from trustmark import TrustMark
        except ImportError as error:
            raise ImportError('TrustMark comparison requires `pip install trustmark`; '
                              'or explicitly use --skip-trustmark for a PrivSteg-only run') from error
        self.backend, self.device = backend, backend.device
        self.config = backend.protocol['trustmark']
        self.message_length = backend.vs.cfg.message_length
        self.use_ecc = self.config['use_ecc']
        self.tm = TrustMark(use_ECC=self.use_ecc, verbose=False, secret_len=100,
                            device=str(self.device), model_type=self.config['model'],
                            encoding_type=TrustMark.Encoding.BCH_5, loadRemover=False,
                            loadBBoxDetector=False)
        if self.tm.encoder is None or self.tm.decoder is None:
            raise RuntimeError('TrustMark weights were not loaded; check its download/cache permissions')
        self.capacity = self.tm.schemaCapacity()
        if self.message_length > self.capacity:
            raise ValueError('PrivSteg information length exceeds TrustMark capacity')
        module = importlib.import_module('trustmark.trustmark')
        folder = Path(module.__file__).parent
        self.files = [folder / 'models' / name for name in (
            f'trustmark_{self.config["model"]}.yaml',
            f'encoder_{self.config["model"]}.ckpt', f'decoder_{self.config["model"]}.ckpt')]
        for path in self.files:
            if hashlib.md5(path.read_bytes()).hexdigest() != module.MODEL_CHECKSUMS[path.name]:
                raise RuntimeError(f'TrustMark official weight/config checksum failed: {path}')
        # Its public loader is non-strict. Recheck the actual encoder/decoder
        # subnetworks strictly, ignoring only unused training/other-network keys.
        for name, network in (('encoder', self.tm.encoder.encoder), ('decoder', self.tm.decoder.decoder)):
            path = folder / 'models' / f'{name}_{self.config["model"]}.ckpt'
            state = torch.load(path, map_location='cpu', weights_only=False)
            state = state.get('state_dict', state)
            relevant = {key[len(name) + 1:]: value for key, value in state.items()
                        if key.startswith(name + '.')}
            network.load_state_dict(relevant, strict=True)
        for network in (self.tm.encoder, self.tm.decoder):
            network.eval()
            for parameter in network.parameters():
                parameter.requires_grad_(False)
        self.to_tensor = transforms.ToTensor()
        self.to_native_tensor = transforms.Compose([
            transforms.Resize((self.tm.model_resolution_dec,) * 2), transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3)])

    def description(self):
        try:
            version = metadata.version('trustmark')
        except metadata.PackageNotFoundError:
            version = 'not registered'
        return {'system': 'TrustMark', 'package_version': version, 'variant': self.config['model'],
                'information_bits': self.message_length, 'native_data_capacity_bits': self.capacity,
                'fixed_zero_padding_bits': self.capacity - self.message_length,
                'native_neural_packet_bits': 100, 'use_ecc': self.use_ecc,
                'ecc_scheme': 'BCH_5' if self.use_ecc else None,
                'encoder_resolution': self.tm.model_resolution_enc,
                'decoder_resolution': self.tm.model_resolution_dec,
                'encoder_parameter_dtype': str(next(self.tm.encoder.parameters()).dtype),
                'decoder_parameter_dtype': str(next(self.tm.decoder.parameters()).dtype),
                'native_encode': 'public TrustMark.encode, binary mode, strength=1, full image',
                'native_decode': 'uint8 round; PIL bilinear native decode resolution; first information bits',
                'pgd_gradient_decoder': 'bilinear tensor resize, antialias=True; BCE on information bits only',
                'pgd_message_anchor': 'mean BCEWithLogits(native logits, information bits only)',
                'primary_decode': 'raw information bits before ECC; ECC result separate',
                'weights': {p.name: sha256_file(p) for p in self.files},
                'source_sha256': {p.name: sha256_file(p) for p in sorted(self.files[0].parent.parent.glob('*.py'))},
                'rate_comparison': 'same independent information bits; NOT equal native packet size/architecture',
                'pgd_constraints': 'same low-resolution field/tanh budget/texture mask and objective weights as PrivSteg',
                'pgd_budget_reference': 'additional residual about native TrustMark output, not total cover distortion'}

    def packet(self, message):
        bits = ''.join(str(int(x)) for x in message[0].detach().cpu())
        padded = padded_information(bits, self.capacity)
        if self.use_ecc:
            packet = self.tm.ecc.encode_binary([padded])[0]
        else:
            packet = np.asarray([int(x) for x in padded], dtype=np.float32)
        return bits, padded, ''.join(str(int(x)) for x in packet)

    def logits(self, image):
        resized = F.interpolate(image, size=(self.tm.model_resolution_dec,) * 2,
                                mode='bilinear', align_corners=False, antialias=True)
        return self.tm.decoder.decoder(resized)

    def message_loss(self, image, message):
        return F.binary_cross_entropy_with_logits(
            self.logits(image)[:, :self.message_length], message)

    @torch.no_grad()
    def decode(self, image, message):
        from .revision_backend import image_from_tensor
        pil = image_from_tensor(image)
        native = self.to_native_tensor(pil).unsqueeze(0).to(self.device)
        logits = self.tm.decoder.decoder(native)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('Nonfinite TrustMark decoder logits')
        raw = logits > 0
        predicted = raw[:, :self.message_length]
        errors = int((predicted != message.bool()).sum())
        truth, _, packet = self.packet(message)
        packet_errors = sum(a != b for a, b in zip(packet, ''.join(str(int(x)) for x in raw[0].cpu())))
        result = {'bit_acc': 1 - errors / self.message_length, 'bit_errors': errors,
                  'perfect_decode': errors == 0,
                  'predicted_message': ''.join(str(int(x)) for x in predicted[0].cpu()),
                   'native_packet_bit_acc': 1 - packet_errors / 100,
                   'native_packet_perfect': packet_errors == 0,
                  'ecc_detected': None, 'ecc_information_bit_acc': None,
                  'ecc_information_perfect': None}
        if self.use_ecc:
            decoded, detected, _ = self.tm.ecc.decode_bitstream(raw.cpu().numpy(), MODE='binary')[0]
            same = sum(a == b for a, b in zip(truth, decoded[:self.message_length]))
            result.update(ecc_detected=bool(detected),
                          ecc_information_bit_acc=same / self.message_length,
                          ecc_information_perfect=bool(detected and decoded[:self.message_length] == truth))
        return result

    def feasible(self, metrics):
        return metrics['perfect_decode'] and (not self.use_ecc or metrics['ecc_information_perfect'])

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

    @torch.no_grad()
    def encode(self, cover, message):
        from .revision_backend import image_from_tensor
        _, padded, _ = self.packet(message)
        events = {}

        def before(module, args):
            self.backend.sync()
            events['start'] = time.perf_counter()

        def after(module, args, output):
            self.backend.sync()
            events['encoder_sec'] = time.perf_counter() - events['start']

        pre = self.tm.encoder.register_forward_pre_hook(before)
        post = self.tm.encoder.register_forward_hook(after)
        self.backend.sync()
        started = time.perf_counter()
        try:
            pil = self.tm.encode(image_from_tensor(cover), padded, MODE='binary')
        finally:
            pre.remove()
            post.remove()
        direct = self.to_tensor(pil).unsqueeze(0).to(self.device) * 2 - 1
        self.backend.sync()
        elapsed = time.perf_counter() - started
        if 'encoder_sec' not in events:
            raise RuntimeError('TrustMark native encoder hook did not run')
        return direct, {'direct_encoder_sec': events['encoder_sec'], 'native_encode_pipeline_sec': elapsed,
                        'encoder_scope': 'native neural forward only',
                        'native_pipeline_scope': 'preprocessing, neural encode, native merge/feather/uint8 conversion'}

    def refine(self, direct, cover, message, steps=None):
        from .revision_baselines import refine_external
        # Resolve these names on each call to preserve this module's patch seams.
        components = {
            'FeatureRedirectionLoss': FeatureRedirectionLoss,
            '_delta_e_map': _delta_e_map,
            '_project_out_chroma_lowfreq': _project_out_chroma_lowfreq,
            'joint_escape_loss': joint_escape_loss,
            'joint_target_reached': joint_target_reached,
            'joint_candidate_score': joint_candidate_score,
            'RefinementStagnation': RefinementStagnation,
        }
        return refine_external(self, direct, cover, message, steps=steps, components=components)

    def publish(self, cover, message, image_id):
        from .revision_baselines import publish_external
        return publish_external(self, cover, message, image_id)
