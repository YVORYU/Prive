"""Local PyTorch adapter for paper_eval.py; no training or random pretrained weights."""

import hashlib
import io
import os
import platform
import random
import sys
import time
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .revision_utils import sha256_file, stable_seed
from .revision_models import RevisionModels, _delta_e_map
from .downloads import download_missing


def supervised_weight_file(name, weights_dir=None):
    """Resolve exact torchvision V1 weights, downloading missing files."""
    from torchvision.models import ResNet50_Weights, ViT_B_16_Weights
    table = {'resnet50': ResNet50_Weights.IMAGENET1K_V1,
             'vit_b_16': ViT_B_16_Weights.IMAGENET1K_V1}
    if name not in table:
        raise ValueError(f'Unsupported uncalibrated backbone: {name}')
    weights = table[name]
    filename = Path(urlparse(weights.url).path).name
    path = Path(weights_dir) / filename if weights_dir else Path(torch.hub.get_dir()) / 'checkpoints' / filename
    prefix = Path(filename).stem.rsplit('-', 1)[1]
    if not path.is_file():
        download_missing(weights.url, path, hash_prefix=prefix)
    digest = sha256_file(path)
    if not digest.startswith(prefix):
        raise ValueError(f'Incorrect/corrupt official {name} weights: {path}')
    return path, weights, {'weights': 'torchvision IMAGENET1K_V1', 'url': weights.url,
                           'file': str(path.resolve()), 'file_sha256': digest}


def prepare_supervised_weights(names, weights_dir=None):
    result = {}
    for name in names:
        if name in ('resnet50', 'vit_b_16'):
            _, _, info = supervised_weight_file(name, weights_dir)
            result[name] = info
    return result


def state_sha256(module):
    digest = hashlib.sha256()
    for key, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f'{key}:{value.dtype}:{list(value.shape)}'.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def image_from_tensor(value):
    array = ((value.detach()[0].cpu().clamp(-1, 1) + 1) * 127.5).round()
    return Image.fromarray(array.to(torch.uint8).permute(1, 2, 0).numpy())


def save_png(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    image_from_tensor(value).save(temporary, format='PNG')
    os.replace(temporary, path)
    return sha256_file(path)


class Backend:
    def __init__(self, protocol, device, threads):
        self.protocol = protocol
        self.device = torch.device(device)
        if threads:
            torch.set_num_threads(threads)
        # CUDA bicubic backward lacks a deterministic implementation on some versions.
        # Prefer deterministic kernels, but warn rather than abort for unsupported ops.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.seed(protocol['seeds']['refinement'])
        cfg = SimpleNamespace(**protocol['model'])
        cfg.get_msg_clean_ratio = lambda phase, epoch: cfg.msg_clean_ratio_end
        cfg.dino_model_path = protocol['paths']['dino_weights']
        cfg.dino_weight = protocol['refine']['dino_weight']
        cfg.dino_escape_margin_end = protocol['refine']['margin']
        if cfg.dino_weight <= 0:
            raise ValueError('This protocol requires DINOv2 for independent ranking evaluation')
        self.vs = RevisionModels(protocol['paths']['checkpoint'], device=self.device, cfg=cfg)
        for module in (self.vs.encoder, self.vs.decoder, self.vs.content_recognizer,
                       self.vs.dino_model):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        self.models = {}
        self.model_info = {
            'clip': {'name': 'CLIP ViT-B/32', 'state_sha256': state_sha256(self.vs.content_recognizer),
                     'calibrated': True, 'preprocess': {
                         'canonical_cover': 'PIL RGB bilinear resize to model image_size',
                         'input_range': [-1, 1], 'resize': [224, 224], 'mode': 'bilinear',
                         'align_corners': False, 'antialias': False,
                         'mean': [0.481, 0.458, 0.408], 'std': [0.269, 0.261, 0.275]}},
            'dino': {'name': 'DINOv2 ViT-S/14 (timm, img_size=224)',
                     'state_sha256': state_sha256(self.vs.dino_model), 'calibrated': True,
                     'preprocess': {'input_range': [-1, 1], 'resize': [224, 224],
                                    'mode': 'bilinear', 'align_corners': False,
                                    'antialias': False, 'mean': [0.485, 0.456, 0.406],
                                    'std': [0.229, 0.224, 0.225]}}
        }
        self.quant = None
        self.trustmark = None
        self.baselines = {}

    def seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def environment(self):
        packages = {}
        for name in ('torch', 'torchvision', 'timm', 'numpy', 'Pillow', 'clip',
                     'trustmark', 'omegaconf', 'einops', 'huggingface-hub'):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                packages[name] = 'not registered'
        import clip
        clip_path = Path(clip.__file__)
        return {'python': sys.version, 'platform': platform.platform(), 'packages': packages,
                'device': str(self.device), 'cuda_runtime': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else None,
                'gpu_memory_bytes': torch.cuda.get_device_properties(self.device).total_memory
                if self.device.type == 'cuda' else None,
                'torch_threads': torch.get_num_threads(),
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
                'determinism_scope': 'Prefer deterministic kernels; unsupported operations may be nondeterministic. '
                                     'Seeds are fixed; bitwise CUDA reproducibility is not guaranteed.',
                'tf32': False, 'clip_module': str(clip_path),
                'clip_module_sha256': sha256_file(clip_path),
                'clip_source_sha256': {p.name: sha256_file(p) for p in sorted(clip_path.parent.glob('*.py'))},
                'clip_parameter_dtype': str(next(self.vs.content_recognizer.parameters()).dtype),
                'encoder_parameter_dtype': str(next(self.vs.encoder.parameters()).dtype),
                'refinement_noise_layers': self.vs._build_noiser()._layer_names,
                'autocast': False, 'weight_loading': self.vs.weight_load_report,
                'models': self.model_info}

    def tensor(self, path):
        with Image.open(path) as image:
            return self.vs.transform(image.convert('RGB')).unsqueeze(0).to(self.device)

    def message(self, bits):
        return torch.tensor([[int(bit) for bit in bits]], dtype=torch.float32, device=self.device)

    def warmup(self, iterations):
        if not iterations:
            return
        self.seed(12345)
        cover = torch.rand(1, 3, self.vs.cfg.image_size, self.vs.cfg.image_size,
                           device=self.device) * 2 - 1
        message = torch.zeros(1, self.vs.cfg.message_length, device=self.device)
        for _ in range(iterations):
            with torch.no_grad():
                initial = self.vs.encoder(cover, message, phase=2, prv_noise_ratio=0.0)
            self.vs.refine_encoded_image(cover, message, steps=1, verbose=False,
                                        initial_encoding=initial, synchronized_timing=True,
                                        **self.refine_kwargs())
        self.sync()

    def refine_kwargs(self):
        r = self.protocol['refine']
        return {'lr': r['lr'], 'w_privacy': r['w_privacy'], 'w_message': r['w_message'],
                'w_visual': r['w_visual'], 'margin_end': r['margin'], 'prv_budget': r['budget'],
                'chroma_projection': r['chroma_projection'], 'w_de': r['w_de'],
                'de_tau': r['de_tau'], 'log_interval': r['candidate_interval'],
                'refine_mode': r.get('mode', 'clip'), 'min_steps': r.get('min_steps', 0),
                'patience': r.get('patience', 0), 'min_delta': r.get('min_delta', 0.001)}

    def publish(self, cover, message, image_id):
        self.seed(stable_seed(self.protocol['seeds']['refinement'], image_id))
        self.sync()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        with torch.no_grad():
            initial = self.vs.encoder(cover, message, phase=2, prv_noise_ratio=0.0)
        self.sync()
        direct_time = time.perf_counter() - start
        steps = self.protocol['refine']['steps']
        if steps:
            refined, trace = self.vs.refine_encoded_image(
                cover, message, steps=steps, verbose=False, initial_encoding=initial,
                synchronized_timing=True, **self.refine_kwargs())
        else:
            refined, trace = initial[0], {'disabled': True, 'attempted_steps': 0,
                                         'optimizer_updates': 0, 'total_time_sec': 0.0}
        self.sync()
        total = time.perf_counter() - start
        timing = {'direct_encoder_sec': direct_time, 'refinement_sec': trace['total_time_sec'],
                  'total_publication_compute_sec': total,
                  'peak_allocated_cuda_bytes': torch.cuda.max_memory_allocated(self.device)
                  if self.device.type == 'cuda' else None,
                  'includes': 'encoder, refinement initialization, optimization, monitoring and projection',
                  'excludes': 'model loading, warmup, PNG I/O and final evaluation'}
        return initial[0].detach(), refined.detach(), trace, timing

    @torch.no_grad()
    def decode(self, image, message, system='privsteg'):
        if system == 'cover':
            return {'bit_acc': None, 'bit_errors': None, 'perfect_decode': None, 'predicted_message': None}
        if system in ('trustmark', 'wam', 'maskmark'):
            return self.ensure_baseline(system).decode(image, message)
        if system != 'privsteg':
            raise ValueError(f'Unknown receiver system: {system}')
        logits = self.vs.decoder(image)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('Nonfinite PrivSteg decoder logits')
        prediction = logits > 0
        errors = int((prediction != message.bool()).sum())
        return {'bit_acc': 1 - errors / message.numel(), 'bit_errors': errors,
                'perfect_decode': errors == 0,
                'predicted_message': ''.join(str(int(x)) for x in prediction[0].cpu())}

    def ensure_trustmark(self):
        return self.ensure_baseline('trustmark')

    def ensure_baseline(self, name):
        from .revision_baselines import baseline_spec, create_baseline
        baseline_spec(name)
        if not self.protocol.get(name, {}).get('enabled', False):
            raise ValueError(f'Baseline is not enabled in the locked protocol: {name}')
        if not hasattr(self, 'baselines'):
            self.baselines = {}
        if name not in self.baselines:
            self.baselines[name] = create_baseline(name, self)
        if name == 'trustmark':
            self.trustmark = self.baselines[name]
        return self.baselines[name]

    def record_model_identity(self, name, output):
        from .revision_utils import lock_json
        description = self.ensure_baseline(name).description()
        lock_json(Path(output) / (name + '_model.json'), description)
        return description

    def release_baseline(self, name):
        adapter = getattr(self, 'baselines', {}).pop(name, None)
        if adapter is not None:
            close = getattr(adapter, 'close', None)
            if close is not None:
                close()
        if name == 'trustmark':
            self.trustmark = None
        del adapter
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    def close(self):
        for name in list(getattr(self, 'baselines', {})):
            self.release_baseline(name)

    @torch.no_grad()
    def measure(self, image, cover, message, system='privsteg'):
        mse = float((image - cover).square().mean())
        de = _delta_e_map(image, cover)
        clip_cover = self.vs.content_recognizer(cover).float()
        clip_image = self.vs.content_recognizer(image).float()
        dino_cover = self.vs._extract_dino_features_grad(cover).float()
        dino_image = self.vs._extract_dino_features_grad(image).float()
        result = {**self.decode(image, message, system),
                  'clip_sim': float(F.cosine_similarity(clip_cover, clip_image)),
                  'dino_sim': float(F.cosine_similarity(dino_cover, dino_image)),
                  'psnr': 10 * np.log10(4 / mse) if mse else None,
                  'psnr_infinite': mse == 0, 'ssim': 1 - float(self.vs.ssim_loss(cover, image)),
                  'dE_mean': float(de.mean()), 'dE_gt5_ratio': float((de > 5).float().mean()),
                  'total_linf_minus1_1': float((image - cover).abs().max())}
        if not all(np.isfinite(v) for v in result.values() if isinstance(v, (float, int))):
            raise RuntimeError('Nonfinite published-image metric')
        return result

    def ensure_backbone(self, name):
        if name in self.model_info:
            return self.model_info[name]
        from torchvision.models import resnet50, vit_b_16
        path, weights, weight_info = supervised_weight_file(
            name, self.protocol['paths'].get('backbone_weights_dir'))
        model = {'resnet50': resnet50, 'vit_b_16': vit_b_16}[name](weights=None)
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        if name == 'resnet50':
            model.fc = torch.nn.Identity()
        else:
            model.heads = torch.nn.Identity()
        model = model.to(self.device).eval()
        transform = weights.transforms()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.models[name] = (model, transform)
        self.model_info[name] = {'name': name, 'calibrated': False,
                                 **weight_info,
                                 'state_sha256': state_sha256(model),
                                 'preprocess': repr(transform) + '; applied to float [0,1] tensors, without extra uint8 rounding',
                                 'input': 'same canonical 256x256 cover PNG / published PNG'}
        return self.model_info[name]

    @torch.no_grad()
    def tensor_features(self, name, images):
        self.ensure_backbone(name)
        if name == 'clip':
            feature = self.vs.content_recognizer(images)
        elif name == 'dino':
            feature = self.vs._extract_dino_features_grad(images)
        else:
            model, transform = self.models[name]
            feature = model(torch.stack([transform((image + 1) / 2) for image in images])).flatten(1)
        return F.normalize(feature.float(), dim=-1)

    @torch.no_grad()
    def features(self, name, paths, batch_size):
        self.ensure_backbone(name)
        outputs = []
        for start in range(0, len(paths), batch_size):
            selected = paths[start:start + batch_size]
            images = torch.cat([self.tensor(path) for path in selected])
            outputs.append(self.tensor_features(name, images).cpu().numpy())
        result = np.concatenate(outputs)
        if not np.isfinite(result).all() or (np.linalg.norm(result, axis=1) == 0).any():
            raise RuntimeError(f'Invalid features: {name}')
        return result

    @torch.no_grad()
    def trial_metrics(self, image, message, gallery, cover_index):
        from .revision_utils import rank_features
        logits = self.vs.decoder(image)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('Nonfinite PrivSteg decoder logits')
        prediction = logits > 0
        errors = int((prediction != message.bool()).sum())
        features = self.vs.content_recognizer(image).float().cpu().numpy()
        result = rank_features(features, gallery, [cover_index])[0]
        result.update(bit_acc=1 - errors / message.numel(), bit_errors=errors,
                      perfect_decode=errors == 0,
                      predicted_message=''.join(str(int(x)) for x in prediction[0].cpu()),
                      evasion_and_perfect_decode=errors == 0 and result['evasion'],
                      tensor_min=float(image.min()), tensor_max=float(image.max()))
        return result

    @torch.no_grad()
    def all_trial_metrics(self, image, message, galleries, cover_index, system, original, cover=None):
        from .revision_utils import rank_features
        decoding = self.decode(image, message, system)
        result = {'decoding': decoding, 'retrieval': {},
                  'tensor_min': float(image.min()), 'tensor_max': float(image.max()),
                  'pixel_change_max': float((image - original).abs().max()),
                  'pixel_change_mse': float((image - original).square().mean()),
                  'changed_pixel_fraction': float(((image - original).abs() > 1e-7).float().mean())}
        for name, gallery in galleries.items():
            feature = self.tensor_features(name, image).cpu().numpy()
            row = rank_features(feature, gallery, [cover_index], gallery_normalized=True)[0]
            row['evasion_and_perfect_decode'] = (
                bool(decoding['perfect_decode'] and row['evasion']) if system != 'cover' else None)
            result['retrieval'][name] = row
        retrieval = result['retrieval']
        if cover is not None:
            # Visual quality uses the clean carrier, not the pre-channel publication.
            mse = float((image - cover).square().mean())
            de = _delta_e_map(image, cover)
            quality = {'psnr': 10 * np.log10(4 / mse) if mse else None,
                       'psnr_infinite': mse == 0,
                       'ssim': 1 - float(self.vs.ssim_loss(cover, image)),
                       'dE_mean': float(de.mean()), 'dE_gt5_ratio': float((de > 5).float().mean()),
                       'total_linf_minus1_1': float((image - cover).abs().max())}
            for name, key in (('clip', 'clip_sim'), ('dino', 'dino_sim')):
                if name in retrieval:
                    quality[key] = retrieval[name]['sim_to_cover']
                else:
                    extractor = (self.vs.content_recognizer if name == 'clip'
                                 else self.vs._extract_dino_features_grad)
                    quality[key] = float(F.cosine_similarity(extractor(cover).float(),
                                                             extractor(image).float()))
            result['quality'] = quality
        if not all(np.isfinite(value) for metrics in (result, result.get('quality', {}))
                   for value in metrics.values() if isinstance(value, (float, int))):
            raise RuntimeError('Nonfinite channel-trial metric')
        return result

    def channel_parameters(self, name, image_id, trial):
        from ..protocol import CHANNELS
        if name not in CHANNELS:
            raise ValueError(f'Unknown evaluation channel: {name}; jpeg means the training noise, jpeg75 means real JPEG')
        seed = stable_seed(self.protocol['seeds']['channels'], image_id, name, trial)
        rng = np.random.RandomState(seed)
        selected = ['jpeg', 'resize', 'quant'][int(rng.randint(3))] if name == 'mixed' else name
        operations = []
        if selected == 'resize_dct':
            operations = [{'type': 'resize', 'ratio': 0.8}, {'type': 'dct'}]
        elif selected == 'resize_jpeg75':
            operations = [{'type': 'resize', 'ratio': 0.8}, {'type': 'jpeg', 'quality': 75}]
        elif selected == 'jpeg75_resize':
            operations = [{'type': 'jpeg', 'quality': 75}, {'type': 'resize', 'ratio': 0.8}]
        elif selected == 'jpeg':
            operations = [{'type': 'dct'}]
        elif selected.startswith('jpeg'):
            operations = [{'type': 'jpeg', 'quality': int(selected[4:])}]
        elif selected in ('resize08', 'resize12', 'resize'):
            ratio = {'resize08': 0.8, 'resize12': 1.2}.get(selected)
            if ratio is None:
                ratio = float(rng.uniform(0.8, 1.2))
            operations = [{'type': 'resize', 'ratio': ratio}]
        elif selected != 'clean':
            operations = [{'type': selected}]
        for operation in operations:
            if operation['type'] == 'resize':
                size = self.protocol['model']['image_size']
                operation.update(mode='bilinear', align_corners=False, antialias=False,
                                 restore_original_size=True,
                                 intermediate_size=[int(size * operation['ratio'])] * 2,
                                 output_size=[size, size])
            elif operation['type'] == 'jpeg':
                operation.update(subsampling=self.protocol['channels']['jpeg_subsampling'],
                                 optimize=False, progressive=False, implementation='Pillow real JPEG')
            elif operation['type'] == 'quant':
                operation.update(fourier_terms=10, range_mapping='per-image dynamic min/max to [0,255]')
            elif operation['type'] == 'dct':
                operation.update(block_size=8, keep_yuv=[25, 9, 9], standard_jpeg_quality=None,
                                 implementation='noise_layers.jpeg_compression.JpegCompression',
                                 training_token='jpeg')
        return {'seed': seed, 'selected': selected, 'operations': operations}

    @torch.no_grad()
    def apply_channel(self, image, cover, parameters):
        value = image
        for operation in parameters['operations']:
            name = operation['type']
            if name == 'resize':
                shape = value.shape[-2:]
                value = F.interpolate(value, scale_factor=operation['ratio'], mode='bilinear',
                                      align_corners=False, antialias=False)
                value = F.interpolate(value, size=shape, mode='bilinear',
                                      align_corners=False, antialias=False)
            elif name == 'jpeg':
                stream = io.BytesIO()
                image_from_tensor(value).save(stream, format='JPEG', quality=operation['quality'],
                                             subsampling=operation['subsampling'],
                                             optimize=False, progressive=False)
                stream.seek(0)
                with Image.open(stream) as decoded:
                    value = self.vs.transform(decoded.convert('RGB')).unsqueeze(0).to(self.device)
            elif name == 'quant':
                if float(value.max() - value.min()) == 0:
                    raise RuntimeError('Legacy Fourier quantization is undefined for a constant image')
                if self.quant is None:
                    from noise_layers.quantization import Quantization
                    self.quant = Quantization(self.device).to(self.device)
                value = self.quant((value, cover))[0]
            elif name == 'dct':
                if getattr(self, 'dct', None) is None:
                    from noise_layers.jpeg_compression import JpegCompression
                    self.dct = JpegCompression(self.device)
                value = self.dct((value, cover))[0]
            else:
                raise ValueError(f'Unknown channel operation: {name}')
        if not bool(torch.isfinite(value).all()):
            raise RuntimeError('Nonfinite channel output')
        return value
