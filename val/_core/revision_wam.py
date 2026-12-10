"""Offline WAM adapter for revision_eval; not another evaluation entry point.

Pinned implementation: facebookresearch/watermark-anything at
2c08af04d037d5667c02f6ddebbda9ff04581c3e.  Code is MIT; the original
COCO weights are CC-BY-NC, whereas the newer MIT/SA-1B weights are MIT.
The manifest must identify the variant; this adapter never fetches assets.
"""

import __future__
import contextlib
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image


SOURCE_COMMIT = '2c08af04d037d5667c02f6ddebbda9ff04581c3e'
NATIVE_BITS = 32
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def _inside(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _asset_file(root, manifest, relative):
    """Check referenced files again before reading/importing; no path escape."""
    if not isinstance(relative, str) or not relative or '\\' in relative:
        raise ValueError('WAM asset paths must be nonempty relative POSIX paths')
    path = root / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('WAM asset path escapes its root')
    resolved = path.resolve(strict=True)
    if not _inside(resolved, root.resolve()) or not resolved.is_file():
        raise ValueError('WAM asset path escapes its root or is not a file')
    entries = {entry['path']: entry['sha256'] for entry in manifest['files']}
    if relative not in entries:
        raise ValueError(f'WAM asset is not hashed in manifest: {relative}')
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    if digest != entries[relative]:
        raise ValueError(f'WAM asset hash mismatch: {relative}')
    return resolved


def _check_source_modules(source, root, manifest):
    """Reject preloaded/site-installed WAM and untracked imported Python files."""
    package = source / 'watermark_anything'
    for name, module in tuple(sys.modules.items()):
        if name != 'watermark_anything' and not name.startswith('watermark_anything.'):
            continue
        filename = getattr(module, '__file__', None)
        locations = list(getattr(module, '__path__', ()))
        if filename:
            path = Path(filename).resolve()
            if not _inside(path, package):
                raise ImportError(f'WAM source import collision: {name} from {path}')
            _asset_file(root, manifest, path.relative_to(root).as_posix())
        elif not locations:
            raise ImportError(f'WAM module has no verifiable source: {name}')
        for location in locations:
            if not _inside(Path(location).resolve(), package):
                raise ImportError(f'WAM package path is outside validated source: {name}')


@contextlib.contextmanager
def _postponed_annotation_imports(source, root, manifest):
    """Python 3.8 bridge for upstream tuple[int]/list[int] annotations.

    Only annotation evaluation is postponed, using Python's own future compiler
    flag. Numerical statements/definitions are unchanged, cached source bytes
    remain untouched, and every imported Python file is rehashed BEFORE exec.
    Never read/write bytecode caches or intercept non-WAM packages.
    """
    class VerifiedLoader(importlib.abc.Loader):
        def __init__(self, filename):
            self.filename = filename

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            path = Path(self.filename).resolve(strict=True)
            if not _inside(path, source / 'watermark_anything'):
                raise ImportError('WAM compatibility import escaped the validated package')
            path = _asset_file(root, manifest, path.relative_to(root).as_posix())
            code = compile(path.read_bytes(), str(path), 'exec',
                           flags=__future__.annotations.compiler_flag, dont_inherit=True)
            exec(code, module.__dict__)

    class VerifiedFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != 'watermark_anything' and not fullname.startswith('watermark_anything.'):
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is not None and spec.origin is None and spec.submodule_search_locations:
                # Upstream's root is a PEP 420 namespace, without __init__.py.
                # Namespace directories execute no code; their child modules
                # are still verified by the loader before execution.
                if not all(_inside(Path(p).resolve(), source / 'watermark_anything')
                           for p in spec.submodule_search_locations):
                    raise ImportError('WAM namespace escaped the validated package')
                return spec
            if spec is None or spec.origin is None or not spec.origin.endswith('.py'):
                raise ImportError(f'WAM requires verifiable Python source: {fullname}')
            spec.loader = VerifiedLoader(spec.origin)
            return spec

    finder = VerifiedFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)


def _official_components(root, manifest):
    """Import only the validated local source, not notebook/scikit-learn helpers."""
    source = (root / 'source').resolve(strict=True)
    if not _inside(source, root) or not source.is_dir():
        raise ValueError('WAM source must be an in-root directory')
    _check_source_modules(source, root, manifest)
    # Fail before importing if the required module itself is absent/unhashed.
    for relative in ('models/__init__.py', 'models/embedder.py', 'models/extractor.py',
                     'models/wam.py', 'augmentation/augmenter.py', 'modules/jnd.py',
                     'data/transforms.py', 'data/metrics.py'):
        _asset_file(root, manifest, 'source/watermark_anything/' + relative)
    # Keep the verified asset tree read-only: importing must not add unmanifested
    # bytecode artifacts that would invalidate all-files-hashed resume checks.
    previous_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source))
    try:
        compatibility = (_postponed_annotation_imports(source, root, manifest)
                         if sys.version_info < (3, 9) else contextlib.nullcontext())
        with compatibility:
            models = importlib.import_module('watermark_anything.models')
            augmenter = importlib.import_module('watermark_anything.augmentation.augmenter')
            jnd = importlib.import_module('watermark_anything.modules.jnd')
            transforms = importlib.import_module('watermark_anything.data.transforms')
            metrics = importlib.import_module('watermark_anything.data.metrics')
        _check_source_modules(source, root, manifest)
    finally:
        sys.path.remove(str(source))
        sys.dont_write_bytecode = previous_bytecode
    return models, augmenter.Augmenter, jnd.JND, transforms, metrics.msg_predict_inference


def _build_model(root, manifest):
    """Minimal equivalent of the pinned notebooks.inference_utils loader.

    Unlike that loader, a missing checkpoint or broken JND is fatal.  The whole
    raw state dict is loaded strictly, without permissive prefix/key filtering.
    """
    if manifest.get('source_commit') != SOURCE_COMMIT or manifest.get('source_dir') != 'source':
        raise ValueError('WAM requires the pinned source commit and source directory')
    params_path = _asset_file(root, manifest, manifest['config_path'])
    checkpoint_path = _asset_file(root, manifest, manifest['checkpoint_path'])
    params = json.loads(params_path.read_text(encoding='utf-8'))
    expected = {'nbits': 32, 'img_size': 256, 'img_size_extractor': 256,
                'embedder_model': 'vae_small', 'extractor_model': 'sam_base',
                'attenuation': 'jnd_1_3_blue', 'scaling_w': 2.0, 'scaling_i': 1.0}
    if any(params.get(key) != value for key, value in expected.items()):
        raise ValueError('WAM params must select 32-bit 256px vae_small/sam_base, '
                         'jnd_1_3_blue, scaling_w=2/scaling_i=1')
    config_files = {}
    for key in ('embedder_config', 'extractor_config', 'augmentation_config', 'attenuation_config'):
        value = params.get(key)
        if not isinstance(value, str) or Path(value).is_absolute() or '..' in Path(value).parts:
            raise ValueError(f'Invalid WAM config path: {key}')
        config_files[key] = _asset_file(root, manifest, 'source/' + value)
    models, Augmenter, JND, transforms, aggregate = _official_components(root, manifest)
    try:
        from omegaconf import OmegaConf
    except ImportError as error:
        raise ImportError('WAM requires its already-installed official dependencies, including omegaconf; '
                          'no dependency or weight is installed/downloaded automatically') from error
    cfgs = {key: OmegaConf.load(path) for key, path in config_files.items()}
    embedder = models.build_embedder(params['embedder_model'],
                                    cfgs['embedder_config'][params['embedder_model']], params['nbits'])
    extractor_cfg = cfgs['extractor_config']
    detector = models.build_extractor(extractor_cfg.model, extractor_cfg[params['extractor_model']],
                                     params['img_size'], params['nbits'])
    augmenter = Augmenter(**cfgs['augmentation_config'])
    attenuation = JND(**cfgs['attenuation_config'][params['attenuation']],
                      preprocess=transforms.unnormalize_img, postprocess=transforms.normalize_img)
    if attenuation is None or not isinstance(attenuation, JND):
        raise RuntimeError('WAM requires the configured JND attenuation, never None')
    model = models.Wam(embedder, detector, augmenter, attenuation,
                       params['scaling_w'], params['scaling_i'])
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    if model.attenuation is None:
        raise RuntimeError('WAM JND attenuation was not retained by the model')
    _check_source_modules((root / 'source').resolve(), root, manifest)
    return model, transforms, aggregate, params


def _check_image(image, check_range=True):
    if image.ndim != 4 or image.shape[1] != 3 or min(image.shape) <= 0:
        raise ValueError('WAM expects nonempty BCHW RGB images')
    if not image.is_floating_point() or not bool(torch.isfinite(image).all()):
        raise ValueError('WAM expects finite floating-point images')
    if check_range and (bool((image < -1.000001).any()) or bool((image > 1.000001).any())):
        raise ValueError('WAM canonical image range is [-1, 1]')


def normalize_canonical(image):
    """Differentiable [-1,1] -> [0,1] -> official ImageNet normalization."""
    mean = image.new_tensor(IMAGE_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(IMAGE_STD).view(1, 3, 1, 1)
    return ((image + 1) * 0.5 - mean) / std


def native_message(raw_bits, mask_probability):
    """Pinned default semihard inference, including empty-mask NaN behavior.

    This small equivalent is also useful for regression tests; production decode
    invokes the validated official msg_predict_inference with its defaults.
    """
    masks = (mask_probability > 0.5).expand_as(raw_bits)
    count = raw_bits.shape[1]
    means = torch.stack([pred.masked_select(mask).view(count, -1).mean(-1, dtype=torch.float64)
                         for pred, mask in zip(raw_bits, masks)])
    return means > 0.5


class WAMAdapter:
    def __init__(self, backend):
        from .revision_baselines import validate_baseline_assets
        self.backend, self.device = backend, backend.device
        self.config = backend.protocol['wam']
        self.message_length = backend.vs.cfg.message_length
        self.capacity, self.use_ecc = NATIVE_BITS, False
        if self.config.get('enabled') is not True:
            raise ValueError('WAM adapter requires an explicitly enabled protocol')
        if not 0 < self.message_length <= self.capacity:
            raise ValueError('WAM information message must fit its 32-bit native packet')
        self.root, self.manifest = validate_baseline_assets(
            'wam', self.config['assets_dir'], variant=self.config['variant'])
        self.root = Path(self.root).resolve(strict=True)
        self.model, self.transforms, self.aggregate, self.params = _build_model(self.root, self.manifest)
        self.model.to(self.device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def description(self):
        return {'system': 'WAM', 'source_commit': SOURCE_COMMIT,
                'variant': self.config['variant'], 'information_bits': self.message_length,
                'native_data_capacity_bits': self.capacity, 'native_neural_packet_bits': self.capacity,
                'fixed_zero_padding_bits': self.capacity - self.message_length,
                'use_ecc': False, 'ecc_scheme': None, 'embedding_scope': 'full image; single message',
                'embedder': 'vae_small', 'extractor': 'sam_base', 'model_resolution': 256,
                'encoder_resolution': 256, 'decoder_resolution': 256,
                'attenuation': 'jnd_1_3_blue', 'scaling_w': 2.0, 'scaling_i': 1.0,
                'python_annotation_compatibility': (
                    'Python <3.9: verified source compiled with future.annotations; '
                    'no source/weight edits or numerical changes'
                    if sys.version_info < (3, 9) else 'native annotation handling'),
                'native_transform': 'PIL RGB ToTensor then ImageNet mean/std; no transform resize/crop',
                'image_mean': list(IMAGE_MEAN), 'image_std': list(IMAGE_STD),
                'native_decode': 'saturate to [-1,1], uint8 round/PIL; detect raw B33HW logits; '
                                 'mask sigmoid(ch0)>0.5; official default semihard float64 '
                                 'masked mean of raw bits >0.5',
                'empty_mask_policy': 'retain sample; NaN mean comparison yields False bits; flag empty mask',
                'pgd_gradient_decoder': 'differentiable clamp to [-1,1] matching native saturation, '
                                        'then ImageNet normalization; independent soft-mask weighted '
                                         'raw-logit mean; BCEWithLogits(mean-0.5, information bits only)',
                'pgd_message_anchor': 'TrustMark-reference mean BCEWithLogits(soft-mask mean raw score-0.5, '
                                      'information bits only); unit-temperature threshold-centered surrogate',
                'message_anchor_scale_caveat': 'Native aggregation and decoder score/gradient scales differ; '
                                              'equal BCE weights are not a gradient-scale calibration.',
                'decode_selection_gate': self.backend.protocol['refine'].get('mode', 'clip') != 'joint',
                'rate_comparison': 'same independent information load, NOT equal native packet/architecture',
                'code_license': 'MIT',
                'weights_license': 'CC-BY-NC' if self.config['variant'] == 'coco' else 'MIT',
                'license_note': 'Original COCO/publication weights are noncommercial; MIT variant uses newer SA-1B weights.',
                'assets': self.manifest,
                'pgd_budget_reference': 'additional residual about native WAM output, not total cover distortion'}

    def packet(self, message):
        from .revision_baselines import padded_message
        if message.ndim != 2 or message.shape[1] != self.message_length:
            raise ValueError('WAM message has incorrect information length')
        return padded_message(message, self.capacity)

    def _native_input(self, image):
        # Channel tensors may exceed native image range; native uint8 conversion saturates.
        _check_image(image, check_range=False)
        result = []
        for sample in image.detach():
            rgb = ((sample.cpu().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
            pil = Image.fromarray(rgb.permute(1, 2, 0).numpy())
            result.append(self.transforms.default_transform(pil))
        return torch.stack(result).to(self.device)

    def _predictions(self, normalized):
        preds = self.model.detect(normalized)['preds']
        if preds.ndim != 4 or preds.shape[:2] != (normalized.shape[0], self.capacity + 1):
            raise RuntimeError('WAM detect must return raw B33HW logits')
        if min(preds.shape[-2:]) <= 0 or not bool(torch.isfinite(preds).all()):
            raise RuntimeError('Nonfinite or empty WAM detector output')
        return preds

    @torch.no_grad()
    def encode(self, cover, message):
        _check_image(cover)
        if cover.shape[0] != message.shape[0]:
            raise ValueError('WAM cover/message batch sizes differ')
        packet = self.packet(message).to(self.device)
        events = {'sum': 0.0, 'count': 0, 'starts': []}

        def before(module, args):
            self.backend.sync()
            events['starts'].append(time.perf_counter())

        def after(module, args, output):
            self.backend.sync()
            events['sum'] += time.perf_counter() - events['starts'].pop()
            events['count'] += 1

        pre = self.model.embedder.register_forward_pre_hook(before)
        post = self.model.embedder.register_forward_hook(after)
        self.backend.sync()
        started = time.perf_counter()
        try:
            normalized = self._native_input(cover)
            output = self.model.embed(normalized, packet)['imgs_w']
            if output.shape != cover.shape or not bool(torch.isfinite(output).all()):
                raise RuntimeError('Invalid WAM embedded image')
            direct = (self.transforms.unnormalize_img(output).clamp(0, 1) * 2 - 1).detach()
            self.backend.sync()
            elapsed = time.perf_counter() - started
        finally:
            pre.remove()
            post.remove()
        if not events['count'] or events['starts']:
            raise RuntimeError('WAM native embedder timing hook did not complete')
        return direct, {'direct_encoder_sec': events['sum'], 'native_encode_pipeline_sec': elapsed,
                        'neural_forward_calls': events['count'],
                        'encoder_scope': 'SUM of native neural embedder forwards only',
                        'native_pipeline_scope': 'uint8/PIL transform, native embed/resizes/JND blend, '
                                                 'unnormalize/clamp and canonical range conversion'}

    @torch.no_grad()
    def decode(self, image, message):
        from .revision_baselines import decode_packet
        packet = self.packet(message)
        if image.shape[0] != message.shape[0]:
            raise ValueError('WAM image/message batch sizes differ')
        preds = self._predictions(self._native_input(image))
        probability = preds[:, :1].sigmoid()
        mask = probability > 0.5
        # No sigmoid on bit logits and no >0 decision threshold.  Empty masks
        # deliberately reach the official NaN-mean comparison, not a fallback.
        predicted = self.aggregate(preds[:, 1:], probability)
        result = decode_packet(predicted, message, packet)
        empty = ~mask.flatten(1).any(1)
        result.update(native_mask_empty=bool(empty.any()),
                      native_mask_empty_per_image=empty.cpu().tolist(),
                      native_mask_pixels_per_image=mask.flatten(1).sum(1).cpu().tolist(),
                      native_mask_fraction=float(mask.float().mean()),
                      native_aggregation='semihard raw logits, float64 mean >0.5',
                      native_aggregation_nan=bool(empty.any()))
        return result

    def message_loss(self, image, message):
        _check_image(image, check_range=False)
        self.packet(message)
        if image.shape[0] != message.shape[0]:
            raise ValueError('WAM image/message batch sizes differ')
        # Match native saturation while preserving gradients through in-range pixels.
        preds = self._predictions(normalize_canonical(image.clamp(-1, 1)))
        weight = preds[:, :1].sigmoid()
        mean = (preds[:, 1:] * weight).sum((2, 3)) / weight.sum((2, 3)).clamp_min(1e-12)
        return F.binary_cross_entropy_with_logits(mean[:, :self.message_length] - 0.5,
                                                  message.to(device=mean.device, dtype=mean.dtype))

    def refine(self, direct, cover, message, steps=None):
        from .revision_baselines import refine_external
        return refine_external(self, direct, cover, message, steps=steps)

    def publish(self, cover, message, image_id):
        from .revision_baselines import publish_external
        return publish_external(self, cover, message, image_id)

    def warmup(self, iterations):
        if not iterations:
            return
        cover = torch.zeros(1, 3, self.backend.vs.cfg.image_size, self.backend.vs.cfg.image_size,
                            device=self.device)
        message = torch.zeros(1, self.message_length, device=self.device)
        for _ in range(iterations):
            direct, _ = self.encode(cover, message)
            self.refine(direct, cover, message, steps=1)
        self.backend.sync()
