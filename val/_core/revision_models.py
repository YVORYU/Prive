"""Frozen PrivSteg/CLIP/DINO components used only by the full evaluation entry.

The publication refinement objective, constraint chain and candidate schedule are
retained from the former validation_script.py. There is no standalone legacy CLI.
"""

import math
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torchvision import transforms

from models import Encoder, Decoder, ContentRecognizer
from losses import SSIMLoss
from losses.advanced_privacy_loss import FeatureRedirectionLoss
from noise_layers.noiser import Noiser


def _project_out_chroma_lowfreq(prv, grid=8):
    r, g, b = prv[:, 0:1], prv[:, 1:2], prv[:, 2:3]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    cb_low = F.interpolate(F.adaptive_avg_pool2d(cb, grid), size=prv.shape[-2:],
                           mode='bilinear', align_corners=False)
    cr_low = F.interpolate(F.adaptive_avg_pool2d(cr, grid), size=prv.shape[-2:],
                           mode='bilinear', align_corners=False)
    out = prv.clone()
    out[:, 0:1] -= 1.402 * cr_low
    out[:, 1:2] += 0.344136 * cb_low + 0.714136 * cr_low
    out[:, 2:3] -= 1.772 * cb_low
    return out


_RGB2LAB_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                          [0.2126729, 0.7151522, 0.0721750],
                          [0.0193339, 0.1191920, 0.9503041]])
_RGB2LAB_W = torch.tensor([0.95047, 1.0, 1.08883])


def _rgb_to_lab(x):
    linear = (x.clamp(-1, 1) + 1) / 2
    linear = torch.where(linear <= 0.04045, linear / 12.92,
                         ((linear + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum('ij,bjhw->bihw', _RGB2LAB_M.to(x.device), linear) / \
        _RGB2LAB_W.to(x.device).view(1, 3, 1, 1)
    delta = 6 / 29
    # The cubic branch is used ONLY above delta**3. Clamp its inactive inputs
    # to that boundary so black pixels cannot produce 0 * inf in where-backward.
    # Selected forward values and the CIELAB function are exactly unchanged.
    f = torch.where(xyz > delta ** 3, xyz.clamp(min=delta ** 3) ** (1 / 3),
                    xyz / (3 * delta ** 2) + 4 / 29)
    return torch.cat([116 * f[:, 1:2] - 16, 500 * (f[:, 0:1] - f[:, 1:2]),
                      200 * (f[:, 1:2] - f[:, 2:3])], dim=1)


def _delta_e_map(encoded, cover):
    return torch.sqrt(((_rgb_to_lab(encoded) - _rgb_to_lab(cover)) ** 2).sum(
        dim=1, keepdim=True) + 1e-8)


def joint_escape_loss(clip_cover, clip_encoded, *, dino_cover, dino_encoded,
                      escape_margin, dino_escape_margin, dino_weight):
    """Balance the worst normalized violation without accessing retrieval features."""
    clip_sim = F.cosine_similarity(clip_cover, clip_encoded, dim=1)
    dino_sim = F.cosine_similarity(dino_cover, dino_encoded, dim=1)
    margins = clip_sim.new_tensor([escape_margin, dino_escape_margin])
    weights = clip_sim.new_tensor([1., dino_weight])
    z = (torch.stack((clip_sim, dino_sim), dim=1) - (1 - margins)) / margins
    squared = F.relu(z).square() * weights
    loss = 25 * (squared.max(dim=1).values + 0.1 * squared.mean(dim=1)).mean()
    loss = loss + 0.1 * (F.softplus(z) * weights).mean()
    return loss, {'clip_sim': clip_sim.mean().item(), 'dino_sim': dino_sim.mean().item()}


def joint_target_reached(metrics, clip_margin, dino_margin, tolerance=0.005):
    return all(math.isfinite(metrics[key]) and metrics[key] <= 1 - margin + tolerance
               for key, margin in (('clip_sim', clip_margin), ('dino_sim', dino_margin)))


def joint_candidate_score(metrics, clip_margin, dino_margin):
    """Lexicographic score; a tolerant joint target always beats a single-space one."""
    z = [(metrics[key] - (1 - margin)) / margin
         for key, margin in (('clip_sim', clip_margin), ('dino_sim', dino_margin))]
    if not all(math.isfinite(x) for x in z):
        return (math.inf,) * 6
    violations = [max(0., x) for x in z]
    return (0 if joint_target_reached(metrics, clip_margin, dino_margin) else 1,
            max(violations), sum(violations), max(z), sum(z), metrics.get('dE_mean', 0.))


class RefinementStagnation:
    """Count valid candidate checks after the minimum number of successful updates."""
    def __init__(self, min_steps=0, patience=0, min_delta=0.001):
        self.min_steps, self.patience, self.min_delta = min_steps, patience, min_delta
        self.best = None
        self.checks = self.stale = 0

    def update(self, score, updates):
        if not self.patience or updates < self.min_steps or not math.isfinite(score):
            return False
        self.checks += 1
        if self.best is None or (score < self.best and self.best - score >= self.min_delta):
            self.best, self.stale = score, 0
        else:
            self.stale += 1
        return self.stale >= self.patience


class RevisionModels:
    def __init__(self, checkpoint_path, device, cfg):
        self.device, self.cfg = torch.device(device), cfg
        self.weight_load_report = {}
        if not Path(cfg.dino_model_path).is_file():
            raise FileNotFoundError(f'DINOv2 weights are required: {cfg.dino_model_path}')
        self.encoder = Encoder(
            message_length=cfg.message_length, n_channels=3, image_size=cfg.image_size,
            msg_budget=cfg.msg_budget, prv_budget=cfg.prv_budget,
            prv_lowres_size=cfg.prv_lowres_size,
            texture_mask_strength=cfg.texture_mask_strength,
            texture_mask_smooth_kernel=cfg.texture_mask_smooth_kernel,
            phase1_prv_noise_smooth_kernel=cfg.phase1_prv_noise_smooth_kernel).to(self.device)
        self.decoder = Decoder(message_length=cfg.message_length, n_channels=3).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        for name, module in (('encoder', self.encoder), ('decoder', self.decoder)):
            key = name + '_state_dict'
            if key not in checkpoint:
                raise RuntimeError(f'Checkpoint is missing {key}')
            # Evaluation must never skip a learned privacy/message parameter.
            result = module.load_state_dict(checkpoint[key], strict=True)
            self.weight_load_report[name] = {'missing': list(result.missing_keys),
                                              'unexpected': list(result.unexpected_keys)}
        del checkpoint
        self.content_recognizer = ContentRecognizer(device=self.device).to(self.device)
        self.ssim_loss = SSIMLoss().to(self.device)
        self.dino_model = timm.create_model('vit_small_patch14_dinov2.lvd142m',
                                            pretrained=False, num_classes=0, img_size=224)
        state = torch.load(cfg.dino_model_path, map_location='cpu', weights_only=False)
        if 'state_dict' in state:
            state = state['state_dict']
        elif 'model' in state:
            state = state['model']
        position = state.get('pos_embed')
        target = self.dino_model.pos_embed
        if position is not None and position.shape != target.shape:
            old_grid = math.isqrt(position.shape[1] - 1)
            new_grid = math.isqrt(target.shape[1] - 1)
            if old_grid ** 2 != position.shape[1] - 1 or new_grid ** 2 != target.shape[1] - 1:
                raise RuntimeError('DINO positional embeddings do not form square grids')
            patches = position[:, 1:].reshape(1, old_grid, old_grid, position.shape[-1]).permute(0, 3, 1, 2)
            patches = F.interpolate(patches, size=(new_grid, new_grid), mode='bicubic', align_corners=False)
            patches = patches.permute(0, 2, 3, 1).reshape(1, new_grid ** 2, position.shape[-1])
            state['pos_embed'] = torch.cat([position[:, :1], patches], dim=1)
        loaded = self.dino_model.load_state_dict(state, strict=False)
        self.weight_load_report['dino'] = {'missing': list(loaded.missing_keys),
                                          'unexpected': list(loaded.unexpected_keys)}
        if loaded.missing_keys or set(loaded.unexpected_keys) - {'mask_token'}:
            raise RuntimeError(f'Incomplete DINOv2 weights: {self.weight_load_report["dino"]}')
        del state
        self.dino_model.to(self.device)
        self.dino_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.dino_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.transform = transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)), transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3)])
        self._noiser = None
        for module in (self.encoder, self.decoder, self.content_recognizer, self.dino_model):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        print(f'PrivSteg and DINOv2 weights loaded strictly: {checkpoint_path}')

    def _extract_dino_features_grad(self, image):
        resized = F.interpolate(image, size=(224, 224), mode='bilinear', align_corners=False)
        feature = self.dino_model(((resized + 1) / 2 - self.dino_mean) / self.dino_std)
        return feature / (feature.norm(dim=-1, keepdim=True) + 1e-7)

    def _build_noiser(self):
        if self._noiser is None:
            from noise_layers.builder import build_noiser
            self._noiser = build_noiser(self.cfg.noise_config, self.device).to(self.device)
        return self._noiser

    @torch.no_grad()
    def _refine_metrics(self, encoded, message, cover, feat_cover_clip, feat_cover_dino, prv=None,
                        cached=None):
        if cached is None:
            feat_enc = self.content_recognizer(encoded)
            clip_sim = F.cosine_similarity(feat_cover_clip, feat_enc, dim=1).item()
            dino_enc = self._extract_dino_features_grad(encoded)
            dino_sim = F.cosine_similarity(feat_cover_dino, dino_enc, dim=1).item()
            logits = self.decoder(encoded)
        else:
            clip_sim, dino_sim, logits = cached
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('Nonfinite PrivSteg decoder logits')
        pred = (logits > 0).float()
        mse = torch.mean((encoded - cover) ** 2).item()
        de = _delta_e_map(encoded, cover)
        result = {'clip_sim': clip_sim, 'dino_sim': dino_sim,
                  'bit_acc': (pred == message).float().mean().item(),
                  'psnr': 10 * np.log10(4 / mse) if mse else float('inf'),
                  'ssim': 1 - self.ssim_loss(cover, encoded).item(),
                  'dE_mean': de.mean().item(), 'dE_gt5_ratio': (de > 5).float().mean().item()}
        if prv is not None:
            result['prv_rms'] = prv.square().mean().sqrt().item()
            r, g, b = prv[:, 0:1], prv[:, 1:2], prv[:, 2:3]
            cb = -0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 0.5 * r - 0.418688 * g - 0.081312 * b
            result['chroma_rms'] = torch.sqrt((cb ** 2 + cr ** 2).mean()).item()
        return result

    def refine_encoded_image(self, cover_image, message, steps=150, lr=0.1,
                             w_privacy=12.0, w_message=20.0, w_visual=15.0,
                             margin_end=0.60, prv_budget=0.08, log_interval=10,
                             verbose=False, chroma_projection=True, w_de=200.0,
                             de_tau=4.0, initial_encoding=None, synchronized_timing=True,
                             refine_mode='clip', min_steps=0, patience=0, min_delta=0.001):
        """Optimize only the low-resolution field; joint mode balances both spaces.

        No perfect-decode/non-degradation guarantee is made. Candidate feasibility
        is evaluated before uint8 publication; the caller rechecks the final file.
        """
        if refine_mode not in ('clip', 'joint') or (refine_mode == 'clip' and patience):
            raise ValueError('Stagnation stopping requires joint refinement mode')
        if min_steps < 0 or patience < 0 or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError('Invalid stagnation stopping settings')

        def sync():
            if synchronized_timing and cover_image.device.type == 'cuda':
                torch.cuda.synchronize(cover_image.device)

        sync()
        total_start = time.perf_counter()
        cfg = self.cfg
        height, width = cover_image.shape[-2:]
        with torch.no_grad():
            if initial_encoding is None:
                initial_encoding = self.encoder(cover_image, message, phase=2, prv_noise_ratio=0.0)
            encoded_base, _, msg_residual, prv_residual = initial_encoding
            feat_cover_clip = self.content_recognizer(cover_image)
            feat_cover_dino = self._extract_dino_features_grad(cover_image)
            mask = self.encoder._compute_texture_mask(cover_image)
            base_metrics = self._refine_metrics(encoded_base, message, cover_image,
                                                feat_cover_clip, feat_cover_dino, prv_residual)
            ratio = (prv_residual / (prv_budget * mask + 1e-8)).clamp(-0.95, 0.95)
            delta0 = F.adaptive_avg_pool2d(torch.atanh(ratio), (cfg.prv_lowres_size,) * 2)

        def build_encoded(field):
            up = F.interpolate(field, size=(height, width), mode='bicubic', align_corners=False)
            prv = prv_budget * torch.tanh(up) * mask
            return torch.clamp(cover_image + msg_residual + prv, -1, 1), prv

        @torch.no_grad()
        def evaluate(field):
            image, prv = build_encoded(field)
            return self._refine_metrics(image, message, cover_image,
                                        feat_cover_clip, feat_cover_dino, prv)

        def score(metrics):
            return joint_candidate_score(metrics, margin_end, cfg.dino_escape_margin_end) \
                if refine_mode == 'joint' else metrics['clip_sim']

        def feasible(metrics):
            if refine_mode == 'joint':
                return all(math.isfinite(value) for value in score(metrics))
            return math.isfinite(metrics['clip_sim']) and metrics['bit_acc'] >= 1.0

        initial = evaluate(delta0)
        best = (score(initial), delta0.clone(), 0) if feasible(initial) else None
        use_direct = refine_mode == 'joint' and feasible(base_metrics) and (
            best is None or score(base_metrics) < best[0])
        if use_direct:
            best = (score(base_metrics), None, 0)
        delta = torch.nn.Parameter(delta0.clone())
        optimizer = torch.optim.Adam([delta], lr=lr)
        bce, mse = torch.nn.BCEWithLogitsLoss(), torch.nn.MSELoss()
        escape = FeatureRedirectionLoss(clip_weight=1.0, dino_weight=cfg.dino_weight,
                                        escape_margin=margin_end,
                                        clip_redirect_weight=0.0, dino_redirect_weight=0.0)
        noiser = self._build_noiser()
        clean_ratio = cfg.get_msg_clean_ratio(2, 1)
        sync()
        start = time.perf_counter()
        log, stop_step = [], None
        stop_reason = 'max_steps'
        stagnation = RefinementStagnation(min_steps, patience, min_delta)
        guard_fails = attempted_steps = optimizer_updates = nonfinite_losses = 0
        for step in range(1, steps + 1):
            attempted_steps = step
            optimizer.zero_grad(set_to_none=True)
            encoded, current_residual = build_encoded(delta)
            feature = self.content_recognizer(encoded)
            dino_feature = self._extract_dino_features_grad(encoded)
            escape_kwargs = {'dino_cover': feat_cover_dino, 'dino_encoded': dino_feature,
                             'escape_margin': margin_end,
                             'dino_escape_margin': cfg.dino_escape_margin_end}
            if refine_mode == 'joint':
                privacy, info = joint_escape_loss(feat_cover_clip, feature,
                                                  dino_weight=cfg.dino_weight, **escape_kwargs)
            else:
                privacy, info = escape(feat_cover_clip, feature, **escape_kwargs)
            logits = self.decoder(encoded)
            if not bool(torch.isfinite(logits).all()):
                nonfinite_losses += 1
                continue
            message_loss = clean_ratio * bce(logits, message)
            bit_acc = (logits > 0).float().eq(message).float().mean().item()
            # The paper selects the best visited perfect-decode state, not just
            # the states printed every log_interval updates. These features and
            # logits are already available, so no extra model forward is needed.
            if refine_mode == 'clip':
                visited = {'clip_sim': info['clip_sim'], 'bit_acc': bit_acc}
                if feasible(visited) and (best is None or score(visited) < best[0]):
                    best = (score(visited), delta.detach().clone(), optimizer_updates)
            reached = joint_target_reached(info, margin_end, cfg.dino_escape_margin_end) \
                if refine_mode == 'joint' else info['clip_sim'] <= 1 - margin_end + 0.005
            if reached and (refine_mode == 'joint' or bit_acc >= 1.0):
                metrics = self._refine_metrics(
                    encoded, message, cover_image, feat_cover_clip, feat_cover_dino,
                    current_residual, cached=(info['clip_sim'], info['dino_sim'], logits))
                log.append({'step': step, **metrics})
                if feasible(metrics) and (best is None or score(metrics) < best[0]):
                    best = (score(metrics), delta.detach().clone(), optimizer_updates)
                stop_step = step
                stop_reason = 'joint_target_reached' if refine_mode == 'joint' else 'clip_target_reached'
                break
            noised, _ = noiser((encoded, cover_image))
            message_loss += (1 - clean_ratio) * bce(self.decoder(noised), message)
            visual = mse(encoded, cover_image) + self.ssim_loss(cover_image, encoded)
            color = (torch.relu(_delta_e_map(encoded, cover_image) - de_tau) ** 2).mean() \
                if w_de > 0 else torch.zeros((), device=cover_image.device)
            loss = w_privacy * privacy + w_message * message_loss + w_visual * visual + w_de * color
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                nonfinite_losses += 1
                continue
            previous = delta.detach().clone()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta.clamp_(-8, 8)
                if not torch.isfinite(delta).all():
                    delta.copy_(previous)
                    guard_fails += 1
                    if guard_fails > 10:
                        stop_reason = 'numerical_failure'
                        break
                    delta.add_(torch.randn_like(delta) * (0.02 + 0.01 * guard_fails)).clamp_(-8, 8)
                    optimizer = torch.optim.Adam([delta], lr=lr)
                    optimizer.zero_grad(set_to_none=True)
                    continue
            optimizer_updates += 1
            if step == 1 or step % log_interval == 0 or step == steps:
                metrics = evaluate(delta)
                log.append({'step': step, **metrics})
                if verbose:
                    print(f'Refine step {step}: CLIP={metrics["clip_sim"]:.4f}, bit={metrics["bit_acc"]:.4f}')
                if feasible(metrics):
                    if best is None or score(metrics) < best[0]:
                        best = (score(metrics), delta.detach().clone(), optimizer_updates)
                    if refine_mode == 'joint':
                        target_ok = joint_target_reached(metrics, margin_end, cfg.dino_escape_margin_end)
                        if target_ok:
                            stop_step, stop_reason = step, 'joint_target_reached'
                            break
                        if stagnation.update(score(metrics)[1], optimizer_updates):
                            stop_step, stop_reason = step, 'stagnation'
                            break
        sync()
        loop_end = time.perf_counter()
        if optimizer_updates == 0 and (nonfinite_losses or guard_fails):
            stop_reason = 'numerical_failure'
        use_direct = refine_mode == 'joint' and (best is None or best[1] is None)
        final = best[1] if best is not None and best[1] is not None else delta.detach().clone()
        numerical_fallback = not bool(torch.isfinite(final).all())
        if numerical_fallback:
            final = delta0.clone()
            stop_reason = 'numerical_failure'
        with torch.no_grad():
            refined, residual = (encoded_base.detach().clone(), prv_residual) if use_direct else build_encoded(final)
            projected = False
            if chroma_projection and (refine_mode == 'clip' or best is not None):
                projected_residual = _project_out_chroma_lowfreq(residual)
                candidate = torch.clamp(cover_image + msg_residual + projected_residual, -1, 1)
                metrics = self._refine_metrics(candidate, message, cover_image,
                                               feat_cover_clip, feat_cover_dino, projected_residual)
                target_ok = joint_target_reached(metrics, margin_end, cfg.dino_escape_margin_end, 0.) \
                    if refine_mode == 'joint' else metrics['clip_sim'] <= 1 - margin_end
                if feasible(metrics) and target_ok:
                    refined, residual, projected = candidate, projected_residual, True
            final_metrics = self._refine_metrics(refined, message, cover_image,
                                                 feat_cover_clip, feat_cover_dino, residual)
        sync()
        finished = time.perf_counter()
        return refined, {
            'base_metrics': base_metrics, 'refined_metrics': final_metrics, 'log': log,
            'time_sec': finished - start, 'total_time_sec': finished - total_start,
            'initialization_time_sec': start - total_start,
            'optimization_time_sec': loop_end - start, 'postprocess_time_sec': finished - loop_end,
            'steps': steps, 'lr': lr, 'budget': prv_budget, 'margin': margin_end,
            'stop_step': stop_step, 'chroma_projection_applied': projected,
            'attempted_steps': attempted_steps, 'optimizer_updates': optimizer_updates,
            'nonfinite_losses': nonfinite_losses, 'nonfinite_updates': guard_fails,
            'numerical_fallback': numerical_fallback, 'feasible_candidate_found': best is not None,
            'selection': ('finite candidates; joint target first, normalized worst-space violation; no decode gate'
                          if refine_mode == 'joint' else
                          'lowest CLIP among evaluated perfect-clean-decode candidates; otherwise final finite field'),
            'mode': refine_mode, 'stop_reason': stop_reason,
            'selected_step': best[2] if best is not None else None,
            'candidate_score': score(final_metrics),
            'clip_target_reached': math.isfinite(final_metrics['clip_sim']) and final_metrics['clip_sim'] <= 1 - margin_end + .005,
            'dino_target_reached': math.isfinite(final_metrics['dino_sim']) and final_metrics['dino_sim'] <= 1 - cfg.dino_escape_margin_end + .005,
            'decode_gate_required': refine_mode == 'clip',
            'fallback_to_direct': refine_mode == 'joint' and best is None,
            'used_direct_output': bool(torch.equal(refined, encoded_base)),
            'stagnation_checks': stagnation.checks, 'stagnation_stale_checks': stagnation.stale,
            'candidate_evaluation_interval': 1 if refine_mode == 'clip' else log_interval,
            'log_interval': log_interval, 'timing_synchronized': synchronized_timing}
