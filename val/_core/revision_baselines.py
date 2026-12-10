"""External baseline registry and common post-publication optimization.

Importing the registry does not load torch, third-party models or model assets.
"""

import math
import time

from .revision_assets import (inspect_baseline_assets, prepare_baselines,
                             validate_baseline_assets)


BASELINES = {
    'trustmark': {'id': 'trustmark', 'display_name': 'TrustMark', 'capacity': 100},
    'wam': {'id': 'wam', 'display_name': 'WAM', 'capacity': 32},
    'maskmark': {'id': 'maskmark', 'display_name': 'MaskMark-D', 'capacity': 32},
}


def baseline_spec(name):
    if name not in BASELINES:
        raise ValueError(f'Unknown baseline: {name}')
    return {**BASELINES[name], 'direct_condition': name + '_direct',
            'refined_condition': name + '_pgd', 'record_dir': name, 'stage': name}


def baseline_names(protocol):
    return [name for name in BASELINES if protocol.get(name, {}).get('enabled', False)]


def system_for_condition(condition):
    if condition == 'cover':
        return 'cover'
    if condition in ('direct', 'refined'):
        return 'privsteg'
    for name in BASELINES:
        spec = baseline_spec(name)
        if condition in (spec['direct_condition'], spec['refined_condition']):
            return name
    raise ValueError(f'Unknown publication condition: {condition}')


def create_baseline(name, backend):
    if name == 'trustmark':
        from .revision_trustmark import TrustMarkAdapter
        return TrustMarkAdapter(backend)
    if name == 'wam':
        settings = backend.protocol[name]
        prepare_baselines([name], {name: settings['assets_dir']},
                          {name: settings.get('variant')})
        from .revision_wam import WAMAdapter
        return WAMAdapter(backend)
    if name == 'maskmark':
        settings = backend.protocol[name]
        prepare_baselines([name], {name: settings['assets_dir']},
                          {name: settings.get('variant')})
        from .revision_maskmark import MaskMarkAdapter
        return MaskMarkAdapter(backend)
    raise ValueError(f'Unknown baseline: {name}')


def padded_message(message, capacity):
    import torch
    if message.ndim != 2 or not 0 < message.shape[1] <= capacity:
        raise ValueError('Information message does not fit the native packet')
    if not bool(((message == 0) | (message == 1)).all()):
        raise ValueError('Information message must be binary')
    return torch.cat((message, message.new_zeros(message.shape[0], capacity - message.shape[1])), dim=1)


def decode_packet(prediction, message, packet):
    import torch
    if prediction.shape != packet.shape or prediction.shape[0] != message.shape[0]:
        raise ValueError('Native prediction and packet shapes differ')
    if not bool(torch.isfinite(prediction).all()) or not bool(((prediction == 0) | (prediction == 1)).all()):
        raise RuntimeError('Native packet predictions must be finite binary values')
    info = prediction[:, :message.shape[1]].bool()
    errors = int((info != message.bool()).sum())
    packet_errors = int((prediction.bool() != packet.bool()).sum())
    return {'bit_acc': 1 - errors / message.numel(), 'bit_errors': errors,
            'perfect_decode': errors == 0,
            'predicted_message': ''.join(str(int(x)) for x in info[0].cpu()),
            'native_packet_bit_acc': 1 - packet_errors / packet.numel(),
            'native_packet_perfect': packet_errors == 0,
            'ecc_detected': None, 'ecc_information_bit_acc': None,
            'ecc_information_perfect': None}


def refine_external(adapter, direct, cover, message, steps=None, components=None):
    """Adam over a bounded low-resolution field; native decoding is measurement.

    A components mapping lets the legacy TrustMark wrapper retain its existing
    test seams without making model implementations depend on one another.
    """
    import torch
    import torch.nn.functional as F
    from losses.advanced_privacy_loss import FeatureRedirectionLoss
    from .revision_models import (_delta_e_map, _project_out_chroma_lowfreq,
                                 joint_escape_loss, joint_target_reached,
                                 joint_candidate_score, RefinementStagnation)
    defaults = {'FeatureRedirectionLoss': FeatureRedirectionLoss,
                '_delta_e_map': _delta_e_map, '_project_out_chroma_lowfreq': _project_out_chroma_lowfreq,
                'joint_escape_loss': joint_escape_loss, 'joint_target_reached': joint_target_reached,
                'joint_candidate_score': joint_candidate_score, 'RefinementStagnation': RefinementStagnation}
    defaults.update(components or {})
    escape_class = defaults['FeatureRedirectionLoss']
    delta_e = defaults['_delta_e_map']
    project = defaults['_project_out_chroma_lowfreq']
    joint_loss = defaults['joint_escape_loss']
    target_reached = defaults['joint_target_reached']
    candidate_score = defaults['joint_candidate_score']
    backend, r = adapter.backend, adapter.backend.protocol['refine']
    mode = r.get('mode', 'clip')
    min_steps, patience, min_delta = r.get('min_steps', 0), r.get('patience', 0), r.get('min_delta', 0.001)
    if mode not in ('clip', 'joint') or (mode == 'clip' and patience):
        raise ValueError('Stagnation stopping requires joint refinement mode')
    if min_steps < 0 or patience < 0 or not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError('Invalid stagnation stopping settings')
    steps = adapter.config['pgd_steps'] if steps is None else steps
    backend.sync()
    started = time.perf_counter()
    with torch.no_grad():
        clip_cover = backend.vs.content_recognizer(cover)
        dino_cover = backend.vs._extract_dino_features_grad(cover)
        mask = backend.vs.encoder._compute_texture_mask(cover)
    field = torch.nn.Parameter(torch.zeros(1, 3, r['field_size'], r['field_size'], device=adapter.device))
    optimizer = torch.optim.Adam([field], lr=adapter.config['pgd_lr'])
    escape = escape_class(clip_weight=1., dino_weight=r['dino_weight'], escape_margin=r['margin'],
                          clip_redirect_weight=0., dino_redirect_weight=0.) if mode == 'clip' else None
    noiser = backend.vs._build_noiser()
    clean_ratio = r['clean_message_ratio']
    stagnation = defaults['RefinementStagnation'](min_steps, patience, min_delta)

    def build(value):
        up = F.interpolate(value, size=cover.shape[-2:], mode='bicubic', align_corners=False)
        residual = adapter.config['pgd_budget'] * torch.tanh(up) * mask
        return (direct + residual).clamp(-1, 1), residual

    @torch.no_grad()
    def evaluate(image, cached=None):
        result = adapter.decode(image, message)
        if cached is None:
            result['clip_sim'] = float(F.cosine_similarity(clip_cover, backend.vs.content_recognizer(image)))
            result['dino_sim'] = float(F.cosine_similarity(dino_cover, backend.vs._extract_dino_features_grad(image)))
        else:
            result.update(clip_sim=cached['clip_sim'], dino_sim=cached['dino_sim'])
        result['dE_mean'] = delta_e(image, cover).mean().item()
        return result

    def score(metrics):
        return candidate_score(metrics, r['margin'], r['dino_margin']) if mode == 'joint' else metrics['clip_sim']

    def decoded(metrics):
        return bool(metrics['perfect_decode'] and (not getattr(adapter, 'use_ecc', False)
                                                   or metrics.get('ecc_information_perfect')))

    def valid(metrics):
        return all(math.isfinite(value) for value in score(metrics)) if mode == 'joint' else decoded(metrics)

    initial = evaluate(direct)
    best = (score(initial), direct.detach().clone(), 0, initial) if valid(initial) else None
    attempted = updates = invalid = 0
    stop_step, stop_reason = None, 'max_steps'
    log = []
    for step in range(1, steps + 1):
        attempted = step
        optimizer.zero_grad(set_to_none=True)
        image, _ = build(field)
        clip_encoded = backend.vs.content_recognizer(image)
        dino_encoded = backend.vs._extract_dino_features_grad(image)
        kwargs = {'dino_cover': dino_cover, 'dino_encoded': dino_encoded,
                  'escape_margin': r['margin'], 'dino_escape_margin': r['dino_margin']}
        privacy, info = joint_loss(clip_cover, clip_encoded, dino_weight=r['dino_weight'], **kwargs) \
            if mode == 'joint' else escape(clip_cover, clip_encoded, **kwargs)
        reached = target_reached(info, r['margin'], r['dino_margin']) if mode == 'joint' \
            else info['clip_sim'] <= 1 - r['margin'] + 0.005
        if reached:
            metrics = evaluate(image, cached=info)
            if valid(metrics):
                if best is None or score(metrics) < best[0]:
                    best = (score(metrics), image.detach().clone(), updates, metrics)
                if mode == 'joint':
                    log.append({'step': step, 'optimizer_updates': updates, **metrics})
                stop_step = step
                stop_reason = 'joint_target_reached' if mode == 'joint' else 'clip_target_reached'
                break
        noised, _ = noiser((image, cover))
        message_loss = clean_ratio * adapter.message_loss(image, message)
        message_loss += (1 - clean_ratio) * adapter.message_loss(noised, message)
        visual = (image - cover).square().mean() + backend.vs.ssim_loss(cover, image)
        color = torch.relu(delta_e(image, cover) - r['de_tau']).square().mean()
        loss = r['w_privacy'] * privacy + r['w_message'] * message_loss + r['w_visual'] * visual + r['w_de'] * color
        if not bool(torch.isfinite(loss)):
            invalid += 1
            continue
        previous = field.detach().clone()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            field.clamp_(-8, 8)
            if not bool(torch.isfinite(field).all()):
                field.copy_(previous)
                optimizer = torch.optim.Adam([field], lr=adapter.config['pgd_lr'])
                invalid += 1
                continue
        updates += 1
        if step == 1 or step % r['candidate_interval'] == 0 or step == steps:
            candidate, _ = build(field)
            metrics = evaluate(candidate)
            log.append({'step': step, 'optimizer_updates': updates, **metrics})
            if valid(metrics):
                value = score(metrics)
                if best is None or value < best[0]:
                    best = (value, candidate.detach().clone(), updates, metrics)
                if mode == 'joint':
                    if target_reached(metrics, r['margin'], r['dino_margin']):
                        stop_step, stop_reason = step, 'joint_target_reached'
                        break
                    if stagnation.update(value[1], updates):
                        stop_step, stop_reason = step, 'stagnation'
                        break
    if updates == 0 and invalid and stop_reason == 'max_steps':
        stop_reason = 'numerical_failure'
    terminal, _ = build(field)
    terminal_metrics = evaluate(terminal)
    chosen = best[1] if best is not None else direct.detach().clone()
    chosen_metrics = best[3] if best is not None else initial
    projected = False
    if r['chroma_projection'] and (mode == 'clip' or best is not None):
        candidate = (direct + project(chosen - direct)).clamp(-1, 1)
        metrics = evaluate(candidate)
        target_ok = target_reached(metrics, r['margin'], r['dino_margin'], tolerance=0.) \
            if mode == 'joint' else metrics['clip_sim'] <= 1 - r['margin']
        if valid(metrics) and target_ok:
            chosen, chosen_metrics, projected = candidate.detach().clone(), metrics, True
    backend.sync()
    return chosen, {'total_time_sec': time.perf_counter() - started,
                    'attempted_steps': attempted, 'optimizer_updates': updates,
                    'stop_step': stop_step, 'invalid_updates': invalid,
                    'feasible_candidate_found': best is not None, 'fallback_to_direct': best is None,
                    'chroma_projection_applied': projected, 'used_direct_output': bool(torch.equal(chosen, direct)),
                    'base_metrics': initial, 'refined_metrics': chosen_metrics,
                    'raw_terminal_metrics': terminal_metrics, 'candidate_log': log,
                    'selection': ('finite candidates; joint target first, normalized worst-space violation; no decode gate'
                                  if mode == 'joint' else 'native information decode perfect; lowest CLIP'),
                    'mode': mode, 'stop_reason': stop_reason,
                    'selected_step': best[2] if best is not None else None, 'candidate_score': score(chosen_metrics),
                    'decode_gate_required': mode == 'clip', 'target_tolerance': 0.005,
                    'target_thresholds': {'strict': {'clip_sim': 1 - r['margin'], 'dino_sim': 1 - r['dino_margin']},
                                          'tolerant': {'clip_sim': 1 - r['margin'] + .005,
                                                       'dino_sim': 1 - r['dino_margin'] + .005}},
                    'stagnation_checks': stagnation.checks, 'stagnation_stale_checks': stagnation.stale,
                    'timing_scope': 'field initialization, Adam, native receiver measurement, monitoring and projection'}


def publish_external(adapter, cover, message, image_id):
    import torch
    from .revision_utils import stable_seed
    backend = adapter.backend
    backend.seed(stable_seed(backend.protocol['seeds']['refinement'], image_id))
    if adapter.device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(adapter.device)
    backend.sync()
    direct, timing = adapter.encode(cover, message)
    refined, trace = adapter.refine(direct, cover, message)
    backend.sync()
    pipeline = timing.get('native_encode_pipeline_sec', timing.get('direct_encoder_sec'))
    timing.update(refinement_sec=trace['total_time_sec'],
                  total_publication_compute_sec=pipeline + trace['total_time_sec'] if pipeline is not None else None,
                  peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(adapter.device)
                  if adapter.device.type == 'cuda' else None)
    return direct, refined, trace, timing
