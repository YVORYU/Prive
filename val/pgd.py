"""Section 5.10 external reference: full-resolution, CLIP-only projected Adam.

There is deliberately NO decoder/BCE, DINO, visual, texture, low-resolution,
tanh or chroma-projection term in this external optimization. Native perfect
decoding is a candidate-selection/early-stop test, not a gradient objective.
"""

import math
import time

import torch
import torch.nn.functional as F


def external_pgd(recognizer, decode, feasible, direct, cover, settings, sync=lambda: None):
    sync()
    started = time.perf_counter()
    direct = direct.detach()
    with torch.no_grad():
        reference = recognizer(cover).detach()
    field = torch.nn.Parameter(torch.zeros_like(direct))
    optimizer = torch.optim.Adam([field], lr=settings["lr"], betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0)
    cap = settings["cap"]
    best, best_score, selected_step = None, math.inf, None
    updates = invalid = 0
    reached, reason, log = False, "max_steps", []

    def image():
        return (direct + field).clamp(-1, 1)

    @torch.no_grad()
    def evaluate(value):
        score = float(F.cosine_similarity(reference, recognizer(value)).mean())
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite external PGD candidate features")
        return {"clip_sim": score, **decode(value)}

    # Preserve the paper reference's AFTER-UPDATE candidate convention.
    # Direct is a fallback, not an automatically feasible optimization candidate.
    initial = evaluate(direct)
    for step in range(1, settings["steps"] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cosine_similarity(reference, recognizer(image())).mean()
        previous = field.detach().clone()
        valid = bool(torch.isfinite(loss))
        if valid:
            loss.backward()
            valid = field.grad is not None and bool(torch.isfinite(field.grad).all())
        if valid:
            optimizer.step()
            valid = bool(torch.isfinite(field).all())
        if not valid:
            invalid += 1
            with torch.no_grad():
                field.copy_(previous)
            optimizer = torch.optim.Adam([field], lr=settings["lr"])
            log.append({"step": step, "invalid_update": True})
            continue
        with torch.no_grad():
            if cap is not None:
                field.clamp_(-cap, cap)
        updates += 1
        candidate = image()
        metrics = evaluate(candidate)
        log.append({"step": step, **metrics})
        if feasible(metrics):
            if metrics["clip_sim"] < best_score:
                best, best_score = candidate.detach().clone(), metrics["clip_sim"]
                selected_step = step
            if metrics["clip_sim"] <= settings["target"] + settings["tolerance"]:
                reached, reason = True, "clip_target_and_perfect_native_decode"
                break
    terminal = evaluate(image())
    chosen = direct.clone() if best is None else best
    final = evaluate(chosen)
    sync()
    return chosen, {
        "attempted_steps": step, "optimizer_updates": updates, "invalid_updates": invalid,
        "stop_reason": "numerical_failure" if not updates and invalid else reason,
        "selected_step": selected_step, "fallback_to_direct": best is None,
        "feasible_candidate_found": best is not None, "reached_target": reached,
        "base_metrics": initial, "published_candidate_metrics": final,
        "raw_terminal_metrics": terminal, "candidate_log": log,
        "total_time_sec": time.perf_counter() - started,
        "settings": settings, "field_shape": list(field.shape),
        "additional_linf_minus1_1": float((chosen - direct).abs().max()),
        "objective": "minimize mean cosine(CLIP(image), CLIP(cover)); no other loss",
        "candidate_convention": "native decode after every finite Adam update; direct only as fallback",
        "timing_scope": "reference feature, initialization, Adam, every-step native receiver and monitoring",
    }
