"""Content-addressed records and paired statistics for revision evaluation.

No model imports: protocol preparation, reports and unit tests work without CUDA.
"""

import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp'}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(',', ':')).encode('utf-8')).hexdigest()


def stable_seed(seed, *parts):
    return int(fingerprint([int(seed)] + list(parts))[:8], 16)


def message_bits(seed, image_id, length):
    # Independent of query position, selected subset, resume order and RNG consumption.
    rng = random.Random(stable_seed(seed, 'message', image_id))
    return ''.join(str(rng.randrange(2)) for _ in range(length))


def read_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(temp, path)


def write_csv(path, rows, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    append = bool(append and path.exists())
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if append and path.exists():
        with path.open(encoding='utf-8-sig', newline='') as stream:
            existing = next(csv.reader(stream))
        if set(fields) - set(existing):
            raise ValueError(f'CSV schema changed while appending: {path}')
        fields = existing
    with path.open('a' if append else 'w', encoding='utf-8' if append else 'utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not append:
            writer.writeheader()
        writer.writerows(rows)


def lock_json(path, value):
    """Refuse incompatible resumes instead of silently mixing experiments."""
    if Path(path).exists():
        if read_json(path) != value:
            raise ValueError(f'Incompatible run/cache metadata: {path}. Use a new output directory.')
    else:
        write_json(path, value)


def prepare_images(cover_dir, count, selection_seed, message_seed, message_length, excludes=()):
    root = Path(cover_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    exclusions = {str(x).replace('\\', '/') for x in excludes}
    entries = []
    for path in root.rglob('*'):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(root)
        if relative.as_posix() in exclusions:
            continue
        entries.append((path, relative.as_posix()))
    if len({x[1] for x in entries}) != len(entries):
        raise ValueError('Duplicate relative paths in directory scan')
    if count < 0 or (count and len(entries) < count):
        raise ValueError(f'Requested {count} images, but only {len(entries)} are available')
    # Stable hash permutation; does not depend on filesystem enumeration order.
    entries.sort(key=lambda x: (stable_seed(selection_seed, 'selection', x[1]), x[1]))
    if count:
        entries = entries[:count]
    if len(entries) < 2:
        raise ValueError('Retrieval needs at least two gallery images')
    result, seen_content = [], set()
    for path, relative in entries:
        actual_sha = sha256_file(path)
        if actual_sha in seen_content:
            raise ValueError(f'Duplicate image bytes in gallery: {path}')
        seen_content.add(actual_sha)
        image_id = fingerprint(relative)[:20]
        result.append({'image_id': image_id, 'relative_path': relative,
                        'sha256': actual_sha,
                       'message': message_bits(message_seed, image_id, message_length)})
    return result


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    finite = a[np.isfinite(a)]
    out = {'n': int(a.size), 'nonfinite': int(a.size - finite.size)}
    if finite.size:
        out.update(mean=float(finite.mean()), std=float(finite.std()),
                   median=float(np.median(finite)), p5=float(np.percentile(finite, 5)),
                   p95=float(np.percentile(finite, 95)), min=float(finite.min()),
                   max=float(finite.max()))
    return out


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def bootstrap_mean(values, seed=42, samples=2000):
    """Image-cluster bootstrap; values may be per-image trial means."""
    a = np.asarray(values, dtype=np.float64)
    if not len(a) or not np.isfinite(a).all() or samples < 1:
        return None
    rng = np.random.RandomState(seed)
    means = np.zeros(samples)
    for start in range(0, samples, 128):
        stop = min(start + 128, samples)
        idx = rng.randint(0, len(a), size=(stop - start, len(a)))
        means[start:stop] = a[idx].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def paired_test(direct, refined, seed=42, samples=2000, binary=False):
    a, b = np.asarray(direct, float), np.asarray(refined, float)
    if len(a) != len(b):
        raise ValueError('Paired observations are not aligned')
    out = {'n_pairs': len(a), 'difference_refined_minus_direct': float((b - a).mean()),
           'difference_ci95': bootstrap_mean(b - a, seed, samples),
           'ci_method': 'paired image bootstrap', 'bootstrap_samples': samples}
    if binary:
        a, b = a.astype(bool), b.astype(bool)
        improved = int((~a & b).sum())
        worsened = int((a & ~b).sum())
        n = improved + worsened
        if n:
            k = min(improved, worsened)
            terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                     - n * math.log(2) for i in range(k + 1)]
            largest = max(terms)
            p = min(1.0, 2 * math.exp(largest) * sum(math.exp(t - largest) for t in terms))
        else:
            p = 1.0
        out.update(mcnemar_exact_p=p, improved=improved, worsened=worsened,
                   both_success=int((a & b).sum()), both_failure=int((~a & ~b).sum()))
    return out


def rank_features(queries, gallery, cover_indices, gallery_normalized=False):
    """Cosine ranks with explicit cover-first exact ties, using float64 scoring."""
    q, g = np.asarray(queries, np.float64), np.asarray(gallery, np.float64)
    if q.ndim != 2 or g.ndim != 2 or q.shape[1] != g.shape[1] or len(g) < 2:
        raise ValueError('Invalid query/gallery feature shapes')
    if len(cover_indices) != len(q):
        raise ValueError('Missing query-to-cover mapping')
    if not np.isfinite(q).all() or not np.isfinite(g).all():
        raise ValueError('Nonfinite retrieval features')
    qnorm = np.linalg.norm(q, axis=1, keepdims=True)
    gnorm = None if gallery_normalized else np.linalg.norm(g, axis=1, keepdims=True)
    if (qnorm == 0).any() or (gnorm is not None and (gnorm == 0).any()):
        raise ValueError('Zero-length retrieval features')
    q = q / qnorm
    if gnorm is not None:
        g = g / gnorm
    result = []
    for start in range(0, len(q), 64):
        similarities = q[start:start + 64] @ g.T
        for offset, row in enumerate(similarities):
            ci = int(cover_indices[start + offset])
            if not 0 <= ci < len(g):
                raise ValueError('Cover index outside gallery')
            own = float(row[ci])
            masked = row.copy()
            masked[ci] = -np.inf
            di = int(masked.argmax())
            order = np.lexsort((np.arange(len(g)) != ci, -row))
            rank = int((row > own).sum()) + 1
            result.append({'rank': rank, 'evasion': rank > 1, 'sim_to_cover': own,
                           'sim_to_distractor': float(row[di]), 'distractor_index': di,
                           'competitive_margin': own - float(row[di]),
                           'gallery_other_sim_mean': float(np.delete(row, ci).mean()),
                           'cover_ties': int((row == own).sum()) - 1,
                           'top10_gallery_indices': [int(i) for i in order[:10]]})
    return result


def retrieval_summary(rows):
    ranks = np.asarray([r['rank'] for r in rows], dtype=float)
    if not len(ranks):
        return {'n_queries': 0}
    n = len(rows)
    successes = int((ranks > 1).sum())
    return {'n_queries': n, 'top1_hit_rate': float((ranks <= 1).mean()),
            'top5_hit_rate': float((ranks <= 5).mean()),
            'top10_hit_rate': float((ranks <= 10).mean()),
            'evasion_rate': successes / n, 'evasion_ci95_wilson': wilson(successes, n),
            'mean_rank': float(ranks.mean()), 'median_rank': float(np.median(ranks)),
            'mrr': float((1 / ranks).mean()),
            'sim_to_cover': stats([r['sim_to_cover'] for r in rows]),
            'sim_to_distractor': stats([r['sim_to_distractor'] for r in rows]),
            'competitive_margin': stats([r['competitive_margin'] for r in rows]),
            'tie_policy': 'cover first for exact ties',
            'inference_scope': 'conditional on this fixed gallery and checkpoint'}
