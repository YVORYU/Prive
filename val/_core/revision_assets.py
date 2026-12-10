"""Offline, content-locked WAM/MaskMark assets; downloads ONLY in prepare_baselines.

Manifest paths are POSIX paths relative to the asset root. Every regular file in
that root (including source, configs, licenses and downloaded archives) must be
listed, except manifest.json and Python's __pycache__ directories. Adapters must
use ``python -B``/sys.dont_write_bytecode and local-only model loaders. Hashes
prove local identity, NOT publisher authentication of weights without a digest.
No checkpoint is deserialized here, and no downloaded code is executed.
"""

import hashlib
import json
import os
import re
import stat
import tempfile
import uuid
from pathlib import Path, PurePosixPath


MANIFEST_NAME = 'manifest.json'
SOURCE_COMMITS = {
    'wam': '2c08af04d037d5667c02f6ddebbda9ff04581c3e',
    'maskmark': '00864624446a57d2cf5d56dab73095ef64c6ade6',
}
SOURCE_REPOS = {'wam': 'facebookresearch/watermark-anything', 'maskmark': 'hurunyi/MaskWM'}
MASKMARK_HF_REPO = 'Runyi-Hu/MaskWM'
_MAX_MANIFEST = 32 * 1024 * 1024
_MAX_ARCHIVE = 256 * 1024 * 1024
_MAX_EXTRACTED = 1024 * 1024 * 1024
_MAX_MEMBER = 256 * 1024 * 1024
_SHA256 = re.compile(r'^[0-9a-f]{64}$')
_SHA1 = re.compile(r'^[0-9a-f]{40}$')


def _method_variant(name, variant):
    if not isinstance(name, str) or name.lower() not in SOURCE_COMMITS:
        raise ValueError('Unknown baseline; expected wam or maskmark')
    name = name.lower()
    variant = ('coco' if name == 'wam' else 'D_32bits') if variant is None else variant
    if variant not in (('coco', 'mit') if name == 'wam' else ('D_32bits',)):
        raise ValueError(f'Unsupported {name} variant: {variant!r}')
    return name, variant


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _no_links(path):
    """Also reject Windows junctions/reparse points, not just POSIX symlinks."""
    for item in (path,) + tuple(path.parents):
        try:
            mode = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode.st_mode) or getattr(mode, 'st_file_attributes', 0) & 0x400:
            raise ValueError(f'Symlink/reparse point is forbidden in baseline assets: {item}')


def _root(path):
    if path is None:
        raise ValueError('An explicit baseline asset directory is required')
    root = Path(os.path.abspath(os.fspath(path)))
    _no_links(root)
    return root


def _relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value or '\x00' in value:
        raise ValueError(f'Invalid relative asset path: {value!r}')
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or any(p in ('', '.', '..') for p in value.split('/')):
        raise ValueError(f'Path escape/absolute/noncanonical asset path: {value!r}')
    # Avoid Windows aliases/device paths even when validating a manifest on Linux.
    for part in path.parts:
        if part[-1:] in (' ', '.') or re.match(r'^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)', part, re.I):
            raise ValueError(f'Nonportable asset path: {value!r}')
    return value


def _asset_path(root, value):
    value = _relative(value)
    result = root.joinpath(*PurePosixPath(value).parts)
    _no_links(result)
    return result


def _walk_files(root):
    files = {}
    for folder, directories, names in os.walk(root, followlinks=False):
        folder = Path(folder)
        _no_links(folder)
        for name in directories + names:
            item = folder / name
            _no_links(item)
            mode = item.stat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise ValueError(f'Nonregular baseline resource: {item}')
        # Still check links inside ignored caches; never hide a linked resource.
        ignored = '__pycache__' in folder.relative_to(root).parts
        if not ignored:
            for name in names:
                item = folder / name
                relative = item.relative_to(root).as_posix()
                _relative(relative)
                if relative != MANIFEST_NAME:
                    files[relative] = item
    folded = [p.casefold() for p in files]
    if len(set(folded)) != len(folded):
        raise ValueError('Case-colliding asset paths are forbidden')
    return files


def _unique_json(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f'Duplicate manifest JSON key: {key}')
        value[key] = item
    return value


def _load_manifest(root):
    path = _asset_path(root, MANIFEST_NAME)
    if not path.is_file():
        raise FileNotFoundError(f'Missing baseline manifest: {path}. Run the evaluation online to prepare its '
                                'cache automatically, or use --prepare-baselines to prefetch assets.')
    if path.stat().st_size > _MAX_MANIFEST:
        raise ValueError('Baseline manifest is too large')
    try:
        result = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_json,
                            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f'Invalid baseline manifest JSON: {path}') from error
    if not isinstance(result, dict):
        raise ValueError('Baseline manifest must be a JSON object')
    return result


def _require_file(root, manifest, key, listed):
    path = _asset_path(root, manifest.get(key))
    if manifest[key] not in listed or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'Missing/empty or unlisted {key}: {path}')
    return path


def _require_dir(root, manifest, key, listed):
    path = _asset_path(root, manifest.get(key))
    if not path.is_dir() or not any(p.startswith(manifest[key] + '/') for p in listed):
        raise ValueError(f'Missing/empty {key}: {path}')
    return path


def _validate(name, root, variant):
    name, variant = _method_variant(name, variant)
    root = _root(root)
    manifest = _load_manifest(root)
    if type(manifest.get('schema_version')) is not int or manifest['schema_version'] != 1:
        raise ValueError('Unsupported baseline manifest schema_version (expected 1)')
    if manifest.get('method') != name or manifest.get('variant') != variant:
        raise ValueError(f'Baseline method/variant mismatch (expected {name}/{variant})')
    if manifest.get('source_commit') != SOURCE_COMMITS[name] or manifest.get('source_dir') != 'source':
        raise ValueError('Wrong source_commit/source_dir; the exact official pinned source is required')
    entries = manifest.get('files')
    if not isinstance(entries, list) or not entries:
        raise ValueError('Manifest files must be a nonempty list')
    expected, folded = {}, set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('Each manifest file must be an object')
        path = _relative(entry.get('path'))
        if path == MANIFEST_NAME or '__pycache__' in PurePosixPath(path).parts:
            raise ValueError('Manifest/cached bytecode must not be listed as an asset')
        digest = entry.get('sha256')
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ValueError(f'Invalid SHA256 for {path}')
        if path.casefold() in folded:
            raise ValueError(f'Duplicate/case-colliding manifest file: {path}')
        folded.add(path.casefold())
        if 'role' in entry and not isinstance(entry['role'], str):
            raise ValueError(f'Invalid file role for {path}')
        expected[path] = digest
    actual = _walk_files(root)
    if set(actual) != set(expected):
        missing, unlisted = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
        raise ValueError(f'Manifest inventory mismatch; missing={missing[:8]}, unlisted={unlisted[:8]}')
    hashes = {path: _sha256(file) for path, file in sorted(actual.items())}
    for path, digest in hashes.items():
        if digest != expected[path]:
            raise ValueError(f'SHA256 mismatch for baseline resource: {path}')
    _require_dir(root, manifest, 'source_dir', actual)
    if not any(p.startswith('source/') and p.endswith('.py') for p in actual):
        raise ValueError('Missing pinned source Python files')
    _require_file(root, manifest, 'config_path', actual)
    _require_file(root, manifest, 'checkpoint_path', actual)
    if not manifest['config_path'].startswith('source/'):
        raise ValueError('Baseline config_path must be in the pinned source directory')
    if name == 'maskmark':
        if manifest['config_path'] != 'source/configs/model/D_32bits.yaml':
            raise ValueError('MaskMark requires its official D_32bits config')
        record = manifest.get('provenance', {}).get('huggingface', {}).get(MASKMARK_HF_REPO, {})
        if (record.get('repo_id') != MASKMARK_HF_REPO or
                not isinstance(record.get('revision'), str) or not _SHA1.fullmatch(record['revision'])):
            raise ValueError('MaskMark requires a resolved Hugging Face commit SHA')
        if record.get('checkpoint') != 'D_32bits.pth':
            raise ValueError('MaskMark requires the official D_32bits.pth checkpoint')
        folder = record.get('local_dir')
        _relative(folder)
        if manifest['checkpoint_path'] != folder + '/D_32bits.pth':
            raise ValueError('MaskMark checkpoint_path must match its recorded Hugging Face artifact')
    return root, manifest, hashes


def validate_baseline_assets(name, root, variant=None):
    """Validate a complete local manifest without network or model imports.

    Returns ``(absolute_root: Path, manifest: dict)``; never loads pickle/torch.
    """
    root, manifest, _ = _validate(name, root, variant)
    return root, manifest


def inspect_baseline_assets(name, root, variant=None):
    """Return deterministic JSON-serializable identity of bytes actually checked."""
    root, manifest, hashes = _validate(name, root, variant)
    identity = {key: value for key, value in manifest.items() if key != 'files'}
    roles = {entry['path']: entry.get('role') for entry in manifest['files']}
    identity.update(root=str(root), manifest_sha256=_sha256(root / MANIFEST_NAME),
                    files=[dict(path=path, sha256=digest, **({'role': roles[path]} if roles[path] else {}))
                           for path, digest in sorted(hashes.items())])
    return identity


def _publish(temp, destination):
    """Atomically publish without clobbering even a concurrently created file."""
    os.link(temp, destination)
    temp.unlink()


def _download_file(url, destination, max_bytes):
    # Deliberately lazy: local verification needs no network; preparation may download.
    import urllib.request
    destination = Path(destination)
    _no_links(destination)
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite downloaded asset: {destination}')
    temp = destination.with_name(destination.name + '.part-' + uuid.uuid4().hex)
    digest, count = hashlib.sha256(), 0
    request = urllib.request.Request(url, headers={'User-Agent': 'PrivSteg-explicit-baseline-prepare/1'})
    with urllib.request.urlopen(request, timeout=120) as response, temp.open('xb') as output:
        if not response.geturl().startswith('https://'):
            raise ValueError('Baseline download redirected to a non-HTTPS URL')
        length = response.headers.get('Content-Length')
        if length is not None and (int(length) < 0 or int(length) > max_bytes):
            raise ValueError(f'Download exceeds byte limit: {url}')
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            count += len(block)
            if count > max_bytes:
                raise ValueError(f'Download exceeds byte limit: {url}')
            output.write(block)
            digest.update(block)
        if not count or (length is not None and count != int(length)):
            raise ValueError(f'Empty/truncated baseline download: {url}')
        output.flush()
        os.fsync(output.fileno())
    _publish(temp, destination)
    return {'url': url, 'sha256': digest.hexdigest(), 'size_bytes': count,
            'digest_authentication': 'local SHA256 only; no official publisher digest supplied'}


def _extract_source(archive, destination, name):
    import zipfile
    if destination.exists():
        raise FileExistsError(f'Source extraction requires a new empty directory: {destination}')
    destination.mkdir()
    expected_top = SOURCE_REPOS[name].split('/')[-1] + '-' + SOURCE_COMMITS[name]
    with zipfile.ZipFile(archive) as package:
        entries, seen, total = [], set(), 0
        if len(package.infolist()) > 20000:
            raise ValueError('Source archive has too many members')
        for item in package.infolist():
            # zipfile normalizes backslashes on Windows and truncates NUL names;
            # inspect the original header spelling before trusting its filename.
            original = item.orig_filename
            if '\\' in original or '\x00' in original:
                raise ValueError('Unsafe original source archive member path')
            member = item.filename[:-1] if item.is_dir() else item.filename
            _relative(member)
            parts = PurePosixPath(member).parts
            if parts[0] != expected_top:
                raise ValueError('Source archive does not match the pinned official repository/commit')
            mode = item.external_attr >> 16
            if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError(f'Symlink/nonregular member in source archive: {member}')
            if item.flag_bits & 1 or item.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError('Encrypted/unsupported source archive member')
            if member.casefold() in seen:
                raise ValueError(f'Duplicate/case-colliding source archive member: {member}')
            seen.add(member.casefold())
            total += item.file_size
            if item.file_size > _MAX_MEMBER or total > _MAX_EXTRACTED:
                raise ValueError('Source archive exceeds extraction byte limit')
            if len(parts) == 1:
                if not item.is_dir():
                    raise ValueError('Invalid source archive root')
                continue
            entries.append((item, '/'.join(parts[1:])))
        if not entries:
            raise ValueError('Empty source archive')
        # All paths/headers checked before writing the first downloaded member.
        for item, relative in entries:
            target = _asset_path(destination, relative)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            count = 0
            with package.open(item) as source, target.open('xb') as output:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    count += len(block)
                    if count > item.file_size or count > _MAX_MEMBER:
                        raise ValueError('Source archive expanded beyond its declared size')
                    output.write(block)
            if count != item.file_size:
                raise ValueError('Truncated source archive member')


def _official_source(name, root):
    directory = Path(tempfile.mkdtemp(prefix='source-download-', dir=str(root)))
    archive = directory / 'source.zip'
    url = f'https://codeload.github.com/{SOURCE_REPOS[name]}/zip/{SOURCE_COMMITS[name]}'
    provenance = _download_file(url, archive, _MAX_ARCHIVE)
    _extract_source(archive, root / 'source', name)
    provenance['archive_path'] = archive.relative_to(root).as_posix()
    return provenance


def _is_notice(path):
    name = PurePosixPath(path).name.lower()
    return name.startswith(('license', 'licence', 'copying', 'notice', 'readme'))


def _prepare_maskmark(root, manifest):
    try:
        from huggingface_hub import model_info, snapshot_download
    except ImportError as error:
        raise ImportError('MaskMark asset preparation requires huggingface_hub. '
                          'Run python -m pip install -r val/requirements.txt; '
                          'packages are never installed automatically.') from error
    repo = MASKMARK_HF_REPO
    try:
        info = model_info(repo_id=repo, revision='main')
        revision = info.sha
        if not isinstance(revision, str) or not _SHA1.fullmatch(revision):
            raise ValueError('metadata did not resolve an exact commit SHA')
        files = sorted({_relative(s.rfilename) for s in info.siblings})
    except Exception as error:
        raise RuntimeError(f'Cannot resolve official Hugging Face metadata for {repo}. '
                           'Artifact names/revisions are never guessed.') from error
    checkpoint = 'D_32bits.pth'
    if checkpoint not in files:
        raise ValueError(f'{repo}: official D_32bits.pth is missing; no substitution or finetuned variant')
    selected = sorted({checkpoint, *(p for p in files if _is_notice(p))})
    directory = Path(tempfile.mkdtemp(prefix='weights-download-', dir=str(root)))
    snapshot_download(repo_id=repo, revision=revision, local_dir=str(directory),
                      allow_patterns=selected)
    downloaded = _walk_files(directory)
    if any(p not in downloaded for p in selected):
        raise ValueError(f'{repo}: snapshot is missing selected resources')
    relative = directory.relative_to(root).as_posix()
    manifest.update(config_path='source/configs/model/D_32bits.yaml',
                    checkpoint_path=f'{relative}/{checkpoint}')
    manifest['provenance']['huggingface'] = {repo: {
        'repo_id': repo, 'revision': revision, 'files': selected,
        'checkpoint': checkpoint, 'local_dir': relative,
        'license_note': 'Code MIT; review preserved model card/notices for checkpoint-specific terms. '
                        'Do not infer a separate weights license solely from the source license.'}}


def _prepare_one(name, root, variant):
    manifest = {'schema_version': 1, 'method': name, 'variant': variant,
                'source_commit': SOURCE_COMMITS[name], 'source_dir': 'source',
                'provenance': {}, 'licensing': {
                    'notice': 'Preserve and review upstream code/model licenses before use or redistribution.',
                    'restrictions': (('WAM MIT variant weights: MIT; ' if variant == 'mit' else
                                      'WAM COCO variant weights: CC BY-NC; ') +
                                     'source code has its own preserved official license notices.'
                                     if name == 'wam' else
                                      'MaskMark source MIT; checkpoint-specific terms must be reviewed in '
                                      'the preserved official Hugging Face model card/license files.')}}
    manifest['provenance']['source'] = _official_source(name, root)
    if name == 'wam':
        config = root / 'source' / 'checkpoints' / 'params.json'
        if not config.is_file():
            raise ValueError('Pinned WAM checkpoints/params.json is missing; provide a verified offline manifest')
        directory = Path(tempfile.mkdtemp(prefix='weights-download-', dir=str(root)))
        checkpoint = directory / f'wam_{variant}.pth'
        url = f'https://dl.fbaipublicfiles.com/watermark_anything/wam_{variant}.pth'
        manifest['provenance']['checkpoint'] = _download_file(url, checkpoint, 4 * 1024 ** 3)
        manifest.update(config_path=config.relative_to(root).as_posix(),
                        checkpoint_path=checkpoint.relative_to(root).as_posix())
    else:
        _prepare_maskmark(root, manifest)
    manifest['files'] = [{'path': path, 'sha256': _sha256(file),
                          'role': 'license' if _is_notice(path) else ('source' if path.startswith('source/') else 'asset')}
                         for path, file in sorted(_walk_files(root).items())]
    temp = root / ('manifest.part-' + uuid.uuid4().hex)
    with temp.open('x', encoding='utf-8', newline='\n') as output:
        json.dump(manifest, output, indent=2, sort_keys=True, allow_nan=False)
        output.write('\n')
        output.flush()
        os.fsync(output.fileno())
    _publish(temp, root / MANIFEST_NAME)
    return inspect_baseline_assets(name, root, variant)


def prepare_baselines(names, assets_dirs, variants=None):
    """Download assets during online startup or explicit prefetch; never in adapters.

    names is an iterable of method names (or a comma-separated string), assets_dirs
    and variants are mappings keyed by method. Returns method -> JSON identity.
    Valid existing manifests are reused offline. Any other nonempty target is
    refused. Failed partial downloads are retained; retry into a NEW empty root.
    """
    if isinstance(names, str):
        names = [p.strip() for p in names.split(',') if p.strip()]
    names = list(names)
    variants = {} if variants is None else variants
    selected = [_method_variant(name, variants.get(name)) for name in names]
    if len({name for name, _ in selected}) != len(selected):
        raise ValueError('Duplicate baseline names')
    targets, results = {}, {}
    # Complete offline preflight before the first download (including all targets).
    for name, variant in selected:
        root = _root(assets_dirs.get(name))
        if root in targets.values() or any(root in p.parents or p in root.parents for p in targets.values()):
            raise ValueError('Baseline target directories must be distinct and nonoverlapping')
        targets[name] = root
        if root.exists() and not root.is_dir():
            raise ValueError(f'Baseline target is not a directory: {root}')
        if (root / MANIFEST_NAME).exists():
            results[name] = inspect_baseline_assets(name, root, variant)
        elif root.exists() and any(root.iterdir()):
            raise ValueError(f'Refusing nonempty target without a valid manifest: {root}. Use a new empty directory.')
    for name, variant in selected:
        if name in results:
            continue
        root = targets[name]
        root.mkdir(parents=True, exist_ok=True)
        _no_links(root)
        try:
            results[name] = _prepare_one(name, root, variant)
        except Exception as error:
            raise RuntimeError(f'Baseline preparation failed for {name} at {root}; partial files are preserved. '
                               f'Retry with a new empty directory or provide an offline manifest. {error}') from error
    return results
