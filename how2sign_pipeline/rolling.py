"""Rolling extraction inventory. Source videos are never deleted by this module."""
from pathlib import Path
import hashlib
import json
import os
import shutil

from . import artifacts
from .metadata import read_annotations

# Only these two specifically audited extractor revisions share this policy.
_ROUNDING_BUG_HASH = 'b93de7c5afb2729f79dbf165ce18cebf7ee79a53d4a59a05ab830e2351cc8b3b'
_ROUNDING_FIX_HASH = '51b25506d328faca2d510dd0616359245f14d7d7df320aefb47b82a487d820e1'
_PREFETCH_HASH = '01fb55535d593ab489aa42f59321f714446a3a16f40bd58f9f85d603f357fe27'


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def compatible_config(config, batch, source, dirname):
    """Normalize only audited one-ULP revisions, proving old boundary crops."""
    config = json.loads(json.dumps(config))
    config.pop('source_hash', None)
    code = config.get('code', {})
    revision = code.get('extraction.py')
    if revision not in (_ROUNDING_BUG_HASH, _ROUNDING_FIX_HASH, _PREFETCH_HASH):
        return config
    if config.get('crop_policy') != {'end_overrun_tolerance_seconds': 0.01, 'version': 1}:
        return config
    if revision == _ROUNDING_BUG_HASH:
        decisions = _read(batch / 'crop_decisions.json')['decisions']
        records = {r['fileid']: r for r in source['samples']}
        for decision in decisions:
            if decision.get('status') != 'adjusted':
                continue
            record = records.get(decision['id'])
            if record is None:
                raise ValueError('crop decision refers to unknown sample')
            mode = artifacts.SPLIT_TO_MODE[record['source_split']]
            if not (batch / 'features' / dirname / mode / (record['fileid'] + '.npy')).is_file():
                continue
            old_end = decision['duration']
            new_end = round(old_end * 1000000) * (1 / 1000000)
            if old_end == new_end:
                continue
            if old_end > new_end:
                raise ValueError(f'{record["fileid"]}: old boundary would have been rejected; review feature')
            try:
                import av
                from .extraction import equivalent_old_crop
                checked = dict(record, _crop_status='adjusted')
                if not equivalent_old_crop(checked, av):
                    raise ValueError(f'{record["fileid"]}: old and new boundary frames differ or source is unavailable')
            except ImportError as exc:
                raise ValueError('PyAV is required to audit previous boundary crops') from exc
    code['extraction.py'] = 'audited-rounding-compatible-v1'
    return config


def initialize(ledger_dir, dataset_root, annotations):
    """Record every expected annotation before selecting any media batch."""
    root = Path(dataset_root).resolve()
    ledger = Path(ledger_dir).resolve()
    artifacts._check_no_overlap(ledger, root, None)
    if (ledger / 'expected.json').exists():
        raise FileExistsError('expected ledger already exists')
    samples = []
    for split, annotation in annotations.items():
        samples.extend(read_annotations(annotation, split))
    if not samples:
        raise ValueError('no expected records')
    ids = [s['fileid'] for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate sample ID across expected splits')
    value = {'version': 1, 'dataset_root': str(root), 'samples': samples}
    _write(ledger / 'expected.json', value)
    return {'expected': len(samples), 'splits': {s: sum(x['source_split'] == s for x in samples)
                                                 for s in annotations}}


def prepare_batch(ledger_dir, batch_id, split, video_dir, repo_root):
    """Prepare an isolated batch; one full source video and its samples stay together."""
    ledger = Path(ledger_dir).resolve()
    expected = _read(ledger / 'expected.json')
    if not batch_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in batch_id):
        raise ValueError('batch ID must contain only letters, digits, underscore or hyphen')
    out = ledger / 'batches' / batch_id
    if out.exists():
        raise FileExistsError('batch already exists; resume extraction in the existing batch')
    videos = {}
    for path in Path(video_dir).resolve().rglob('*.mp4'):
        if path.stem in videos:
            raise ValueError(f'duplicate video name: {path.stem}')
        videos[path.stem] = path.resolve()
    records, hashes = [], {}
    for item in expected['samples']:
        if item['source_split'] != split or item['source_video'] not in videos:
            continue
        path = videos[item['source_video']]
        if path not in hashes:
            hashes[path] = _sha256(path)
        record = dict(item)
        record.update(folder=str(path), source_sha256=hashes[path], timing_reference='source_video', video_probe=None,
                      available_media=[str(path)], source_stat={'size': path.stat().st_size,
                                                               'mtime_ns': path.stat().st_mtime_ns})
        records.append(record)
    if not records:
        raise ValueError('no expected annotations match batch videos')
    # Reject duplicate sample membership across batches, including incomplete ones.
    ids = {r['fileid'] for r in records}
    for manifest in (ledger / 'batches').glob('*/source_manifest.json'):
        overlap = ids & {r['fileid'] for r in _read(manifest)['samples']}
        if overlap:
            raise ValueError(f'batch overlaps existing sample IDs: {sorted(overlap)[:5]}')
    report = {'dataset_root': expected['dataset_root'], 'samples': records, 'errors': []}
    result = artifacts.prepare(report, out, repo_root=repo_root, splits=[split], pilot=True)
    return {'batch': batch_id, 'samples': len(records), 'matched_videos': len({r['source_video'] for r in records}),
            'unmatched_videos': sorted(set(videos) - {r['source_video'] for r in records}), 'output': result['output_root']}


def assemble(ledger_dir, output_root, repo_root, *, required_splits=('train', 'val', 'test'),
             reserve_bytes=50 * 1024**3):
    """Fail closed unless all expected samples have compatible validated features."""
    ledger = Path(ledger_dir).resolve()
    output = Path(output_root).resolve()
    expected = _read(ledger / 'expected.json')
    artifacts._check_no_overlap(output, expected['dataset_root'], repo_root)
    if output.exists():
        raise FileExistsError('final output already exists; choose a new path')
    wanted = {r['fileid']: r for r in expected['samples']}
    missing_splits = set(required_splits) - {r['source_split'] for r in expected['samples']}
    if missing_splits:
        raise ValueError(f'expected ledger lacks required splits: {sorted(missing_splits)}')
    found, features, configurations = {}, [], {}
    batches = sorted((ledger / 'batches').glob('*/source_manifest.json'))
    for manifest_path in batches:
        batch = manifest_path.parent
        source = _read(manifest_path)
        artifacts.validate(batch, repo_root=repo_root, strict=True, require_features=True)
        for name, dirname, width_key, enabled in artifacts.FEATURES:
            marker = _read(batch / 'features' / dirname / 'extraction.json')
            config = dict(marker['config'])
            if config.get('source_hash') != _sha256(manifest_path):
                raise ValueError(f'{batch}: {name} marker does not match batch manifest')
            fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            if marker.get('fingerprint') != fingerprint:
                raise ValueError(f'{batch}: {name} marker fingerprint is invalid')
            config = compatible_config(config, batch, source, dirname)
            if name in configurations and configurations[name] != config:
                raise ValueError(f'incompatible {name} settings across batches')
            configurations[name] = config
        for record in source['samples']:
            fileid = record['fileid']
            if fileid not in wanted or fileid in found:
                raise ValueError(f'unexpected or duplicate sample ID {fileid}')
            for key in ('source_id', 'source_video', 'source_split', 'start', 'end', 'text', 'original_info'):
                if record.get(key) != wanted[fileid].get(key):
                    raise ValueError(f'{fileid}: batch metadata differs from expected: {key}')
            found[fileid] = record
            mode = artifacts.SPLIT_TO_MODE[record['source_split']]
            for _, dirname, _, _ in artifacts.FEATURES:
                features.append((batch / 'features' / dirname / mode / (fileid + '.npy'), dirname, mode, fileid))
    missing = set(wanted) - set(found)
    if missing:
        raise ValueError(f'incomplete expected dataset: {len(missing)} samples missing; examples {sorted(missing)[:5]}')
    if not features:
        raise ValueError('no validated features')
    # Final output is a separate, independent copy: preserve the disk reserve.
    required_bytes = sum(source.stat().st_size for source, _, _, _ in features)
    parent = output.parent
    if not parent.is_dir():
        raise ValueError('final output parent directory does not exist')
    if shutil.disk_usage(parent).free - required_bytes < reserve_bytes:
        raise ValueError('insufficient free space to copy features while preserving disk reserve')
    records = [found[r['fileid']] for r in expected['samples']]
    report = {'dataset_root': expected['dataset_root'], 'samples': records, 'errors': []}
    splits = [s for s in artifacts.SOURCE_SPLITS if any(r['source_split'] == s for r in records)]
    artifacts.prepare(report, output, repo_root=repo_root, splits=splits)
    for source, dirname, mode, fileid in features:
        target = output / 'features' / dirname / mode / (fileid + '.npy')
        target.parent.mkdir(parents=True, exist_ok=True)
        # Copies remain independent if a batch is later archived or modified.
        shutil.copy2(source, target)
    artifacts.validate(output, repo_root=repo_root, strict=True, require_features=True)
    pilot = set(required_splits) != set(artifacts.SOURCE_SPLITS)
    marker = 'ROLLING_PILOT_COMPLETE.json' if pilot else 'ROLLING_COMPLETE.json'
    _write(output / marker, {'samples': len(records), 'batches': len(batches), 'pilot': pilot})
    return {'output': str(output), 'samples': len(records), 'batches': len(batches)}
