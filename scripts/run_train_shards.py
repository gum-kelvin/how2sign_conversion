"""Sequential, fail-closed How2Sign shard runner; never deletes raw data.

Defaults reproduce the train-shard invocation. ``--split test --start 1 --end 8``
with explicit ``--root`` and ``--ledger`` runs the same verified download,
unpack, prepare and extraction path for the test split.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
import zlib

REVISION = '1231830fc1e8d77555a245ca22353b144e168111'
RESERVE = 50 * 1024**3
REPO = Path('/home/jupyter-gkelvin1/Ahhh/ViPo-SLT')
DATASET = Path('/home/jupyter-gkelvin1/Ahhh/data/how2sign')
ROOT = Path('/home/jupyter-gkelvin1/Ahhh/data/how2sign_evaluation/rolling-pilot-20261128')
LEDGER = ROOT / 'full-ledger'
PYTHON = '/opt/tljh/user/bin/python3'
CONVERTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONVERTER))
from how2sign_pipeline import artifacts, exclusions


def status(value, root=None, prefix='train'):
    root = ROOT if root is None else Path(root)
    value['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    path = root / f'{prefix}-runner-status.json'
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)
    print(json.dumps(value), flush=True)


def reserve(required=0, root=None):
    root = ROOT if root is None else Path(root)
    free = shutil.disk_usage(root).free
    if free - required < RESERVE:
        raise RuntimeError(f'50 GiB reserve would be breached: free={free}, additional={required}')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def crc32(path):
    crc = 0
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            crc = zlib.crc32(part, crc)
    return crc & 0xffffffff


def inventory(split='train', count=83):
    url = ('https://huggingface.co/api/datasets/aipieces/How2Sign/tree/' + REVISION +
           f'/{split}_raw_videos?recursive=true&expand=true&limit=100')
    with urllib.request.urlopen(url, timeout=60) as response:
        entries = json.load(response)
    result = {Path(e['path']).name: e for e in entries if e.get('type') == 'file'}
    expected = {f'shard_{n:03d}_{count:03d}.zip' for n in range(1, count + 1)}
    if set(result) != expected or any(not e.get('lfs', {}).get('oid') for e in result.values()):
        raise ValueError(f'pinned {split} mirror inventory is incomplete or lacks checksums')
    return result


def acquire(name, entry, split='train', root=None):
    root = ROOT if root is None else Path(root)
    archive = root / name
    partial = root / (name + '.partial')
    if not archive.exists():
        existing = partial.stat().st_size if partial.exists() else 0
        if existing > entry['size']:
            raise ValueError(f'{partial}: larger than expected')
        reserve(entry['size'] - existing, root)
        url = f'https://huggingface.co/datasets/aipieces/How2Sign/resolve/{REVISION}/{split}_raw_videos/{name}?download=true'
        if existing < entry['size']:
            subprocess.run(['curl', '--fail', '--location', '--retry', '5', '--retry-delay', '5',
                            '--continue-at', '-', '--output', str(partial), url], check=True)
        if partial.stat().st_size != entry['size'] or digest(partial) != entry['lfs']['oid']:
            raise ValueError(f'{partial}: size or SHA-256 mismatch; retained for review')
        os.rename(partial, archive)
    if archive.stat().st_size != entry['size'] or digest(archive) != entry['lfs']['oid']:
        raise ValueError(f'{archive}: size or SHA-256 mismatch')
    return archive


def unpack(archive, number, root=None):
    root = ROOT if root is None else Path(root)
    out = root / 'raw' / f'shard{number:03d}'
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        if not entries or any(x.is_dir() or PurePosixPath(x.filename).name != x.filename or
                              not x.filename.endswith('.mp4') for x in entries):
            raise ValueError(f'{archive}: unexpected archive entries')
        if len({x.filename for x in entries}) != len(entries):
            raise ValueError(f'{archive}: duplicate archive entries')
        needed = sum(x.file_size for x in entries if not (out / x.filename).exists())
        reserve(needed, root)
        for entry in entries:
            target = out / entry.filename
            if target.exists():
                if target.stat().st_size != entry.file_size or crc32(target) != entry.CRC:
                    raise ValueError(f'{target}: existing video differs from ZIP')
                continue
            reserve(entry.file_size, root)
            temp = out / (entry.filename + f'.partial-{os.getpid()}')
            with z.open(entry) as src, temp.open('xb') as dst:
                shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            if temp.stat().st_size != entry.file_size:
                raise ValueError(f'{temp}: extracted size mismatch')
            os.rename(temp, target)
    return out


def check_batch(batch):
    report = artifacts.validate(batch, repo_root=REPO, strict=False, require_features=True)
    source_path = batch / 'source_manifest.json'
    source = json.loads(source_path.read_text())
    decisions = json.loads((batch / 'crop_decisions.json').read_text())['decisions']
    preflight = {d['id'] for d in decisions if d.get('status') == 'skipped' and not d.get('feature')}
    expected = {s['fileid'] for s in source['samples']}
    excluded = exclusions.load(batch, expected)
    modes = {artifacts.SPLIT_TO_MODE[s['source_split']] for s in source['samples']}
    if len(modes) != 1:
        raise ValueError('batch mixes source splits')
    mode = modes.pop()
    missing = {}
    for name, dirname, _, _ in artifacts.FEATURES:
        marker = json.loads((batch / 'features' / dirname / 'extraction.json').read_text())
        config = marker['config']
        if config.get('source_hash') != digest(source_path) or marker.get('fingerprint') != hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()).hexdigest():
            raise ValueError(f'{name}: feature marker does not match source manifest')
        present = {p.stem for p in (batch / 'features' / dirname / mode).glob('*.npy')}
        absent = expected - present
        if set(excluded) & present:
            raise ValueError(f'{name}: excluded sample has an extracted feature')
        recorded = preflight | {d['id'] for d in decisions if d.get('status') == 'skipped' and d.get('feature') == name}
        unresolved = absent - set(excluded)
        if unresolved != recorded - set(excluded):
            raise ValueError(f'{name}: missing IDs do not match recorded skips or exclusions')
        missing[name] = len(unresolved)
    unexpected = [e for e in report['errors'] if not (': missing ' in e and ' feature file(s)' in e)]
    if unexpected:
        raise ValueError(f'batch validation failed: {unexpected[:3]}')
    return {'validation': 'needs_review' if any(missing.values()) else 'passed', 'missing': missing,
            'excluded': len(excluded), 'samples': len(expected),
            'adjusted': sum(d.get('status') == 'adjusted' for d in decisions)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='train')
    parser.add_argument('--start', type=int)
    parser.add_argument('--end', type=int)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--ledger', type=Path)
    args = parser.parse_args()
    counts = {'train': 83, 'val': 14, 'test': 8}
    count = counts[args.split]
    start = args.start if args.start is not None else (2 if args.split == 'train' else 1)
    end = args.end if args.end is not None else count
    if not 1 <= start <= end <= count:
        parser.error(f'shard range must be within 1..{count}')
    root = args.root or (ROOT if args.split == 'train' else ROOT / f'{args.split}-run')
    ledger = args.ledger or (LEDGER if args.split == 'train' else ROOT / f'{args.split}-ledger')
    prefix = args.split
    batch_prefix = f'{args.split}_shard'
    root.mkdir(parents=True, exist_ok=True)
    with (root / f'.{args.split}-runner.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'another {args.split}-shard runner is active')
        entries = inventory(args.split, count)
        for number in range(start, end + 1):
            name = f'shard_{number:03d}_{count:03d}.zip'
            batch_id = f'{batch_prefix}{number:03d}'
            batch = ledger / 'batches' / batch_id
            try:
                result_path = root / f'{prefix}-shard{number:03d}-result.json'
                if result_path.is_file():
                    result = check_batch(batch)
                    status({'shard': number, 'stage': 'previously_finished', **result}, root, prefix)
                    continue
                status({'shard': number, 'stage': 'download_verify', 'archive': name}, root, prefix)
                archive = acquire(name, entries[name], args.split, root)
                status({'shard': number, 'stage': 'unpack_verify'}, root, prefix)
                raw = unpack(archive, number, root)
                if not (batch / 'source_manifest.json').is_file():
                    from how2sign_pipeline.rolling import prepare_batch
                    prepared = prepare_batch(ledger, batch_id, args.split, raw, REPO)
                    (root / f'{prefix}-shard{number:03d}-inventory.json').write_text(
                        json.dumps(prepared, indent=2) + '\n')
                    status({'shard': number, 'stage': 'prepared', **prepared}, root, prefix)
                status({'shard': number, 'stage': 'extracting', 'batch': str(batch)}, root, prefix)
                env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
                command = [PYTHON, '-u', '-m', 'how2sign_pipeline', 'extract', '--repo-root', str(REPO),
                           '--dataset-root', str(DATASET), '--output-root', str(batch), '--features', 'clip,videomae',
                           '--splits', args.split, '--device', 'cuda:0', '--batch-size', '8', '--resume']
                with (root / f'{prefix}-shard{number:03d}-extract.log').open('a') as log:
                    subprocess.run(command, cwd=CONVERTER, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                result = check_batch(batch)
                status({'shard': number, 'stage': 'finished', **result}, root, prefix)
                _path = root / f'{prefix}-shard{number:03d}-result.json'
                _path.write_text(json.dumps(result, indent=2) + '\n')
            except Exception as exc:
                status({'shard': number, 'stage': 'stopped', 'error': f'{type(exc).__name__}: {exc}'}, root, prefix)
                raise
        status({'stage': 'range_finished', 'start': start, 'end': end}, root, prefix)


if __name__ == '__main__':
    main()
