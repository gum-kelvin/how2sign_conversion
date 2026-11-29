"""Back up validated raw shards, then remove only verified local ZIP members."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time
import zipfile

import run_train_shards as runner

REMOTE = 'researchdrive:ViPo-SLT-backups/raw-train/' + runner.REVISION


def record(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temp, path)


def remote_sha256(remote):
    proc = subprocess.Popen(['rclone', 'cat', remote], stdout=subprocess.PIPE)
    h, size = hashlib.sha256(), 0
    try:
        for part in iter(lambda: proc.stdout.read(4 * 1024 * 1024), b''):
            h.update(part)
            size += len(part)
    finally:
        proc.stdout.close()
    if proc.wait() != 0:
        raise RuntimeError('Drive readback failed; local raw data retained')
    return h.hexdigest(), size


def clean_shard(number, expected):
    root = runner.ROOT
    batch = runner.LEDGER / 'batches' / f'train_shard{number:03d}'
    archive = root / f'shard_{number:03d}_083.zip'
    raw = root / 'raw' / f'shard{number:03d}'
    certificate_path = root / f'train-shard{number:03d}-backup.json'
    remote = REMOTE + '/' + archive.name
    entry = expected[archive.name]
    expected_hash, expected_size = entry['lfs']['oid'], entry['size']
    manifest_path = batch / 'source_manifest.json'
    manifest_hash = runner.digest(manifest_path)
    if certificate_path.exists():
        cert = json.loads(certificate_path.read_text())
        if (cert.get('sha256') != expected_hash or cert.get('size') != expected_size or
                cert.get('manifest_sha256') != manifest_hash or cert.get('remote') != remote):
            raise ValueError('backup certificate does not match expected shard')
        if cert.get('status') == 'cleaned':
            return cert
    else:
        if not archive.is_file() or archive.is_symlink():
            raise ValueError('local archive missing or is a symlink; no deletion')
        if archive.stat().st_size != expected_size or runner.digest(archive) != expected_hash:
            raise ValueError('local archive SHA-256 mismatch; no deletion')
        with zipfile.ZipFile(archive) as z:
            infos = z.infolist()
            if not infos or any(x.is_dir() or PurePosixPath(x.filename).name != x.filename or
                                not x.filename.endswith('.mp4') for x in infos):
                raise ValueError('unexpected ZIP members; no deletion')
            if len({x.filename for x in infos}) != len(infos):
                raise ValueError('duplicate ZIP members; no deletion')
            members = [{'name': x.filename, 'size': x.file_size, 'crc32': x.CRC} for x in infos]
        cert = {'shard': number, 'archive': str(archive), 'raw_dir': str(raw), 'remote': remote,
                'sha256': expected_hash, 'size': expected_size, 'manifest_sha256': manifest_hash,
                'members': members, 'status': 'pending_backup'}
    if runner.check_batch(batch)['validation'] != 'passed':
        raise ValueError('feature validation not fully passed; raw data retained')
    if archive.exists():
        if archive.is_symlink() or archive.stat().st_size != expected_size or runner.digest(archive) != expected_hash:
            raise ValueError('archive changed; no deletion')
        subprocess.run(['rclone', 'copyto', '--immutable', '--retries', '3', str(archive), remote], check=True)
    elif cert.get('status') != 'backup_verified':
        raise ValueError('local archive absent before verified backup; no deletion')
    actual_hash, actual_size = remote_sha256(remote)
    if actual_hash != expected_hash or actual_size != expected_size:
        raise ValueError('Drive readback SHA-256/size mismatch; raw data retained')
    if runner.check_batch(batch)['validation'] != 'passed':
        raise ValueError('feature validation changed; raw data retained')
    cert['status'] = 'backup_verified'
    cert['verified_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    record(certificate_path, cert)
    # Exact validated member names only. No recursive removal, globs, or symlinks.
    if raw.is_symlink() or raw.parent.is_symlink():
        raise ValueError('raw directory is a symlink; refusing deletion')
    source = json.loads(manifest_path.read_text())
    matched = {sample['source_video'] for sample in source['samples']}
    retained = []
    removed = []
    for member in cert['members']:
        name = member['name']
        if PurePosixPath(name).name != name or not name.endswith('.mp4'):
            raise ValueError('unsafe certificate member; refusing deletion')
        path = raw / name
        if Path(name).stem not in matched:
            retained.append(str(path))
            continue
        if path.exists():
            if path.is_symlink() or path.stat().st_size != member['size'] or runner.crc32(path) != member['crc32']:
                raise ValueError(f'{path}: changed since backup; refusing deletion')
            path.unlink()
        removed.append(str(path))
    if archive.exists():
        if archive.is_symlink() or archive.stat().st_size != expected_size or runner.digest(archive) != expected_hash:
            raise ValueError('archive changed before cleanup; refusing deletion')
        archive.unlink()
    removed.append(str(archive))
    if raw.is_dir() and not any(raw.iterdir()):
        raw.rmdir()
    cert['status'] = 'cleaned'
    cert['cleaned_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    cert['removed_paths'] = removed
    cert['retained_unmatched_video_paths'] = retained
    record(certificate_path, cert)
    print(json.dumps({'shard': number, 'status': 'cleaned', 'remote': remote,
                      'removed_paths': removed, 'retained_unmatched': retained}), flush=True)
    return cert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    with (runner.ROOT / '.backup-cleanup.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = runner.inventory()
        while True:
            for number in range(1, 84):
                cert = runner.ROOT / f'train-shard{number:03d}-backup.json'
                if cert.exists() and json.loads(cert.read_text()).get('status') == 'cleaned':
                    continue
                batch = runner.LEDGER / 'batches' / f'train_shard{number:03d}'
                result = runner.ROOT / f'train-shard{number:03d}-result.json'
                if number == 1:
                    if subprocess.run(['tmux', 'has-session', '-t', 'h2s-shard001-backup'],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                        continue
                    if not (batch / 'reports/validation_report.json').is_file():
                        continue
                elif not result.is_file() or json.loads(result.read_text()).get('validation') != 'passed':
                    # A needs-review result can be under active repair; do not
                    # inspect or clean it until the runner marks it passed.
                    continue
                try:
                    if runner.check_batch(batch)['validation'] == 'passed':
                        print(f'Backing up and verifying shard {number}', flush=True)
                        clean_shard(number, expected)
                    else:
                        print(f'Shard {number} has skips; keeping raw data for review', flush=True)
                except Exception as exc:
                    print(f'Shard {number} backup/cleanup stopped safely: {type(exc).__name__}: {exc}', flush=True)
                    raise
            if args.once:
                break
            time.sleep(30)


if __name__ == '__main__':
    main()
