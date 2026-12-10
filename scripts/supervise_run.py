"""Bounded local recovery and progress reporting for the How2Sign train run.

This does not replace an OS service; email submission is optional.
"""
import fcntl
from email.message import EmailMessage
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

import run_train_shards as runner

ROOT = runner.ROOT
PAUSE = ROOT / 'supervisor.pause'
MAX_RESTARTS = 3
WINDOW = 3600
INTERVAL = 60


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(tmp, path)


def alert(kind, detail):
    event = {'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             'kind': kind, 'detail': detail}
    with (ROOT / 'supervisor-alerts.jsonl').open('a') as stream:
        stream.write(json.dumps(event) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(event), flush=True)
    recipient = os.environ.get('H2S_ALERT_EMAIL')
    if recipient:
        message = EmailMessage()
        message['To'] = recipient
        message['Subject'] = f'How2Sign conversion alert: {kind}'
        message.set_content(f"Time (UTC): {event['time_utc']}\n{detail}\n")
        try:
            subprocess.run(['/usr/sbin/sendmail', '-t'], input=message.as_bytes(),
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           timeout=10, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f'Could not submit email alert: {exc}', flush=True)


def active(session):
    return subprocess.run(['tmux', 'has-session', '-t', session],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def lock_held(name):
    with (ROOT / name).open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def retryable(status):
    stage = status.get('stage')
    if stage == 'range_finished':
        return False
    if stage != 'stopped':
        return True  # Unexpected loss during a previously active stage.
    error = status.get('error', '')
    return any(s in error for s in ('TimeoutError', 'ConnectionResetError', 'ConnectionError',
                                    'RemoteDisconnected', 'exit status 6.', 'exit status 7.',
                                    'exit status 18.', 'exit status 28.', 'exit status 35.',
                                    'exit status 52.', 'exit status 56.', 'exit status 92.'))


def launch(session, script, log, args=()):
    cmd = ['env', 'PYTHONDONTWRITEBYTECODE=1', runner.PYTHON, '-u', str(runner.CONVERTER / 'scripts' / script), *args]
    command = ' '.join(shlex.quote(s) for s in cmd) + ' >> ' + shlex.quote(str(ROOT / log)) + ' 2>&1'
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(runner.CONVERTER), command], check=True)


def last_extraction_activity(shard):
    """Observe both log output and newly written feature files."""
    paths = [ROOT / f'train-shard{shard:03d}-extract.log']
    batch = runner.LEDGER / 'batches' / f'train_shard{shard:03d}'
    for _, dirname, _, _ in runner.artifacts.FEATURES:
        paths.extend((batch / 'features' / dirname / 'train').glob('*.npy'))
    times = []
    for path in paths:
        try:
            times.append(path.stat().st_mtime)
        except FileNotFoundError:
            pass
    return max(times, default=None)


def snapshot(run_status, disk_sample=None):
    completed = []
    for path in sorted(ROOT.glob('train-shard*-result.json')):
        result = read_json(path, {})
        completed.append({'shard': int(path.name[11:14]), 'samples': result.get('samples', 0),
                          'validation': result.get('validation'), 'missing': result.get('missing')})
    first = runner.LEDGER / 'batches/train_shard001/reports/validation_report.json'
    if first.is_file() and not any(x['shard'] == 1 for x in completed):
        result = read_json(first, {})
        completed.insert(0, {'shard': 1, 'samples': result.get('splits', {}).get('train', {}).get('count', 0),
                             'validation': 'passed' if result.get('ok') else 'needs_review'})
    number = run_status.get('shard')
    current = None
    if isinstance(number, int):
        batch = runner.LEDGER / 'batches' / f'train_shard{number:03d}'
        source = read_json(batch / 'source_manifest.json', {})
        current = {'shard': number, 'stage': run_status.get('stage'), 'expected': len(source.get('samples', []))}
        for name, dirname, _, _ in runner.artifacts.FEATURES:
            current[name] = len(list((batch / 'features' / dirname / 'train').glob('*.npy')))
        current['skip_decisions'] = sum(d.get('status') == 'skipped' for d in
                                        read_json(batch / 'crop_decisions.json', {}).get('decisions', []))
    backed_up = sum(read_json(p, {}).get('status') == 'cleaned' for p in ROOT.glob('train-shard*-backup.json'))
    now = time.time()
    free = shutil.disk_usage(ROOT).free
    value = {'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now)),
             'paused': PAUSE.exists(), 'runner_active': active('h2s-train-runner'),
             'backup_active': active('h2s-verified-backup'), 'current': current,
             'completed': completed, 'raw_backups_cleaned': backed_up, 'runner_status': run_status,
             'review_backlog': {'count': sum(x['validation'] != 'passed' for x in completed),
                                'shards': [x['shard'] for x in completed if x['validation'] != 'passed']},
             'free_bytes': free, 'reserved_bytes': runner.RESERVE}
    if disk_sample and disk_sample.get('time') and disk_sample.get('free', 0) > free:
        rate = (disk_sample['free'] - free) / max(1, now - disk_sample['time'])
        if rate > 0:
            value['reserve_eta_hours'] = round((free - runner.RESERVE) / rate / 3600, 1)
    return value


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / '.supervisor.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = ROOT / 'supervisor-state.json'
        state = read_json(state_path, {'runner_restarts': [], 'backup_restarts': [], 'last_alert': {}})
        while True:
            now = time.time()
            run_status = read_json(ROOT / 'train-runner-status.json', {})
            data = snapshot(run_status, state.get('disk_sample'))
            write_json(ROOT / 'progress-summary.json', data)
            last_alert = state.setdefault('last_alert', {})
            backlog = data['review_backlog']
            if backlog['count'] and now - last_alert.get('review:backlog', 0) >= 6 * WINDOW:
                alert('review', f"{backlog['count']} train shard(s) need review: {backlog['shards']}; "
                      'raw archives stay pinned until they are repaired or excluded (scripts/review_shards.py)')
                last_alert['review:backlog'] = now
            eta = data.get('reserve_eta_hours')
            if eta is not None and eta < 48 and now - last_alert.get('disk:reserve', 0) >= 6 * WINDOW:
                alert('disk', f'projected {eta} h until the 50 GiB reserve at the recent consumption rate; '
                      f"free={data['free_bytes'] / 2**30:.1f} GiB")
                last_alert['disk:reserve'] = now
            sample = state.get('disk_sample')
            if not sample or now - sample.get('time', 0) >= WINDOW:
                state['disk_sample'] = {'time': now, 'free': data['free_bytes']}
            if data['runner_active'] and run_status.get('stage') == 'extracting':
                shard = run_status.get('shard')
                last_activity = last_extraction_activity(shard) if isinstance(shard, int) else None
                if last_activity is not None and now - last_activity > 900:
                    key = 'runner:stalled'
                    if now - state['last_alert'].get(key, 0) >= WINDOW:
                        alert('runner', f'No extraction log or feature file update for 15 minutes on shard {shard}; inspect before intervening')
                        state['last_alert'][key] = now
            for role, session, script, log, args in (
                ('runner', 'h2s-train-runner', 'run_train_shards.py', 'train-runner.log', ('--start', '2', '--end', '83')),
                ('backup', 'h2s-verified-backup', 'backup_completed_shards.py', 'verified-backup.log', ())):
                if data[role + '_active'] or data['paused']:
                    continue
                reason = None
                if role == 'runner' and run_status.get('stage') == 'range_finished':
                    continue
                if role == 'runner' and not retryable(run_status):
                    reason = 'runner reported completion or a non-retryable error; inspect train-runner-status.json'
                if lock_held('.train-runner.lock' if role == 'runner' else '.backup-cleanup.lock'):
                    reason = 'worker lock is held without its tmux session; inspect the existing process'
                if role == 'backup':
                    text = (ROOT / log).read_text(errors='replace')[-4096:] if (ROOT / log).exists() else ''
                    if any('backup/cleanup stopped safely:' in line for line in text.splitlines()[-15:]):
                        reason = 'backup reported a safety failure; inspect verified-backup.log'
                attempts = [t for t in state[role + '_restarts'] if now - t < WINDOW]
                if len(attempts) >= MAX_RESTARTS:
                    reason = 'restart limit reached; manual review required'
                if reason:
                    key = role + ':' + reason
                    if now - state['last_alert'].get(key, 0) >= WINDOW:
                        alert(role, reason)
                        state['last_alert'][key] = now
                else:
                    try:
                        launch(session, script, log, args)
                        attempts.append(now)
                        alert(role, f'automatically restarted {session}; attempt {len(attempts)}/{MAX_RESTARTS} in one hour')
                    except (OSError, subprocess.CalledProcessError) as exc:
                        attempts.append(now)
                        alert(role, f'restart failed: {exc}')
                state[role + '_restarts'] = attempts
            write_json(state_path, state)
            time.sleep(INTERVAL)


if __name__ == '__main__':
    main()
