#!/usr/bin/env python3
"""Audit needs-review train batches under the audited crop policy.

Read-only by default. The write modes are deliberately separate:

  --write-exclusions  record why a sample cannot be extracted from the media
  --recheck           rewrite a result file once the batch validates as passed
  --extract           run the repair extraction for clamped/fallback samples

Every repair is recorded in the batch's crop_decisions.json by the extractor.
Exclusions are recorded in the batch's exclusions.json and never delete an
annotation or source record.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

CONVERTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CONVERTER))
sys.path.insert(0, str(CONVERTER / 'scripts'))
from how2sign_pipeline import artifacts, exclusions, extraction  # noqa: E402

DEFAULT_ROOT = Path('/home/jupyter-gkelvin1/Ahhh/data/how2sign_evaluation/rolling-pilot-20261128')
DEFAULT_LEDGER = DEFAULT_ROOT / 'full-ledger'
DEFAULT_DATASET = Path('/home/jupyter-gkelvin1/Ahhh/data/how2sign')
DEFAULT_REPO = Path('/home/jupyter-gkelvin1/Ahhh/ViPo-SLT')
DEFAULT_PYTHON = '/opt/tljh/user/bin/python3'
GIB = 2 ** 30


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temp, path)


def read_timing(path):
    result = {}
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream, delimiter='\t')
        fields = set(reader.fieldnames or ())
        if not {'SENTENCE_NAME', 'START', 'END'} <= fields:
            raise ValueError(f'{path}: expected SENTENCE_NAME, START and END columns')
        for row in reader:
            result[row['SENTENCE_NAME']] = (float(row['START']), float(row['END']))
    return result


def batch_number(path):
    return int(Path(path).name.rsplit('shard', 1)[-1])


def feature_present(batch, fileid, split):
    mode = artifacts.SPLIT_TO_MODE[split]
    return [name for name, dirname, _, _ in artifacts.FEATURES
            if (batch / 'features' / dirname / mode / (fileid + '.npy')).is_file()]


def probe(path):
    import av
    with av.open(path) as container:
        streams = container.streams.video
        duration = container.duration * (1 / av.time_base) if container.duration is not None else None
        rate = float(streams[0].average_rate) if streams and streams[0].average_rate else None
        return duration, rate


def classify_batch(batch, timing, split='train'):
    """Return one record per distinct skipped sample and a proposed action."""
    source = read_json(batch / 'source_manifest.json', {})
    decisions = read_json(batch / 'crop_decisions.json', {}).get('decisions', [])
    samples = {s['fileid']: s for s in source.get('samples', [])}
    rows = {}
    for decision in decisions:
        if decision.get('status') != 'skipped':
            continue
        fileid = decision.get('id')
        if not fileid:
            continue
        row = rows.setdefault(fileid, {'id': fileid, 'feature_skips': [],
                                       'crop': None, 'sample': samples.get(fileid)})
        if decision.get('feature'):
            row['feature_skips'].append(decision)
        elif row['crop'] is None:
            row['crop'] = decision
    result = []
    mode = artifacts.SPLIT_TO_MODE[split]
    for fileid in sorted(set(samples) - set(rows)):
        missing = [name for name, dirname, _, _ in artifacts.FEATURES
                   if not (batch / 'features' / dirname / mode / (fileid + '.npy')).is_file()]
        if missing:
            sample = samples[fileid]
            rows[fileid] = {'id': fileid, 'feature_skips': [], 'crop': None, 'sample': sample,
                            'pending_features': missing}
    for fileid, row in rows.items():
        sample = row['sample'] or {}
        crop = row['crop'] or {}
        reason = crop.get('reason') or (row['feature_skips'][0].get('reason') if row['feature_skips'] else 'unknown')
        start = crop.get('start', sample.get('start'))
        end = crop.get('original_end', sample.get('end'))
        duration = crop.get('duration')
        frame_rate = crop.get('frame_rate')
        video = crop.get('video') or sample.get('folder')
        if duration is None and video and Path(video).is_file():
            try:
                duration, probed_rate = probe(video)
                frame_rate = frame_rate or probed_rate
            except Exception:
                duration = None
        action = 'exclude'
        detail = reason
        if row.get('pending_features'):
            action = 'repair'
            detail = 'pending_feature'
        elif feature_present(batch, fileid, split):
            action = 'manual'
            detail = 'feature already exists for a skipped sample'
        elif duration is None or start is None or end is None:
            action = 'exclude'
            detail = 'unknown_video_duration'
        elif reason == 'empty_video_decode':
            if frame_rate and end - start < 1 / frame_rate - 1e-9 and start < duration:
                action = 'repair'
                detail = 'end_extended_to_frame'
            else:
                action = 'exclude'
                detail = 'empty_video_decode'
        elif start >= duration:
            original = timing.get(sample.get('source_id'))
            if original and original[0] < duration and original[1] <= duration + 1e-9:
                action = 'repair'
                detail = 'original_timing_fallback'
            else:
                action = 'exclude'
                detail = 'start_at_or_beyond_video_end'
        else:
            overrun = max(0.0, end - duration)
            if overrun <= extraction.CROP_CLAMP_LIMIT_SECONDS + 1e-9:
                action = 'repair'
                detail = 'end_clamped_to_duration'
            else:
                original = timing.get(sample.get('source_id'))
                if original and original[0] < duration and original[1] <= duration + 1e-9:
                    action = 'repair'
                    detail = 'original_timing_fallback'
                else:
                    action = 'exclude'
                    detail = 'end_overrun_exceeds_limit'
        result.append({'id': fileid, 'source_id': sample.get('source_id'),
                       'source_video': sample.get('source_video'), 'video': video,
                       'start': start, 'end': end, 'duration': duration,
                       'overrun_seconds': None if duration is None else max(0.0, (end or 0) - duration),
                       'reason': reason, 'action': action, 'detail': detail,
                       'original_timing': timing.get(sample.get('source_id')),
                       'feature_skips': len(row['feature_skips'])})
    return sorted(result, key=lambda item: item['id'])


def collect(args):
    timing = read_timing(args.timing) if args.timing else {}
    status = read_json(args.root / f'{args.split}-runner-status.json', {})
    active = status.get('shard') if status.get('stage') in (
        'download_verify', 'unpack_verify', 'prepared', 'extracting') else None
    batches = {}
    for path in sorted((args.ledger / 'batches').glob(f'{args.split}_shard*')):
        number = batch_number(path)
        if args.shards and number not in args.shards:
            continue
        if number == active:
            print(f'shard {number}: skipped because extraction is active', flush=True)
            continue
        if not (path / 'source_manifest.json').is_file():
            continue
        rows = classify_batch(path, timing, args.split)
        if rows:
            batches[number] = rows
    return batches


def summarize(batches):
    counts = {'repair': 0, 'exclude': 0, 'manual': 0}
    shard_counts = {}
    for number, rows in batches.items():
        here = {'repair': 0, 'exclude': 0, 'manual': 0}
        for row in rows:
            counts[row['action']] += 1
            here[row['action']] += 1
        shard_counts[number] = here
    return counts, shard_counts


def retention_bytes(root, numbers):
    total = 0
    for number in numbers:
        paths = [root / 'raw' / f'shard{number:03d}', *root.glob(f'shard_{number:03d}_*.zip')]
        for path in paths:
            if not path.exists():
                continue
            if path.is_dir():
                total += sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
            else:
                total += path.stat().st_size
    return total


def write_exclusions(batch, rows, args):
    source = read_json(batch / 'source_manifest.json', {})
    expected = {s['fileid'] for s in source.get('samples', [])}
    existing = exclusions.load(batch, expected)
    entries = list(existing.values())
    known = set(existing)
    per_video = {}
    for row in rows:
        if row['action'] == 'exclude':
            per_video[row['source_video']] = per_video.get(row['source_video'], 0) + 1
    added = 0
    for row in rows:
        if row['action'] != 'exclude' or row['id'] in known:
            continue
        evidence = {'video': row['video'], 'start_seconds': row['start'],
                    'end_seconds': row['end'], 'duration_seconds': row['duration'],
                    'overrun_seconds': row['overrun_seconds'],
                    'original_timing': row['original_timing'],
                    'source_video_skips': per_video.get(row['source_video'], 0),
                    'crop_reason': row['reason']}
        if row['video'] and Path(row['video']).is_file():
            evidence['video_size_bytes'] = Path(row['video']).stat().st_size
        entries.append(exclusions.entry(
            row['id'], row['reason'] if row['reason'] in exclusions.REASONS else 'annotation_mismatch',
            evidence, recoverable=True, decided_by=args.decided_by,
            source_id=row['source_id']))
        known.add(row['id'])
        added += 1
    if added:
        exclusions.write(batch, entries, policy={'version': extraction.CROP_POLICY_VERSION,
                                                 'clamp_limit_seconds': extraction.CROP_CLAMP_LIMIT_SECONDS,
                                                 'source': 'review_shards.py'})
    return added


def extract_repairs(batches, args):
    done = []
    for number, rows in batches.items():
        repairs = [row for row in rows if row['action'] == 'repair']
        if not repairs:
            continue
        batch = args.ledger / 'batches' / f'train_shard{number:03d}'
        command = [args.python, '-u', '-m', 'how2sign_pipeline', 'extract',
                   '--repo-root', str(args.repo), '--dataset-root', str(args.dataset),
                   '--output-root', str(batch), '--features', 'clip,videomae',
                   '--splits', args.split, '--device', args.device, '--batch-size', '8', '--resume']
        if args.timing:
            # Deterministic across reruns: a failed attempt must not hide a
            # fallback candidate by rewriting the decision file.
            command += ['--original-timing', str(args.timing)]
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
        log = args.root / f'train-shard{number:03d}-review.log'
        print(f'extracting shard {number}: {len(repairs)} repair(s) -> {log}', flush=True)
        with log.open('a') as stream:
            subprocess.run(command, cwd=CONVERTER, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        done.append(number)
    return done


def recheck(batches, args):
    import run_train_shards as runner
    numbers = set(batches) | set(args.shards)
    if not args.shards:
        numbers |= {int(path.name.split('-shard')[1][:3]) for path in args.root.glob(f'{args.split}-shard*-result.json')
                    if read_json(path, {}).get('validation') != 'passed'}
    passed = []
    for number in sorted(numbers):
        batch = args.ledger / 'batches' / f'{args.split}_shard{number:03d}'
        result = runner.check_batch(batch)
        result_path = args.root / f'{args.split}-shard{number:03d}-result.json'
        if result['validation'] == 'passed':
            write_json(result_path, result)
            passed.append(number)
        else:
            print(f'shard {number}: still needs review {result["missing"]}', flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='train')
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--ledger', type=Path, default=DEFAULT_LEDGER)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--repo', type=Path, default=DEFAULT_REPO)
    parser.add_argument('--python', default=DEFAULT_PYTHON)
    parser.add_argument('--timing', type=Path, default=None,
                        help='original timing CSV; defaults to the train CSV for --split train')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shards', default='', help='comma separated shard numbers')
    parser.add_argument('--decided-by', default='review_shards.py crop policy v2 (project lead instruction)')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--write-exclusions', action='store_true')
    parser.add_argument('--recheck', action='store_true')
    parser.add_argument('--extract', action='store_true')
    args = parser.parse_args()
    if args.timing is None and args.split == 'train':
        args.timing = DEFAULT_DATASET / 'how2sign_train.csv'
    args.shards = {int(x) for x in args.shards.split(',') if x} if args.shards else set()
    batches = collect(args)
    counts, shard_counts = summarize(batches)
    numbers = sorted(batches)
    report = {'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'shards': numbers, 'counts': counts, 'per_shard': shard_counts,
              'retained_gib': round(retention_bytes(args.root, numbers) / GIB, 2),
              'policy': extraction.crop_policy(False)}
    print(json.dumps({k: report[k] for k in ('time_utc', 'counts', 'retained_gib')}, indent=2))
    for number in numbers:
        print(f'  shard {number:3d}: {shard_counts[number]}')
    if args.report:
        write_json(args.report, {**report, 'samples': {str(k): v for k, v in batches.items()}})
        print('wrote', args.report)
    if args.extract:
        print('repaired shards', extract_repairs(batches, args))
        batches = collect(args)
    if args.write_exclusions:
        added = {number: write_exclusions(args.ledger / 'batches' / f'{args.split}_shard{number:03d}', rows, args)
                 for number, rows in batches.items()}
        print('exclusions added', {k: v for k, v in added.items() if v})
        batches = collect(args)
    if args.recheck:
        print('passed shards', recheck(batches, args))


if __name__ == '__main__':
    main()
