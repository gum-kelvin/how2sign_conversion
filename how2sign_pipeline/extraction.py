"""Bounded orchestration of the repository's existing CLIP and VideoMAE readers."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import math
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from types import SimpleNamespace

FEATURES = {'clip': ('vit_extract_feature', 'clip-vit-large-patch14_feat_How2Sign', 'openai/clip-vit-large-patch14', 2048), 'videomae': ('mae_extract_feature', 'mae_feat_How2Sign', 'MCG-NJU/videomae-large', 1024)}
CROP_TOLERANCE_SECONDS = 0.01
CROP_CLAMP_LIMIT_SECONDS = 2.0
CROP_POLICY_VERSION = 2
CROP_POLICY_V1 = {'end_overrun_tolerance_seconds': CROP_TOLERANCE_SECONDS, 'version': 1}
LEGACY_EXTRACTION_HASH = 'a70ae1a7ffa2dbb508aa40e067b1538ec6c98adab64a855a9c66af6485a81e27'
SERIAL_EXTRACTION_HASH = '51b25506d328faca2d510dd0616359245f14d7d7df320aefb47b82a487d820e1'
ROUNDING_BUG_EXTRACTION_HASH = 'b93de7c5afb2729f79dbf165ce18cebf7ee79a53d4a59a05ab830e2351cc8b3b'
POLICY_V1_EXTRACTION_HASH = '01fb55535d593ab489aa42f59321f714446a3a16f40bd58f9f85d603f357fe27'


def crop_policy(original_timing_fallback=False):
    """Describe every crop rule that can change a selected interval."""
    return {'end_overrun_tolerance_seconds': CROP_TOLERANCE_SECONDS,
            'end_overrun_clamp_limit_seconds': CROP_CLAMP_LIMIT_SECONDS,
            'frame_extension': True,
            'original_timing_fallback': bool(original_timing_fallback),
            'version': CROP_POLICY_VERSION}


def decisions_document(decisions, original_timing_fallback=False):
    return {'tolerance_seconds': CROP_TOLERANCE_SECONDS,
            'clamp_limit_seconds': CROP_CLAMP_LIMIT_SECONDS,
            'policy_version': CROP_POLICY_VERSION,
            'original_timing_fallback': bool(original_timing_fallback),
            'decisions': decisions}


def classify_crop(start, end, duration, tolerance=CROP_TOLERANCE_SECONDS,
                  clamp_limit=CROP_CLAMP_LIMIT_SECONDS):
    """Return a decision without changing the original annotation.

    An end beyond the media is clamped only while at least the start is inside
    the file and the overrun is within ``clamp_limit``. Larger overruns are
    returned for review instead of silently selecting a different segment.
    """
    import math
    if duration is None or not math.isfinite(duration) or duration <= 0:
        return 'skipped', None, 'unknown_video_duration'
    if not all(math.isfinite(x) for x in (start, end)) or start < 0 or end <= start:
        return 'skipped', None, 'invalid_interval'
    if start >= duration:
        return 'skipped', None, 'start_at_or_beyond_video_end'
    overrun = end - duration
    if overrun > clamp_limit + 1e-9:
        return 'skipped', None, 'end_exceeds_clamp_limit'
    if overrun > tolerance + 1e-9:
        return 'adjusted', duration, 'end_clamped_to_duration'
    if overrun > 0:
        return 'adjusted', duration, 'end_clamped_to_duration'
    return 'unchanged', end, None


def crop_records(samples, av, original_timing=None):
    """Probe each source once; return adjusted copies and an auditable decision list.

    ``original_timing`` optionally maps a sentence name to the dataset's
    original ``(START, END)``. It is used only when the realigned interval
    cannot be represented at all, and the substitution is recorded.
    """
    durations, frame_rates, records, decisions = {}, {}, [], []
    for sample in samples:
        path = sample['folder']
        if path not in durations:
            try:
                with av.open(path) as container:
                    # Match the actual reader's multiplication exactly. Division
                    # can round one ULP above it and trigger a false overrun.
                    durations[path] = container.duration * (1 / av.time_base) if container.duration is not None else None
                    streams = getattr(getattr(container, 'streams', None), 'video', None)
                    frame_rates[path] = float(streams[0].average_rate) if streams and streams[0].average_rate else None
            except (OSError, ValueError):
                durations[path] = None
                frame_rates[path] = None
        duration = durations[path]
        info = sample['original_info']
        start, end = info['START_REALIGNED'], info['END_REALIGNED']
        status, adjusted, reason = classify_crop(start, end, duration)
        fallback = (original_timing or {}).get(sample['source_id'])
        if status == 'skipped' and fallback:
            old_start, old_end = start, end
            candidate_status, candidate_adjusted, candidate_reason = classify_crop(*fallback, duration)
            if candidate_status != 'skipped':
                start, end = fallback
                status = 'adjusted'
                adjusted = candidate_adjusted if candidate_adjusted is not None else end
                reason = 'original_timing_fallback'
                decisions.append({'id': sample['fileid'], 'source_id': sample['source_id'], 'video': path,
                                  'start': old_start, 'original_end': old_end, 'duration': duration,
                                  'adjusted_end': adjusted, 'status': status, 'reason': reason,
                                  'overrun_seconds': max(0.0, old_end - (duration or 0.0)),
                                  'fallback_start': start, 'fallback_end': end})
                info = dict(info, START_REALIGNED=start, END_REALIGNED=end)
        if status in ('unchanged', 'adjusted') and frame_rates.get(path):
            effective_end = adjusted if adjusted is not None else end
            frame = 1 / frame_rates[path]
            if effective_end - start < frame - 1e-9:
                extended = min(start + frame, duration)
                if extended > effective_end:
                    status, adjusted, reason = 'adjusted', extended, 'end_extended_to_frame'
        if status != 'unchanged' and (not decisions or decisions[-1].get('id') != sample['fileid']):
            decisions.append({'id': sample['fileid'], 'source_id': sample['source_id'], 'video': path,
                              'start': start, 'original_end': end, 'duration': duration,
                              'adjusted_end': adjusted, 'status': status, 'reason': reason,
                              'overrun_seconds': max(0.0, end - (duration or 0.0)) if duration else None,
                              'frame_rate': frame_rates.get(path)})
        record = dict(sample)
        record['original_info'] = dict(info)
        if adjusted is not None:
            record['original_info']['END_REALIGNED'] = adjusted
        record['_crop_status'] = status
        records.append(record)
    return records, decisions


def equivalent_old_crop(record, av):
    """Prove a previously successful boundary crop selected the same frames."""
    if record['_crop_status'] == 'unchanged':
        return True
    if record['_crop_status'] != 'adjusted':
        return False
    path = record['folder']
    try:
        with av.open(path) as container:
            ticks = container.duration
            if ticks is None:
                return False
            old_end = ticks / av.time_base
            new_end = ticks * (1 / av.time_base)
            # The old reader would have rejected an end above its own duration.
            if old_end > new_end:
                return False
            if old_end == new_end:
                return True
            stream = container.streams.video[0]
            container.seek(int(max(0, old_end - 1) / stream.time_base), stream=stream)
            for frame in container.decode(stream):
                if frame.time is None:
                    return False
                if old_end < frame.time <= new_end:
                    return False
                if frame.time > new_end:
                    break
            return True
    except (OSError, ValueError, TypeError):
        return False


def migrate_legacy_marker(marker, config, source, feature_root, width, np, av=None):
    """Reuse unchanged prior crops only when the exact legacy extractor is known."""
    previous = json.loads(marker.read_text())
    old = previous.get('config', {})
    old_code = dict(old.get('code', {}))
    previous_code = old_code.pop('extraction.py', None)
    old_policy = old.get('crop_policy') or {}
    new_policy = config.get('crop_policy') or {}
    # Using reviewed original timings only toggles an input option. All other
    # recorded policy fields must match, and every reused array is validated.
    same_revision_toggle = (old_policy.get('version') == CROP_POLICY_VERSION and
                            new_policy.get('version') == CROP_POLICY_VERSION and
                            {k: v for k, v in old_policy.items() if k != 'original_timing_fallback'} ==
                            {k: v for k, v in new_policy.items() if k != 'original_timing_fallback'})
    policy_upgrade = ((previous_code in (LEGACY_EXTRACTION_HASH, ROUNDING_BUG_EXTRACTION_HASH,
                                         SERIAL_EXTRACTION_HASH, POLICY_V1_EXTRACTION_HASH) and
                       old_policy == CROP_POLICY_V1 and
                       new_policy.get('version') == CROP_POLICY_VERSION) or same_revision_toggle)
    if previous_code not in (LEGACY_EXTRACTION_HASH, ROUNDING_BUG_EXTRACTION_HASH, SERIAL_EXTRACTION_HASH) and not policy_upgrade:
        return False
    new_code = dict(config['code'])
    new_code.pop('extraction.py', None)
    old_other = {k: v for k, v in old.items() if k != 'code' and not (k == 'crop_policy' and policy_upgrade)}
    new_other = {k: v for k, v in config.items() if k != 'code' and
                 not (k == 'crop_policy' and (previous_code == LEGACY_EXTRACTION_HASH or policy_upgrade))}
    if old_code != new_code or old_other != new_other:
        return False
    old_fingerprint = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
    if previous.get('fingerprint') != old_fingerprint:
        return False
    by_id = {s['fileid']: s for s in source}
    for path in feature_root.glob('*/*.npy'):
        record = by_id.get(path.stem)
        if record is None:
            return False
        if policy_upgrade and record['_crop_status'] == 'skipped':
            return False
        if previous_code == LEGACY_EXTRACTION_HASH and record['_crop_status'] != 'unchanged':
            return False
        if previous_code == ROUNDING_BUG_EXTRACTION_HASH and (av is None or not equivalent_old_crop(record, av)):
            return False
        check_array(np.load(path, allow_pickle=False), width, path.stem)
    audit = marker.with_name('extraction.previous-' + old_fingerprint + '.json')
    if audit.exists() and json.loads(audit.read_text()) != previous:
        raise ValueError('legacy marker audit already exists with different content')
    if not audit.exists():
        _json(audit, previous)
    return True



class OrderedDecodePrefetch:
    """Prepare upcoming samples in order, bounded by estimated decoded memory."""
    def __init__(self, records, read_video, av, workers=8, budget=4 * 1024**3):
        self.records, self.read_video, self.av = records, read_video, av
        self.workers, self.budget = workers, budget
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='h2s-decode')
        self.next_schedule = 0
        self.next_consume = 0
        self.queued_bytes = 0
        self.queue = deque()
        self.video_info = {}
        self._fill()

    def _cost(self, record):
        path = record['folder']
        if path not in self.video_info:
            try:
                with self.av.open(path) as container:
                    stream = container.streams.video[0]
                    fps = float(stream.average_rate) if stream.average_rate else 60.0
                    self.video_info[path] = (stream.width, stream.height, fps)
            except (OSError, ValueError, TypeError, AttributeError, IndexError):
                return self.budget + 1
        width, height, fps = self.video_info[path]
        info = record['original_info']
        seconds = info['END_REALIGNED'] - info['START_REALIGNED']
        return max(1, int(width * height * 4 * (math.ceil(seconds * fps) + 2) * 1.5))

    def _fill(self):
        while self.next_schedule < len(self.records) and len(self.queue) < self.workers:
            record = self.records[self.next_schedule]
            size = self._cost(record)
            # Very large individual videos are decoded synchronously and never
            # overlap with queued work. Estimates bound prefetch, not all RAM.
            if size > self.budget:
                break
            if self.queued_bytes + size > self.budget:
                break
            info = record['original_info']
            key = (record['folder'], info['START_REALIGNED'], info['END_REALIGNED'])
            future = self.executor.submit(self.read_video, key[0], start_time=key[1], end_time=key[2])
            self.queue.append((key, size, future))
            self.queued_bytes += size
            self.next_schedule += 1

    def read(self, fname, start_time=None, end_time=None):
        key = (fname, start_time, end_time)
        record = self.records[self.next_consume]
        info = record['original_info']
        expected = (record['folder'], info['START_REALIGNED'], info['END_REALIGNED'])
        if key != expected:
            raise ValueError('prefetch source order differs from extraction manifest')
        if self.queue:
            queued_key, size, future = self.queue.popleft()
            if queued_key != key:
                raise ValueError('prefetch queue does not match current sample')
            frames = future.result()
            self.queued_bytes -= size
        else:
            if self.next_schedule != self.next_consume:
                raise ValueError('prefetch queue is out of sync')
            frames = self.read_video(fname, start_time=start_time, end_time=end_time)
            self.next_schedule += 1
        self.next_consume += 1
        self._fill()
        return frames

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


def check_rolling_reserve(out):
    out = Path(out)
    if (out.parent.name == 'batches' and (out.parent.parent / 'expected.json').is_file()
            and shutil.disk_usage(out).free < 50 * 1024**3):
        raise RuntimeError('rolling extraction stopped: less than 50 GiB free')


def check_array(array, width, sample):
    import numpy as np
    if array.ndim != 2 or not array.shape[0] or array.shape[-1] != width:
        raise ValueError(f'{sample}: expected nonempty [T,{width}], got {array.shape}')
    if array.dtype.kind != 'f' or not np.isfinite(array).all():
        raise ValueError(f'{sample}: features must be finite floating point values')
    return list(array.shape)


def _json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def _extract(args):
    repo = Path(args.repo_root).resolve()
    out = Path(args.output_root).resolve()
    if out == repo or repo in out.parents or out in repo.parents:
        raise ValueError('output-root must be outside the repository')
    names = args.features.split(',') if isinstance(args.features, str) else args.features
    unknown = set(names) - set(FEATURES)
    if unknown or not names or len(names) != len(set(names)):
        raise ValueError(f'Unsupported features {sorted(unknown)}; supported: clip,videomae')
    splits = args.splits.split(',') if isinstance(args.splits, str) else args.splits
    splits = ['val' if s == 'dev' else s for s in splits]
    if not splits or len(splits) != len(set(splits)) or set(splits) - {'train', 'val', 'test'}:
        raise ValueError('splits must be train,val,test (dev aliases val)')
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError('batch-size and limit must be positive')
    plan = {'features': names, 'splits': splits, 'device': args.device, 'limit': args.limit, 'output': str(out)}
    if args.dry_run:
        return {'dry_run': True, **plan}
    # Ordinary extraction never initiates a model download.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    cache = getattr(args, 'cache_dir', None)
    if cache:
        os.environ['HF_HUB_CACHE'] = str(Path(cache).resolve())
    try:
        import numpy as np
        import torch
        import av
    except ImportError as exc:
        raise RuntimeError('Real extraction requires repository dependencies including numpy, torch, transformers, av and Pillow. No download was attempted.') from exc
    if str(args.device).startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable; select --device cpu or configure a CUDA server')
    source_path = out / 'source_manifest.json'
    source = json.loads(source_path.read_text(encoding='utf-8'))
    if source.get('synthetic') or any(s.get('synthetic') for s in source['samples']):
        raise ValueError('Synthetic fixture cannot be used for real extraction')
    raw = Path(source['dataset_root']).resolve()
    if out == raw or raw in out.parents or out in raw.parents:
        raise ValueError('output-root must be separate from raw data')
    check_rolling_reserve(out)
    assert_source_unchanged(source['samples'])
    original_timing_path = getattr(args, 'original_timing', None)
    original_timing = None
    if original_timing_path:
        import csv
        with Path(original_timing_path).open(newline='', encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream, delimiter='\t')
            fields = set(reader.fieldnames or ())
            if not {'SENTENCE_NAME', 'START', 'END'} <= fields:
                raise ValueError(f'{original_timing_path}: expected SENTENCE_NAME, START and END columns')
            original_timing = {row['SENTENCE_NAME']: (float(row['START']), float(row['END'])) for row in reader}
    processed, decisions = (crop_records(source['samples'], av, original_timing)
                            if original_timing is not None else crop_records(source['samples'], av))
    decisions_path = out / 'crop_decisions.json'
    if decisions_path.is_file():
        previous = decisions_path.read_bytes()
        archive = out / f'crop_decisions.previous-{hashlib.sha256(previous).hexdigest()[:12]}.json'
        if not archive.exists():
            archive.write_bytes(previous)
    _json(decisions_path, decisions_document(decisions, original_timing is not None))
    sys.path.insert(0, str(repo))
    helpers = importlib.import_module('preprocess.SP_FT.helpers')
    helpers.av = av  # Current repository decoder omits this import.
    reports = []
    for feature in names:
        script, dirname, model, width = FEATURES[feature]
        module = importlib.import_module('preprocess.SP_FT.' + script)
        original_read = module.read_video
        def checked_read(fname, start_time=None, end_time=None):
            return original_read(fname, start_time=start_time, end_time=end_time)
        # Decoder guard is installed only during each iterator's lifetime.
        config = {'model': model, 'layer': -1, 'scales': [1, 2] if feature == 'clip' else [], 'overlap': 8, 'batch_size': args.batch_size, 'versions': dependency_versions(),
                  'crop_policy': crop_policy(original_timing is not None),
                  'source_hash': hashlib.sha256(source_path.read_bytes()).hexdigest(),
                  'code': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [repo/'preprocess/SP_FT'/f'{script}.py', repo/'preprocess/SP_FT/helpers.py', repo/'preprocess/SP_FT/s2wrapper.py', Path(__file__)]}}
        fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        feature_root = out / 'features' / dirname
        marker = feature_root / 'extraction.json'
        if marker.exists() and json.loads(marker.read_text())['fingerprint'] != fingerprint:
            migrated = args.resume and migrate_legacy_marker(marker, config, processed, feature_root, width, np, av)
            if not migrated and not args.force:
                raise ValueError(f'{feature}: incompatible extraction settings/source; use a new output-root or --force to quarantine old features')
            if not migrated:
                feature_root.rename(feature_root.with_name(dirname + '.stale-' + str(time.time_ns())))
        elif feature_root.exists() and not marker.exists() and any(feature_root.rglob('*.npy')):
            raise ValueError(f'{feature_root}: untracked features; choose a fresh output-root')
        _json(marker, {'fingerprint': fingerprint, 'config': config})
        anno = out / 'extraction_jobs' / fingerprint / 'How2Sign'
        anno.mkdir(parents=True, exist_ok=True)
        for source_split in splits:
            target_split = 'dev' if source_split == 'val' else source_split
            records = [s for s in processed if s['source_split'] == source_split]
            if args.limit:
                records = records[:args.limit]
            if not records:
                raise ValueError(f'No samples for {source_split}')
            pending = []
            for record in records:
                path = feature_root / target_split / (record['fileid'] + '.npy')
                if record['_crop_status'] == 'skipped':
                    if path.exists():
                        raise ValueError(f'{record["fileid"]}: skipped crop has an existing feature; review it')
                    reports.append({'id': record['fileid'], 'feature': feature, 'status': 'skipped_crop'})
                    continue
                if path.exists():
                    if not (args.resume or args.force):
                        raise FileExistsError(f'{path}: use --resume or --force')
                    try:
                        shape = check_array(np.load(path, allow_pickle=False), width, record['fileid'])
                    except (ValueError, OSError, EOFError):
                        path.rename(path.with_suffix('.corrupt-' + str(time.time_ns())))
                    else:
                        reports.append({'id': record['fileid'], 'feature': feature, 'shape': shape, 'status': 'reused'})
                        continue
                pending.append(record)
            if not pending:
                continue
            manifest = {'prefix': ''}
            manifest.update(enumerate(pending))
            from .npyio import write_object
            write_object(anno / f'{source_split}_info.npy', manifest)
            opts = SimpleNamespace(anno_root=str(anno), video_root=str(args.dataset_root or ''), save_dir=str(out/'features'), device=args.device,
                model_name=model, batch_size=args.batch_size, cache_dir=cache, nth_layer=-1, overlap_size=8, s2_mode='s2wrapping', scales=[1,2])
            target_dir = feature_root / target_split
            target_dir.mkdir(parents=True, exist_ok=True)
            prefetch = OrderedDecodePrefetch(pending, original_read, av)
            original_resume = module.find_resume_batch
            module.read_video = prefetch.read
            module.find_resume_batch = checked_resume_factory(module, width)
            expected = {r['fileid'] for r in pending}
            completed = set()
            try:
                iterator, count = module.get_iterator(opts, source_split, save_mode=target_split)
                if count != len(pending):
                    raise ValueError('Extractor count differs from manifest count')
                for array, fileid, _ in iterator():
                    check_rolling_reserve(out)
                    if fileid not in expected or fileid in completed:
                        raise ValueError(f'Unexpected or duplicate extracted ID: {fileid}')
                    completed.add(fileid)
                    array = np.asarray(array)
                    if not array.size:
                        reports.append({'id': fileid, 'feature': feature, 'status': 'skipped_empty_decode'})
                        decisions.append({'id': fileid, 'feature': feature, 'status': 'skipped',
                                          'reason': 'empty_video_decode'})
                        _json(decisions_path, decisions_document(decisions, original_timing is not None))
                        _json(out/'extraction_report.json', {'samples': reports, 'fingerprint': fingerprint})
                        continue
                    shape = check_array(array, width, fileid)
                    module.atomic_save_npy(str(target_dir / f'{fileid}.npy'), array)
                    reports.append({'id': fileid, 'feature': feature, 'shape': shape, 'status': 'extracted'})
                    _json(out/'extraction_report.json', {'samples': reports, 'fingerprint': fingerprint})
                if completed != expected:
                    raise ValueError(f'Extractor omitted IDs: {sorted(expected - completed)[:10]}')
            except (OSError, ValueError, RuntimeError) as exc:
                _json(out/'extraction_report.json', {'samples': reports, 'error': str(exc), 'feature': feature, 'split': source_split})
                raise RuntimeError(f'{feature}/{source_split}: {exc}. Models must already be cached; extraction is offline.') from exc
            finally:
                prefetch.close()
                module.read_video = original_read
                module.find_resume_batch = original_resume
    _json(out/'extraction_report.json', {'samples': reports, 'plan': plan})
    return {'samples': reports, 'plan': plan,
            'skipped': sum(r['status'].startswith('skipped') for r in reports),
            'decisions_path': str(decisions_path)}


def dependency_versions():
    import importlib.metadata
    result = {}
    for name in ('torch', 'transformers', 'numpy', 'av', 'Pillow'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = 'unavailable'
    return result


def assert_source_unchanged(samples):
    checked_hashes = {}
    for sample in samples:
        fileid = sample['fileid']
        if not fileid or any(c in fileid for c in './\\:'):
            raise ValueError(f'Unsafe sample ID: {fileid!r}')
        path = Path(sample['folder'])
        if not path.is_file():
            raise ValueError(f'{fileid}: missing source video {path}')
        actual = {'size': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
        if sample.get('source_stat') != actual:
            raise ValueError(f'{fileid}: source video changed; prepare into a new output-root')
        expected_hash = sample.get('source_sha256')
        if expected_hash:
            if path not in checked_hashes:
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                        digest.update(block)
                checked_hashes[path] = digest.hexdigest()
            if checked_hashes[path] != expected_hash:
                raise ValueError(f'{fileid}: source video SHA-256 changed')


def checked_resume_factory(module, width):
    def checked_resume(checkpoint_dir, num_batches):
        import numpy as np
        for i in range(num_batches):
            path = Path(module.get_batch_checkpoint_path(checkpoint_dir, i))
            try:
                check_array(np.load(path, allow_pickle=False), width, str(path))
            except (OSError, EOFError, ValueError):
                for later in Path(checkpoint_dir).glob('batch_*.npy'):
                    try:
                        index = int(later.stem[6:])
                    except ValueError:
                        continue
                    if index >= i:
                        later.rename(later.with_suffix('.invalid-' + str(time.time_ns())))
                return i
        return num_batches
    return checked_resume


def extract(args):
    if args.dry_run:
        return _extract(args)
    out = Path(args.output_root).resolve()
    repo = Path(args.repo_root).resolve()
    if out == repo or repo in out.parents or out in repo.parents:
        raise ValueError('output-root must be separate from the repository')
    source_path = out/'source_manifest.json'
    if not source_path.is_file():
        raise ValueError(f'Missing {source_path}; run prepare first')
    source = json.loads(source_path.read_text(encoding='utf-8-sig'))
    if source.get('synthetic'):
        raise ValueError('Synthetic artifacts cannot be used for real extraction')
    raw = Path(source['dataset_root']).resolve()
    if out == raw or raw in out.parents or out in raw.parents:
        raise ValueError('output-root must be separate from raw data')
    with (out/'.extraction.lock').open('a+b') as handle:
        if handle.tell() == 0:
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another extraction owns {out}') from exc
        try:
            return _extract(args)
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
