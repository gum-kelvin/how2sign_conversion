"""Compare CPU video decoding across worker counts without modifying features.

Run only against a batch whose source videos are still present. Timings include
RGB conversion and hashing, and do not measure GPU inference or full extraction.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time


def decode(sample):
    import av
    info = sample['original_info']
    start, end = info['START_REALIGNED'], info['END_REALIGNED']
    digest, count = hashlib.sha256(), 0
    with av.open(sample['folder']) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time > end:
                break
            if frame.time >= start:
                digest.update(frame.to_image().tobytes())
                count += 1
    if not count:
        raise ValueError(f"No frames for {sample['source_id']}")
    return {'source_id': sample['source_id'], 'frames': count, 'sha256': digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--samples', type=int, default=6)
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--min-seconds', type=float, default=2)
    parser.add_argument('--max-seconds', type=float, default=3)
    args = parser.parse_args()
    if args.samples < 1 or any(w < 1 or w > 24 for w in args.workers):
        parser.error('samples must be positive; workers must be between 1 and 24')
    if not 0 <= args.min_seconds < args.max_seconds:
        parser.error('invalid duration range')
    candidates = json.loads(args.manifest.read_text())['samples']
    selected, seen = [], set()
    for sample in candidates:
        info = sample['original_info']
        duration = info['END_REALIGNED'] - info['START_REALIGNED']
        if args.min_seconds < duration < args.max_seconds and sample['folder'] not in seen:
            selected.append(sample)
            seen.add(sample['folder'])
            if len(selected) == args.samples:
                break
    if len(selected) != args.samples:
        raise ValueError(f'Only {len(selected)} distinct videos matched; requested {args.samples}')
    baseline = None
    for workers in args.workers:
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(decode, selected))
        elapsed = time.monotonic() - start
        matches = baseline is None or results == baseline
        if baseline is None:
            baseline = results
        print(json.dumps({'workers': workers, 'seconds': round(elapsed, 3),
                          'matches_first_run': matches, 'samples': results}), flush=True)
        if not matches:
            raise RuntimeError('Decoded frames differed across worker counts')


if __name__ == '__main__':
    main()
