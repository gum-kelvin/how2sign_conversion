"""Isolated CLIP serial/prefetch experiment; never writes production features."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path, help='isolated pilot input.json')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repo', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    def status(stage, **details):
        data = {'stage': stage, 'time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **details}
        tmp = args.output / 'status.tmp'
        tmp.write_text(json.dumps(data, indent=2) + '\n')
        os.replace(tmp, args.output / 'status.json')
        print(json.dumps(data), flush=True)
    try:
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import av
        import numpy as np
        import torch
        sys.path.insert(0, str(args.repo))
        from preprocess.SP_FT import helpers
        helpers.av = av
        from preprocess.SP_FT.vit_extract_feature import ViTFeatureReader
        records = json.loads(args.input.read_text())['samples']
        if not records or not torch.cuda.is_available():
            raise RuntimeError('Pilot requires selected real clips and an available CUDA GPU')
        torch.cuda.set_per_process_memory_fraction(0.30, 0)
        free, total = torch.cuda.mem_get_info()
        if free < 6 * 1024**3:
            raise RuntimeError('Less than 6 GiB GPU memory free; pilot will not start')
        status('loading_model', samples=len(records), free_vram_bytes=free, vram_limit_fraction=0.30)
        reader = ViTFeatureReader('openai/clip-vit-large-patch14', device='cuda:0', s2_mode='s2wrapping', scales=[1, 2])

        def decode(record):
            frames = helpers.read_video(record['video'], start_time=record['start'], end_time=record['end'])
            if not frames:
                raise RuntimeError('No decoded frames for ' + record['id'])
            return frames

        def run(mode, pending):
            start = time.monotonic()
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = {}
                def fill(index):
                    for j in range(index, min(index + 2, len(pending))):
                        if j not in futures:
                            futures[j] = executor.submit(decode, pending[j])
                for index, record in enumerate(pending):
                    if mode == 'prefetch':
                        fill(index)
                        frames = futures.pop(index).result()
                        fill(index + 1)
                    else:
                        frames = decode(record)
                    outputs = []
                    for offset in range(0, len(frames), 8):
                        outputs.append(reader.get_feats(frames[offset:offset + 8]).cpu().numpy())
                    result = np.concatenate(outputs, axis=0)
                    target = args.output / f'{mode}-{record["id"]}.npy'
                    with target.open('wb') as f:
                        np.save(f, result, allow_pickle=False)
                    status(mode, completed=index + 1, pending=len(pending), elapsed_seconds=round(time.monotonic()-start, 3))
            return time.monotonic() - start

        serial_time = run('serial', records)
        prefetch_time = run('prefetch', records)
        comparisons = []
        for record in records:
            serial = np.load(args.output / f'serial-{record["id"]}.npy', allow_pickle=False)
            parallel = np.load(args.output / f'prefetch-{record["id"]}.npy', allow_pickle=False)
            reference = np.load(record['reference'], allow_pickle=False)
            same_shape = serial.shape == parallel.shape == reference.shape
            comparisons.append({'id': record['id'], 'shape': list(serial.shape),
                                'same_shape': same_shape,
                                'prefetch_max_abs_diff': float(np.max(np.abs(serial-parallel))) if same_shape else None,
                                'reference_max_abs_diff': float(np.max(np.abs(serial-reference))) if same_shape else None,
                                'prefetch_close': bool(np.allclose(serial, parallel, rtol=1e-4, atol=1e-5)) if same_shape else False,
                                'reference_close': bool(np.allclose(serial, reference, rtol=1e-4, atol=1e-5)) if same_shape else False})
        ok = all(c['prefetch_close'] and c['reference_close'] for c in comparisons)
        result = {'ok': ok, 'serial_seconds': serial_time, 'prefetch_seconds': prefetch_time,
                  'workers': 2, 'max_prefetched': 2, 'gpu_peak_bytes': torch.cuda.max_memory_allocated(),
                  'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'comparisons': comparisons,
                  'limitations': 'Concurrent production workload; short clips from one video; no production integration or resume validation.'}
        (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
        status('finished' if ok else 'comparison_failed', **result)
    except Exception as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
