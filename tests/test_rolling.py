"""Synthetic-only tests; these arrays are not real model outputs."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from how2sign_pipeline import artifacts, rolling
from how2sign_pipeline.extraction import assert_source_unchanged, check_rolling_reserve
from how2sign_pipeline.npyio import write_float


class RollingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.raw, self.ledger, self.repo = root / 'raw', root / 'ledger', root / 'repo'
        self.raw.mkdir()
        self.repo.mkdir()
        self.table = self.raw / 'train.csv'
        with self.table.open('w', newline='') as stream:
            fields = ['VIDEO_NAME', 'SENTENCE_NAME', 'START_REALIGNED', 'END_REALIGNED', 'SENTENCE']
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
            writer.writeheader()
            for index in range(2):
                writer.writerow(dict(VIDEO_NAME=f'video{index}', SENTENCE_NAME=f'sample{index}',
                                     START_REALIGNED='1', END_REALIGNED='2', SENTENCE='test sentence'))
                folder = self.raw / f'part{index}'
                folder.mkdir()
                (folder / f'video{index}.mp4').write_bytes(b'not a real video')
        rolling.initialize(self.ledger, self.raw, {'train': self.table})

    def prepare(self, index):
        return rolling.prepare_batch(self.ledger, f'part{index}', 'train',
                                     self.raw / f'part{index}', self.repo)

    def fake_features(self, index):
        batch = self.ledger / 'batches' / f'part{index}'
        manifest = batch / 'source_manifest.json'
        data = json.loads(manifest.read_text())
        for name, dirname, width, _ in artifacts.FEATURES:
            folder = batch / 'features' / dirname
            for record in data['samples']:
                write_float(folder / 'train' / (record['fileid'] + '.npy'), 1,
                            2048 if name == 'clip' else 1024)
            config = {'source_hash': hashlib.sha256(manifest.read_bytes()).hexdigest(), 'model': name}
            fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            (folder / 'extraction.json').write_text(json.dumps(dict(config=config, fingerprint=fingerprint)))

    def test_two_batches_missing_source_and_complete_coverage(self):
        self.prepare(0)
        self.fake_features(0)
        with self.assertRaisesRegex(ValueError, 'incomplete expected dataset'):
            rolling.assemble(self.ledger, self.temp.name + '/final', self.repo, required_splits=('train',), reserve_bytes=0)
        # Simulate a retired first source; its validated features remain.
        (self.raw / 'part0' / 'video0.mp4').unlink()
        self.prepare(1)
        with self.assertRaises((ValueError, FileNotFoundError)):
            rolling.assemble(self.ledger, self.temp.name + '/final', self.repo, required_splits=('train',), reserve_bytes=0)
        self.fake_features(1)
        result = rolling.assemble(self.ledger, self.temp.name + '/final', self.repo, required_splits=('train',), reserve_bytes=0)
        self.assertEqual(result['samples'], 2)
        self.assertTrue((Path(result['output']) / 'ROLLING_PILOT_COMPLETE.json').exists())
        self.assertFalse((Path(result['output']) / 'ROLLING_COMPLETE.json').exists())

    def test_duplicate_batch_and_tampered_marker_rejected(self):
        self.prepare(0)
        with self.assertRaises(ValueError):
            rolling.prepare_batch(self.ledger, 'duplicate', 'train', self.raw / 'part0', self.repo)
        self.fake_features(0)
        marker = self.ledger / 'batches/part0/features/clip-vit-large-patch14_feat_How2Sign/extraction.json'
        data = json.loads(marker.read_text())
        data['config']['source_hash'] = 'forged'
        marker.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'marker does not match'):
            rolling.assemble(self.ledger, self.temp.name + '/final', self.repo, required_splits=('train',), reserve_bytes=0)

    def test_source_hash_and_required_splits(self):
        self.prepare(0)
        self.fake_features(0)
        manifest = self.ledger / 'batches/part0/source_manifest.json'
        record = json.loads(manifest.read_text())['samples'][0]
        path = Path(record['folder'])
        before = path.stat()
        path.write_bytes(b'x' * before.st_size)
        import os
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, 'SHA-256 changed'):
            assert_source_unchanged([record])
        with self.assertRaisesRegex(ValueError, 'lacks required splits'):
            rolling.assemble(self.ledger, self.temp.name + '/final', self.repo, reserve_bytes=0)

    def test_excluded_sample_is_omitted_from_final_output(self):
        from how2sign_pipeline import exclusions
        self.prepare(0)
        self.fake_features(0)
        self.prepare(1)
        self.fake_features(1)
        batch = self.ledger / 'batches' / 'part0'
        sample = json.loads((batch / 'source_manifest.json').read_text())['samples'][0]
        exclusions.write(batch, [exclusions.entry(sample['fileid'], 'start_at_or_beyond_video_end',
                                                 {'duration_seconds': 1.0}, recoverable=True,
                                                 decided_by='test', decided_utc='2026-12-06T00:00:00Z')])
        result = rolling.assemble(self.ledger, self.temp.name + '/final', self.repo,
                                  required_splits=('train',), reserve_bytes=0)
        self.assertEqual(result['samples'], 1)
        self.assertEqual(result['excluded'], 1)
        self.assertTrue((Path(result['output']) / 'EXCLUSIONS.json').is_file())

    def test_ledger_exclusion_and_required_split_filter(self):
        from how2sign_pipeline import exclusions
        self.prepare(0)
        self.fake_features(0)
        self.prepare(1)
        self.fake_features(1)
        expected_path = self.ledger / 'expected.json'
        expected = json.loads(expected_path.read_text())
        ghost = dict(expected['samples'][0], fileid='ghost')
        valonly = dict(expected['samples'][0], fileid='valonly', source_split='val')
        expected['samples'] += [ghost, valonly]
        expected_path.write_text(json.dumps(expected))
        exclusions.write(self.ledger, [exclusions.entry('ghost', 'source_video_missing',
                                                       {'note': 'synthetic'}, recoverable=True,
                                                       decided_by='test',
                                                       decided_utc='2026-12-16T00:00:00Z')])
        result = rolling.assemble(self.ledger, self.temp.name + '/final', self.repo,
                                  required_splits=('train',), reserve_bytes=0)
        self.assertEqual(result['samples'], 2)
        self.assertEqual(result['excluded'], 1)

    def test_rolling_reserve_guard(self):
        self.prepare(0)
        batch = self.ledger / 'batches/part0'
        with patch('how2sign_pipeline.extraction.shutil.disk_usage') as usage:
            usage.return_value.free = 49 * 1024**3
            with self.assertRaisesRegex(RuntimeError, '50 GiB'):
                check_rolling_reserve(batch)
            usage.return_value.free = 51 * 1024**3
            check_rolling_reserve(batch)

    def test_crop_policy_v1_normalizes_only_when_resolved(self):
        batch = Path(self.temp.name)
        (batch / 'crop_decisions.json').write_text('{"decisions": []}')
        old = {'code': {'extraction.py': rolling._ROUNDING_BUG_HASH},
               'crop_policy': {'end_overrun_tolerance_seconds': 0.01, 'version': 1}, 'model': 'model'}
        new = {'code': {'extraction.py': 'unknown'},
               'crop_policy': {'end_overrun_tolerance_seconds': 0.01,
                               'end_overrun_clamp_limit_seconds': 2.0,
                               'frame_extension': True, 'original_timing_fallback': False,
                               'version': 2}, 'model': 'model'}
        self.assertEqual(rolling.compatible_config(old, batch, {'samples': []}, 'x'),
                         rolling.compatible_config(new, batch, {'samples': []}, 'x'))
        (batch / 'crop_decisions.json').write_text(json.dumps({'decisions': [
            {'id': 'x', 'status': 'skipped', 'reason': 'start_at_or_beyond_video_end'}]}))
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            rolling.compatible_config(old, batch, {'samples': [{'fileid': 'x'}]}, 'x')
