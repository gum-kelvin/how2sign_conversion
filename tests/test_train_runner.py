"""Bounded-runner safety checks with synthetic archives and manifests."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

spec = importlib.util.spec_from_file_location('train_runner', Path(__file__).resolve().parents[1] / 'scripts/run_train_shards.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class TrainRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.root_patch = patch.object(runner, 'ROOT', self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.reserve_patch = patch.object(runner, 'RESERVE', 0)
        self.reserve_patch.start()
        self.addCleanup(self.reserve_patch.stop)

    def test_downloaded_archive_sha_and_resume(self):
        partial = self.root / 's.zip.partial'
        partial.write_bytes(b'fixture')
        entry = {'size': 7, 'lfs': {'oid': hashlib.sha256(b'fixture').hexdigest()}}
        self.assertEqual(runner.acquire('s.zip', entry).read_bytes(), b'fixture')
        self.assertEqual(runner.acquire('s.zip', entry).read_bytes(), b'fixture')
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            runner.acquire('s.zip', {'size': 7, 'lfs': {'oid': 'wrong'}})

    def test_unpack_resume_and_reject_existing_damage(self):
        path = self.root / 'archive.zip'
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr('video.mp4', b'abc')
        directory = runner.unpack(path, 2)
        self.assertEqual((directory / 'video.mp4').read_bytes(), b'abc')
        self.assertEqual(runner.unpack(path, 2), directory)
        (directory / 'video.mp4').write_bytes(b'xyz')
        with self.assertRaisesRegex(ValueError, 'differs from ZIP'):
            runner.unpack(path, 2)

    def test_unsafe_zip_path_is_rejected(self):
        path = self.root / 'bad.zip'
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr('../escape.mp4', b'abc')
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            runner.unpack(path, 3)

    def test_only_recorded_skips_are_allowed(self):
        batch = self.root / 'batch'
        batch.mkdir()
        (batch / 'source_manifest.json').write_text(json.dumps({'samples': [{'fileid': 'one', 'source_split': 'train'}, {'fileid': 'two', 'source_split': 'train'}]}))
        (batch / 'crop_decisions.json').write_text(json.dumps({'decisions': [{'id': 'two', 'status': 'skipped'}]}))
        for _, dirname, _, _ in runner.artifacts.FEATURES:
            d = batch / 'features' / dirname / 'train'
            d.mkdir(parents=True)
            (d / 'one.npy').write_bytes(b'placeholder; validation mocked')
            config = {'source_hash': runner.digest(batch / 'source_manifest.json')}
            (d.parent / 'extraction.json').write_text(json.dumps({'config': config, 'fingerprint':
                hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}))
        report = {'errors': ['clip/train: missing 1 feature file(s)', 'videomae/train: missing 1 feature file(s)']}
        with patch.object(runner.artifacts, 'validate', return_value=report):
            self.assertEqual(runner.check_batch(batch)['validation'], 'needs_review')
            (batch / 'crop_decisions.json').write_text('{"decisions": []}')
            with self.assertRaisesRegex(ValueError, 'do not match'):
                runner.check_batch(batch)

    def test_exclusion_ledger_resolves_recorded_skip(self):
        from how2sign_pipeline import exclusions
        batch = self.root / 'batch'
        batch.mkdir()
        (batch / 'source_manifest.json').write_text(json.dumps({'samples': [{'fileid': 'one', 'source_split': 'train'}, {'fileid': 'two', 'source_split': 'train'}]}))
        (batch / 'crop_decisions.json').write_text(json.dumps({'decisions': [{'id': 'two', 'status': 'skipped',
                                                                              'reason': 'start_at_or_beyond_video_end'}]}))
        for _, dirname, _, _ in runner.artifacts.FEATURES:
            d = batch / 'features' / dirname / 'train'
            d.mkdir(parents=True)
            (d / 'one.npy').write_bytes(b'placeholder; validation mocked')
            config = {'source_hash': runner.digest(batch / 'source_manifest.json')}
            (d.parent / 'extraction.json').write_text(json.dumps({'config': config, 'fingerprint':
                hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()}))
        exclusions.write(batch, [exclusions.entry('two', 'start_at_or_beyond_video_end',
                                                 {'duration_seconds': 10.0, 'start_seconds': 12.0},
                                                 recoverable=True, decided_by='test',
                                                 decided_utc='2026-12-06T00:00:00Z')])
        report = {'errors': ['clip/train: missing 1 feature file(s)', 'videomae/train: missing 1 feature file(s)']}
        with patch.object(runner.artifacts, 'validate', return_value=report):
            result = runner.check_batch(batch)
            self.assertEqual(result['validation'], 'passed')
            self.assertEqual(result['excluded'], 1)
            self.assertEqual(result['missing'], {'clip': 0, 'videomae': 0})
            (batch / 'features' / runner.artifacts.FEATURES[0][1] / 'train' / 'two.npy').write_bytes(b'x')
            with self.assertRaisesRegex(ValueError, 'excluded sample has an extracted feature'):
                runner.check_batch(batch)

    def test_reserve_blocks_unsafe_growth(self):
        with patch.object(runner, 'RESERVE', 50), patch.object(runner.shutil, 'disk_usage') as usage:
            usage.return_value.free = 60
            with self.assertRaisesRegex(RuntimeError, 'reserve'):
                runner.reserve(11)
