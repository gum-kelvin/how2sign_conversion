"""Verify cleanup cannot remove local data until backup and features pass."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

scripts = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location('backup_completed_shards', scripts / 'backup_completed_shards.py')
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ledger = self.root / 'ledger'
        for name, value in [('ROOT', self.root), ('LEDGER', self.ledger)]:
            p = patch.object(backup.runner, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.batch = self.ledger / 'batches/train_shard001'
        self.batch.mkdir(parents=True)
        (self.batch / 'source_manifest.json').write_text('{"samples": [{"source_video": "a"}, {"source_video": "b"}]}')
        self.archive = self.root / 'shard_001_083.zip'
        with zipfile.ZipFile(self.archive, 'w') as z:
            z.writestr('a.mp4', b'a')
            z.writestr('b.mp4', b'b')
        self.raw = self.root / 'raw/shard001'
        self.raw.mkdir(parents=True)
        (self.raw / 'a.mp4').write_bytes(b'a')
        (self.raw / 'b.mp4').write_bytes(b'b')
        sha = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.expected = {self.archive.name: {'size': self.archive.stat().st_size, 'lfs': {'oid': sha}}}
        self.sha = sha

    def test_bad_remote_hash_keeps_all_raw(self):
        with patch.object(backup.runner, 'check_batch', return_value={'validation': 'passed'}), patch.object(
                backup.subprocess, 'run'), patch.object(backup, 'remote_sha256', return_value=('wrong', self.archive.stat().st_size)):
            with self.assertRaisesRegex(ValueError, 'readback'):
                backup.clean_shard(1, self.expected)
        self.assertTrue(self.archive.exists())
        self.assertTrue((self.raw / 'a.mp4').exists())

    def test_skipped_feature_keeps_all_raw(self):
        with patch.object(backup.runner, 'check_batch', return_value={'validation': 'needs_review'}), patch.object(
                backup.subprocess, 'run') as copy:
            with self.assertRaisesRegex(ValueError, 'not fully passed'):
                backup.clean_shard(1, self.expected)
        copy.assert_not_called()
        self.assertTrue(self.archive.exists())

    def test_verified_cleanup_preserves_unrelated_files_and_resume(self):
        (self.raw / 'unrelated.txt').write_text('keep')
        size = self.archive.stat().st_size
        actual_unlink = Path.unlink
        def interrupted(path, *args, **kwargs):
            if path.name == 'b.mp4':
                raise OSError('simulated interruption')
            return actual_unlink(path, *args, **kwargs)
        with patch.object(backup.runner, 'check_batch', return_value={'validation': 'passed'}), patch.object(
                backup.subprocess, 'run'), patch.object(backup, 'remote_sha256', return_value=(self.sha, size)):
            with patch.object(Path, 'unlink', interrupted):
                with self.assertRaisesRegex(OSError, 'simulated'):
                    backup.clean_shard(1, self.expected)
            self.assertTrue(self.archive.exists())
            self.assertTrue((self.raw / 'b.mp4').exists())
            result = backup.clean_shard(1, self.expected)
        self.assertEqual(result['status'], 'cleaned')
        self.assertFalse(self.archive.exists())
        self.assertFalse((self.raw / 'b.mp4').exists())
        self.assertTrue((self.raw / 'unrelated.txt').exists())
        self.assertTrue((self.batch / 'source_manifest.json').exists())

    def test_unmatched_video_is_retained_for_review(self):
        (self.batch / 'source_manifest.json').write_text('{"samples": [{"source_video": "a"}]}')
        size = self.archive.stat().st_size
        with patch.object(backup.runner, 'check_batch', return_value={'validation': 'passed'}), patch.object(
                backup.subprocess, 'run'), patch.object(backup, 'remote_sha256', return_value=(self.sha, size)):
            result = backup.clean_shard(1, self.expected)
        self.assertFalse((self.raw / 'a.mp4').exists())
        self.assertTrue((self.raw / 'b.mp4').exists())
        self.assertEqual(result['retained_unmatched_video_paths'], [str(self.raw / 'b.mp4')])

    def test_raw_directory_symlink_rejected(self):
        moved = self.root / 'actual'
        self.raw.rename(moved)
        self.raw.symlink_to(moved, target_is_directory=True)
        size = self.archive.stat().st_size
        with patch.object(backup.runner, 'check_batch', return_value={'validation': 'passed'}), patch.object(
                backup.subprocess, 'run'), patch.object(backup, 'remote_sha256', return_value=(self.sha, size)):
            with self.assertRaisesRegex(ValueError, 'symlink'):
                backup.clean_shard(1, self.expected)
        self.assertTrue((moved / 'a.mp4').exists())
        self.assertTrue(self.archive.exists())
