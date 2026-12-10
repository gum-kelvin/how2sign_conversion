import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('supervise_run', SCRIPTS / 'supervise_run.py')
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


class SupervisorTests(unittest.TestCase):
    def test_recent_feature_counts_as_activity_when_log_is_old(self):
        with tempfile.TemporaryDirectory() as root, patch.object(supervisor, 'ROOT', Path(root)), \
             patch.object(supervisor.runner, 'LEDGER', Path(root) / 'ledger'):
            log = Path(root) / 'train-shard010-extract.log'
            log.write_text('old log')
            os.utime(log, (100, 100))
            dirname = supervisor.runner.artifacts.FEATURES[1][1]
            output = Path(root) / 'ledger/batches/train_shard010/features' / dirname / 'train'
            output.mkdir(parents=True)
            feature = output / 'sample.npy'
            feature.write_bytes(b'feature')
            os.utime(feature, (200, 200))
            self.assertEqual(supervisor.last_extraction_activity(10), 200)
            feature.unlink()
            self.assertEqual(supervisor.last_extraction_activity(10), 100)

    def test_retry_only_transient_or_unexpected_interruptions(self):
        self.assertTrue(supervisor.retryable({'stage': 'extracting'}))
        self.assertTrue(supervisor.retryable({'stage': 'stopped', 'error': 'curl exit status 28.'}))
        self.assertTrue(supervisor.retryable({'stage': 'stopped', 'error': 'curl exit status 92.'}))
        self.assertFalse(supervisor.retryable({'stage': 'stopped', 'error': 'checksum mismatch'}))
        self.assertFalse(supervisor.retryable({'stage': 'stopped', 'error': 'disk full'}))
        self.assertFalse(supervisor.retryable({'stage': 'range_finished'}))

    def test_lock_guard(self):
        import fcntl
        with tempfile.TemporaryDirectory() as root, patch.object(supervisor, 'ROOT', Path(root)):
            self.assertFalse(supervisor.lock_held('worker.lock'))
            with (Path(root) / 'worker.lock').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertTrue(supervisor.lock_held('worker.lock'))

    def test_email_alert_is_submitted_and_local_alert_retained(self):
        with tempfile.TemporaryDirectory() as root, patch.object(supervisor, 'ROOT', Path(root)), \
             patch.dict('os.environ', {'H2S_ALERT_EMAIL': 'test@example.org'}), \
             patch.object(supervisor.subprocess, 'run') as send:
            supervisor.alert('runner', 'worker stopped')
            self.assertIn('worker stopped', (Path(root) / 'supervisor-alerts.jsonl').read_text())
            self.assertIn(b'To: test@example.org', send.call_args.kwargs['input'])

    def test_email_submission_failure_does_not_stop_supervision(self):
        with tempfile.TemporaryDirectory() as root, patch.object(supervisor, 'ROOT', Path(root)), \
             patch.dict('os.environ', {'H2S_ALERT_EMAIL': 'test@example.org'}), \
             patch.object(supervisor.subprocess, 'run', side_effect=OSError('mail unavailable')):
            supervisor.alert('runner', 'worker stopped')
            self.assertTrue((Path(root) / 'supervisor-alerts.jsonl').is_file())


if __name__ == '__main__':
    unittest.main()
