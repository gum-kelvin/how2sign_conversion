"""Read-only classification checks for the review helper."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'review_shards.py'
spec = importlib.util.spec_from_file_location('review_shards', SCRIPT)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


class ReviewClassificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.batch = Path(self.temp.name) / 'train_shard008'
        self.batch.mkdir(parents=True)
        samples = [
            {'fileid': 'a', 'source_id': 'A-3-rgb_front', 'source_video': 'A-3-rgb_front', 'start': 9.0, 'end': 10.5, 'folder': str(self.batch / 'a.mp4')},
            {'fileid': 'b', 'source_id': 'B-8-rgb_front', 'source_video': 'B-8-rgb_front', 'start': 12.0, 'end': 13.0, 'folder': str(self.batch / 'b.mp4')},
            {'fileid': 'c', 'source_id': 'C-5-rgb_front', 'source_video': 'C-5-rgb_front', 'start': 5.0, 'end': 5.005, 'folder': str(self.batch / 'c.mp4')},
            {'fileid': 'd', 'source_id': 'D-1-rgb_front', 'source_video': 'D-1-rgb_front', 'start': 1.0, 'end': 2.0, 'folder': str(self.batch / 'd.mp4')},
        ]
        for sample in samples:
            Path(sample['folder']).write_bytes(b'video fixture')
        (self.batch / 'source_manifest.json').write_text(json.dumps({'samples': samples}))
        decisions = [
            {'id': 'a', 'status': 'skipped', 'reason': 'end_exceeds_tolerance', 'start': 9.0,
             'original_end': 10.5, 'duration': 10.0, 'video': 'a.mp4'},
            {'id': 'b', 'status': 'skipped', 'reason': 'start_at_or_beyond_video_end', 'start': 12.0,
             'original_end': 13.0, 'duration': 10.0, 'video': 'b.mp4'},
            {'id': 'c', 'feature': 'clip', 'status': 'skipped', 'reason': 'empty_video_decode'},
        ]
        (self.batch / 'crop_decisions.json').write_text(json.dumps({'decisions': decisions}))

    def test_actions_follow_the_policy(self):
        with patch.object(review, 'probe', return_value=(10.0, 24.0)):
            rows = {row['id']: row for row in review.classify_batch(self.batch, {})}
        self.assertEqual(rows['a']['action'], 'repair')
        self.assertEqual(rows['a']['detail'], 'end_clamped_to_duration')
        self.assertEqual(rows['b']['action'], 'exclude')
        self.assertEqual(rows['c']['action'], 'repair')
        self.assertEqual(rows['c']['detail'], 'end_extended_to_frame')
        self.assertEqual(rows['d']['action'], 'repair')
        self.assertEqual(rows['d']['detail'], 'pending_feature')

    def test_original_timing_is_only_a_candidate(self):
        timing = {'B-8-rgb_front': (8.0, 9.5)}
        decision = [{'id': 'b', 'status': 'skipped', 'reason': 'end_exceeds_tolerance', 'start': 9.5,
                     'original_end': 13.0, 'duration': 10.0, 'video': str(self.batch / 'b.mp4')}]
        (self.batch / 'crop_decisions.json').write_text(json.dumps({'decisions': decision}))
        rows = {row['id']: row for row in review.classify_batch(self.batch, timing)}
        self.assertEqual(rows['b']['action'], 'repair')
        self.assertEqual(rows['b']['detail'], 'original_timing_fallback')

    def test_exclusions_are_written_for_unrecoverable_samples(self):
        with patch.object(review, 'probe', return_value=(10.0, 24.0)):
            rows = review.classify_batch(self.batch, {})
        added = review.write_exclusions(self.batch, rows, SimpleNamespace(decided_by='test'))
        self.assertEqual(added, 1)
        ledger = json.loads((self.batch / 'exclusions.json').read_text())
        self.assertEqual([entry['id'] for entry in ledger['exclusions']], ['b'])
        self.assertEqual(ledger['exclusions'][0]['reason'], 'start_at_or_beyond_video_end')


if __name__ == '__main__':
    unittest.main()
