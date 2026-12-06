"""Exclusion ledger shape, membership and round-trip checks."""
from pathlib import Path
import json
import tempfile
import unittest

from how2sign_pipeline import exclusions


def make(fileid='a', **overrides):
    value = exclusions.entry(fileid, 'start_at_or_beyond_video_end',
                             {'duration_seconds': 10.0, 'start_seconds': 12.0},
                             recoverable=True, decided_by='test', source_id='A-3-rgb_front',
                             decided_utc='2026-12-06T00:00:00Z')
    value.update(overrides)
    return value


class ExclusionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.batch = Path(self.temp.name)

    def test_missing_file_means_no_exclusions(self):
        self.assertEqual(exclusions.load(self.batch), {})

    def test_round_trip_and_membership(self):
        exclusions.write(self.batch, [make('a'), make('b')], policy={'version': 2})
        loaded = exclusions.load(self.batch, {'a', 'b', 'c'})
        self.assertEqual(set(loaded), {'a', 'b'})
        self.assertEqual(json.loads((self.batch / 'exclusions.json').read_text())['version'], 1)

    def test_unknown_id_is_rejected(self):
        exclusions.write(self.batch, [make('a')])
        with self.assertRaisesRegex(ValueError, 'not an expected sample'):
            exclusions.load(self.batch, {'b'})

    def test_duplicate_and_bad_reason_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            exclusions.validate({'version': 1, 'exclusions': [make('a'), make('a')]})
        with self.assertRaisesRegex(ValueError, 'unknown exclusion reason'):
            exclusions.validate({'version': 1, 'exclusions': [make('a', reason='because')]})

    def test_evidence_and_fields_are_required(self):
        with self.assertRaisesRegex(ValueError, 'evidence'):
            exclusions.validate({'version': 1, 'exclusions': [make('a', evidence={})]})
        with self.assertRaisesRegex(ValueError, 'decision'):
            exclusions.validate({'version': 1, 'exclusions': [make('a', decision='maybe')]})
        with self.assertRaisesRegex(ValueError, 'recoverable'):
            exclusions.validate({'version': 1, 'exclusions': [make('a', recoverable='yes')]})

    def test_unsafe_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            exclusions.validate({'version': 1, 'exclusions': [make('../escape')]})


if __name__ == '__main__':
    unittest.main()
