"""Extraction orchestration tests: guards that run without numpy/torch installed."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from how2sign_pipeline import extraction
from how2sign_pipeline import artifacts
from how2sign_pipeline.fixtures import build_synthetic_source, build_synthetic_output
from how2sign_pipeline.metadata import inspect_dataset

REPO = os.environ.get('VIPOSLT_REPO')


def ns(**kwargs):
    base = dict(repo_root=REPO, output_root=None, dataset_root=None, features='clip,videomae',
                splits='train,val,test', batch_size=8, limit=None, device='cpu', dry_run=False,
                force=False, resume=False, cache_dir=None)
    base.update(kwargs)
    return SimpleNamespace(**base)


def numpy_available():
    try:
        import numpy  # noqa: F401
        return True
    except Exception:
        return False


class DryRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_dry_run_plans_without_reading_data(self):
        repo = self.root / 'repo'
        repo.mkdir()
        plan = extraction.extract(ns(repo_root=str(repo), output_root=str(self.root / 'out'),
                                    dry_run=True, features='clip', splits='train,dev'))
        self.assertTrue(plan['dry_run'])
        self.assertEqual(plan['features'], ['clip'])
        self.assertEqual(plan['splits'], ['train', 'val'])  # dev aliases val

    def test_rejects_unknown_and_duplicate_features(self):
        with self.assertRaises(ValueError):
            extraction.extract(ns(dry_run=True, output_root='x', features='clip,audio'))
        with self.assertRaises(ValueError):
            extraction.extract(ns(dry_run=True, output_root='x', features='clip,clip'))

    def test_rejects_bad_splits_and_batch(self):
        with self.assertRaises(ValueError):
            extraction.extract(ns(dry_run=True, output_root='x', splits='train,holdout'))
        with self.assertRaises(ValueError):
            extraction.extract(ns(dry_run=True, output_root='x', batch_size=0))
        with self.assertRaises(ValueError):
            extraction.extract(ns(dry_run=True, output_root='x', limit=0))

    def test_output_inside_repo_is_rejected(self):
        repo = self.root / 'repo'
        repo.mkdir()
        (repo / 'main.py').write_text('')
        with self.assertRaises(ValueError):
            extraction.extract(ns(repo_root=str(repo), output_root=str(repo / 'gen'), dry_run=True,
                                  features='clip'))


class SourceGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.report = inspect_dataset(build_synthetic_source(self.root / 'how2sign', per_split=2),
                                      splits=['train', 'val', 'test'])
        self.assertTrue(self.report['samples'])

    def test_unchanged_source_passes(self):
        extraction.assert_source_unchanged(self.report['samples'])

    def test_tampered_source_fails(self):
        sample = self.report['samples'][0]
        Path(sample['folder']).write_bytes(b'changed')
        with self.assertRaises(ValueError):
            extraction.assert_source_unchanged(self.report['samples'])

    def test_unsafe_id_fails(self):
        sample = dict(self.report['samples'][0], fileid='../escape')
        with self.assertRaises(ValueError):
            extraction.assert_source_unchanged([sample])

    def test_missing_source_fails(self):
        sample = self.report['samples'][0]
        Path(sample['folder']).unlink()
        with self.assertRaises(ValueError):
            extraction.assert_source_unchanged(self.report['samples'])


class CropPolicyTests(unittest.TestCase):
    def test_small_and_large_end_overruns(self):
        decide = extraction.classify_crop
        self.assertEqual(decide(9, 10, 10), ('unchanged', 10, None))
        self.assertEqual(decide(9, 10.002, 10), ('adjusted', 10, 'end_clamped_to_duration'))
        self.assertEqual(decide(9, 10.01, 10), ('adjusted', 10, 'end_clamped_to_duration'))
        self.assertEqual(decide(9, 11.5, 10), ('adjusted', 10, 'end_clamped_to_duration'))
        self.assertEqual(decide(9, 12.5, 10), ('skipped', None, 'end_exceeds_clamp_limit'))
        self.assertEqual(decide(10, 10.005, 10)[2], 'start_at_or_beyond_video_end')
        self.assertEqual(decide(9, 10, None)[2], 'unknown_video_duration')
        self.assertEqual(decide(9, 9, 10)[2], 'invalid_interval')

    def test_decisions_document_records_the_policy(self):
        value = extraction.decisions_document([], original_timing_fallback=True)
        self.assertEqual(value['policy_version'], 2)
        self.assertEqual(value['clamp_limit_seconds'], 2.0)
        self.assertTrue(value['original_timing_fallback'])
        self.assertEqual(value['decisions'], [])

    def test_record_copy_preserves_original_times_and_marks_large_skip(self):
        class Container:
            duration = 10000000
            def __enter__(self): return self
            def __exit__(self, *args): pass
        class AV:
            time_base = 1000000
            def open(self, path): return Container()
        samples = [dict(fileid='a', source_id='A', folder='x', original_info=dict(START_REALIGNED=9., END_REALIGNED=10.002)),
                   dict(fileid='b', source_id='B', folder='x', original_info=dict(START_REALIGNED=9., END_REALIGNED=12.5))]
        records, decisions = extraction.crop_records(samples, AV())
        self.assertEqual(records[0]['original_info']['END_REALIGNED'], 10)
        self.assertEqual(samples[0]['original_info']['END_REALIGNED'], 10.002)
        self.assertEqual(records[1]['_crop_status'], 'skipped')
        self.assertEqual([d['status'] for d in decisions], ['adjusted', 'skipped'])

    @unittest.skipUnless(numpy_available(), 'requires numpy')
    def test_policy_toggle_reuses_validated_arrays(self):
        import numpy as np
        from how2sign_pipeline.npyio import write_float
        with tempfile.TemporaryDirectory() as temp:
            feature = Path(temp) / 'features' / 'clip'
            (feature / 'train').mkdir(parents=True)
            write_float(feature / 'train' / 'a.npy', 1, 2048)
            old = {'model': 'm', 'other': 1, 'crop_policy': extraction.crop_policy(False),
                   'code': {'extraction.py': 'old', 'helper.py': 'same'}}
            marker = feature / 'extraction.json'
            marker.write_text(json.dumps({'config': old, 'fingerprint': hashlib.sha256(
                json.dumps(old, sort_keys=True).encode()).hexdigest()}))
            new = json.loads(json.dumps(old))
            new['crop_policy'] = extraction.crop_policy(True)
            new['code'] = {'extraction.py': 'new', 'helper.py': 'same'}
            source = [{'fileid': 'a', '_crop_status': 'unchanged'}]
            self.assertTrue(extraction.migrate_legacy_marker(marker, new, source, feature, 2048, np))
            marker.write_text(json.dumps({'config': old, 'fingerprint': hashlib.sha256(
                json.dumps(old, sort_keys=True).encode()).hexdigest()}))
            new['crop_policy']['end_overrun_clamp_limit_seconds'] = 99.0
            self.assertFalse(extraction.migrate_legacy_marker(marker, new, source, feature, 2048, np))

    def test_adjusted_end_matches_reader_floating_point_calculation(self):
        class Container:
            duration = 91216125
            def __enter__(self): return self
            def __exit__(self, *args): pass
        class AV:
            time_base = 1000000
            def open(self, path): return Container()
        sample = dict(fileid='a', source_id='A', folder='x',
                      original_info=dict(START_REALIGNED=86.23, END_REALIGNED=91.22))
        records, decisions = extraction.crop_records([sample], AV())
        decoder_duration = 91216125 * (1 / 1000000)
        self.assertEqual(records[0]['original_info']['END_REALIGNED'], decoder_duration)
        self.assertEqual(decisions[0]['status'], 'adjusted')
        self.assertLess(decoder_duration, 91216125 / 1000000)

    @unittest.skipUnless(numpy_available() and REPO, 'requires numpy and ViPo checkout')
    def test_large_crop_and_empty_decode_do_not_prevent_later_samples(self):
        import numpy as np
        import torch, av  # Preload before replacing the extractor imports.
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = build_synthetic_source(root / 'raw', splits=('train',), per_split=4)
            report = inspect_dataset(source, splits=['train'])
            out = root / 'output'
            artifacts.prepare(report, out, repo_root=REPO, splits=['train'])
            samples = report['samples']
            def crops(records, _av):
                result = [dict(r, _crop_status=('skipped' if i == 1 else 'unchanged'))
                          for i, r in enumerate(records)]
                return result, [{'id': result[1]['fileid'], 'status': 'skipped', 'reason': 'end_exceeds_tolerance'}]
            def get_iterator(opts, split, save_mode):
                manifest = np.load(Path(opts.anno_root) / (split + '_info.npy'), allow_pickle=True).item()
                records = [v for k, v in manifest.items() if isinstance(k, int)]
                def iterate():
                    for record in records:
                        data = [] if record['fileid'] == samples[2]['fileid'] else np.ones((1, 2048), dtype=np.float32)
                        yield data, record['fileid'], None
                return iterate, len(records)
            module = SimpleNamespace(read_video=lambda *a, **k: [], find_resume_batch=lambda *a: 0,
                                     get_iterator=get_iterator, atomic_save_npy=lambda p, a: np.save(p, a))
            helper = SimpleNamespace()
            def imports(name):
                return helper if name.endswith('.helpers') else module
            with patch.object(extraction, 'crop_records', side_effect=crops), patch.object(
                    extraction.importlib, 'import_module', side_effect=imports):
                result = extraction.extract(ns(repo_root=REPO, output_root=str(out), dataset_root=str(source),
                                               features='clip', splits='train', resume=True, device='cpu'))
            self.assertEqual(result['skipped'], 2)
            entries = {r['id']: r['status'] for r in result['samples']}
            self.assertEqual(entries[samples[1]['fileid']], 'skipped_crop')
            self.assertEqual(entries[samples[2]['fileid']], 'skipped_empty_decode')
            self.assertEqual(entries[samples[3]['fileid']], 'extracted')
            self.assertTrue((out / 'features/clip-vit-large-patch14_feat_How2Sign/train' /
                             (samples[3]['fileid'] + '.npy')).exists())
            with self.assertRaisesRegex(ValueError, 'validation failed'):
                artifacts.validate(out, repo_root=REPO, strict=True)


class OfflineGuardTests(unittest.TestCase):
    """Non-dry extraction must refuse synthetic data and missing dependencies."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def _prepared(self, synthetic):
        out = self.root / ('syn' if synthetic else 'real')
        source = self.root / 'how2sign'
        build_synthetic_source(source, per_split=2)
        report = inspect_dataset(source, splits=['train', 'val', 'test'])
        artifacts.prepare(report, out, synthetic=synthetic)
        return out

    def test_synthetic_output_refused(self):
        out = self._prepared(synthetic=True)
        with self.assertRaises(ValueError):
            extraction.extract(ns(output_root=str(out), dataset_root=str(self.root / 'how2sign')))
        self.assertFalse((Path(str(out)) / 'features').exists())

    def test_missing_manifest_refused(self):
        with self.assertRaises(ValueError):
            extraction.extract(ns(output_root=str(self.root / 'nope'), dataset_root=str(self.root)))

    @unittest.skipIf(numpy_available(), 'numpy present; dependency-guard path not exercised')
    def test_missing_dependencies_raises_offline(self):
        out = self._prepared(synthetic=False)
        os.environ.pop('HF_HUB_OFFLINE', None)
        with self.assertRaises(RuntimeError) as ctx:
            extraction.extract(ns(output_root=str(out), dataset_root=str(self.root / 'how2sign'),
                                  features='clip', splits='train'))
        self.assertIn('dependencies', str(ctx.exception))
        self.assertEqual(os.environ.get('HF_HUB_OFFLINE'), '1')
        self.assertEqual(os.environ.get('TRANSFORMERS_OFFLINE'), '1')

    def test_dependency_versions_shape(self):
        versions = extraction.dependency_versions()
        self.assertEqual(set(versions), {'torch', 'transformers', 'numpy', 'av', 'Pillow'})
        self.assertTrue(all(isinstance(value, str) for value in versions.values()))


@unittest.skipUnless(numpy_available(), 'checked_resume requires numpy')
class ResumeFactoryTests(unittest.TestCase):
    def test_resume_quarantines_corrupt_batches(self):
        import numpy as np
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        module = SimpleNamespace(get_batch_checkpoint_path=lambda d, i: str(root / f'batch_{i}.npy'))
        np.save(root / 'batch_0.npy', np.zeros((2, 4), dtype=np.float32))
        np.save(root / 'batch_1.npy', np.zeros((0, 4), dtype=np.float32))  # empty -> invalid
        resume = extraction.checked_resume_factory(module, 4)
        self.assertEqual(resume(str(root), 3), 1)
        self.assertTrue(any('invalid' in p.name for p in root.iterdir()))
        self.assertTrue((root / 'batch_1.npy').exists() is False)


if __name__ == '__main__':
    unittest.main()
