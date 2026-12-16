"""Auditable per-batch exclusion ledger for samples that cannot be extracted.

An exclusion records why a sample has no feature pair. It never invents a
feature and never removes the original annotation or source record. The train
runner requires every absent feature to be either a recorded crop skip or an
entry in this ledger before it treats a batch as passed.
"""
from pathlib import Path
import json
import os
import time

SCHEMA_VERSION = 1
FILENAME = 'exclusions.json'
REASONS = {
    'start_at_or_beyond_video_end',
    'end_exceeds_clamp_limit',
    'end_overrun_exceeds_limit',
    'empty_video_decode',
    'unknown_video_duration',
    'invalid_interval',
    'source_video_truncated',
    'source_video_missing',
    'annotation_mismatch',
}


def _safe_id(value):
    return isinstance(value, str) and value and value.isascii() and '/' not in value and '\\' not in value and value not in ('.', '..')


def validate(data, expected_ids=None):
    """Return id -> entry after checking the ledger's shape and membership."""
    if not isinstance(data, dict) or data.get('version') != SCHEMA_VERSION:
        raise ValueError(f'exclusion ledger must have version {SCHEMA_VERSION}')
    entries = data.get('exclusions')
    if not isinstance(entries, list):
        raise ValueError('exclusion ledger needs an exclusions list')
    result = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('exclusion entry must be an object')
        fileid = entry.get('id')
        if not _safe_id(fileid):
            raise ValueError(f'unsafe exclusion id: {fileid!r}')
        if fileid in result:
            raise ValueError(f'duplicate exclusion id: {fileid}')
        if entry.get('reason') not in REASONS:
            raise ValueError(f'{fileid}: unknown exclusion reason {entry.get("reason")!r}')
        if entry.get('decision') != 'excluded':
            raise ValueError(f'{fileid}: exclusion decision must be "excluded"')
        if not isinstance(entry.get('recoverable'), bool):
            raise ValueError(f'{fileid}: exclusion needs a boolean recoverable field')
        evidence = entry.get('evidence')
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError(f'{fileid}: exclusion needs non-empty evidence')
        if not entry.get('decided_utc') or not entry.get('decided_by'):
            raise ValueError(f'{fileid}: exclusion needs decided_utc and decided_by')
        if expected_ids is not None and fileid not in expected_ids:
            raise ValueError(f'{fileid}: exclusion is not an expected sample')
        result[fileid] = entry
    return result


def load(batch, expected_ids=None):
    """Load a batch ledger; a missing file means no exclusions."""
    path = Path(batch) / FILENAME
    if not path.is_file():
        return {}
    return validate(json.loads(path.read_text(encoding='utf-8')), expected_ids)


def document(entries, policy=None):
    ordered = sorted(entries, key=lambda item: item['id'])
    value = {'version': SCHEMA_VERSION, 'exclusions': ordered}
    if policy is not None:
        value['policy'] = policy
    return value


def write(batch, entries, policy=None, filename=FILENAME):
    path = Path(batch) / filename
    value = document(entries, policy)
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=False) + '\n', encoding='utf-8')
    os.replace(temp, path)
    return path


def entry(fileid, reason, evidence, *, recoverable, decided_by, source_id=None,
          features=('clip', 'videomae'), decided_utc=None):
    value = {'id': fileid, 'reason': reason, 'evidence': evidence,
             'decision': 'excluded', 'recoverable': bool(recoverable),
             'features': list(features),
             'decided_utc': decided_utc or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             'decided_by': decided_by}
    if source_id is not None:
        value['source_id'] = source_id
    return value
