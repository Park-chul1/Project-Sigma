"""Saved-model label timing shared by research and broker-facing loaders."""
from __future__ import annotations

import json
from pathlib import Path


def read_target_availability(input_dir: Path) -> dict:
    path = Path(input_dir) / 'target_availability.json'
    if not path.exists():
        return {'target_return_kind': 'close_to_close', 'label_delay_sessions': 1,
                'metadata_status': 'legacy close-to-close default; terminal availability is separately masked'}
    metadata = json.loads(path.read_text())
    kind = metadata.get('target_return_kind')
    delay = metadata.get('label_delay_sessions')
    if kind not in {'close_to_close', 'next_open_to_following_open'}:
        raise ValueError('Unsupported target_return_kind in target_availability.json')
    if isinstance(delay, bool) or not isinstance(delay, int) or delay < 1:
        raise ValueError('target_availability.json label_delay_sessions must be a positive integer')
    if kind == 'next_open_to_following_open' and delay < 2:
        raise ValueError('Next-open to following-open targets require label_delay_sessions >= 2')
    return metadata


def require_legacy_close_target(input_dir: Path, consumer: str) -> dict:
    """Fail before reading data/orders if a consumer only implements lag one."""
    metadata = read_target_availability(input_dir)
    if metadata['target_return_kind'] != 'close_to_close' or metadata['label_delay_sessions'] != 1:
        raise ValueError(f'{consumer} supports only close-to-close targets with label delay 1; use the explicit timing-aware research runner for this model')
    return metadata
