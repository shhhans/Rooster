"""Strict Waking Landscape privacy sanitizer for all HTTP-facing payloads."""
from __future__ import annotations

import re
from typing import Any, Dict, Mapping

__all__ = ['sanitize_public']

_FORBIDDEN_KEY_PARTS = (
    'landscape', 'waking_landscape', 'pulls', 'tau_hours', 'target_pct',
    'linked_pull', 'pull_id', 'terrain',
)
_FORBIDDEN_TEXT_REPLACEMENTS = (
    ('waking_landscape', 'schedule'),
    ('landscape', 'schedule'),
    ('tau_hours', 'duration'),
    ('pulls', 'items'),
    ('target_pct', 'importance'),
)


def _sanitize_string(text: str) -> str:
    result = text
    for needle, replacement in _FORBIDDEN_TEXT_REPLACEMENTS:
        if needle in result.lower():
            result = re.sub(re.escape(needle), replacement, result,
                            flags=re.IGNORECASE)
    return result


def sanitize_public(value: Any) -> Any:
    """Recursively remove internal landscape fields before HTTP output."""
    if isinstance(value, Mapping):
        cleaned: Dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(part in lowered for part in _FORBIDDEN_KEY_PARTS):
                continue
            cleaned[str(key)] = sanitize_public(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_public(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_public(item) for item in value]
    if isinstance(value, str):
        return _sanitize_string(value)
    return value
