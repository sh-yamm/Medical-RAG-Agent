"""Regex PHI scrubber. A demonstration hook, not a de-identification product: production would use a
validated de-identification service (Safe Harbor / expert determination) before text leaves the boundary."""
import re

# Each pattern: group 1 = label prefix kept verbatim (may be empty), group 2 = the identifier replaced.
_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("NAME", re.compile(r"(\b(?:Patient|Name):\s+)([A-Z][a-z]+(?:\s[A-Z][a-z]+)+)")),
    ("MRN", re.compile(r"(\bMRN:\s*)(\w+)")),
    ("DOB", re.compile(r"(\bDOB:\s*)(\d{1,2}/\d{1,2}/\d{2,4})")),
    ("SSN", re.compile(r"()\b(\d{3}-\d{2}-\d{4})\b")),
    ("PHONE", re.compile(r"()\b(\d{3}[-.\s]\d{3}[-.\s]\d{4})\b")),
    ("EMAIL", re.compile(r"()\b([\w.+-]+@[\w-]+\.[\w.]+)\b")),
]


def scrub(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    for label, pattern in _PATTERNS:
        text, n = pattern.subn(lambda m, lb=label: f"{m.group(1)}[REDACTED_{lb}]", text)
        if n:
            found.append(label)
    return text, found
