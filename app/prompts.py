"""Versioned system prompts live in prompts/system_<version>.md so they can be diffed and evaluated."""
from pathlib import Path


def load_prompt(prompts_dir: Path, version: str) -> str:
    path = Path(prompts_dir) / f"system_{version}.md"
    if not path.exists():
        raise FileNotFoundError(f"Unknown prompt version '{version}' ({path})")
    return path.read_text(encoding="utf-8").strip()
