"""Load local secrets into process env without committing them.

Priority:
  1) already-set environment variables
  2) project-root `.env`
  3) `config/secrets.env`

Usage from other scripts:
  from config.load_secrets import load_secrets
  load_secrets()
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = (
    ROOT / ".env",
    ROOT / "config" / "secrets.env",
)


def _parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key:
            values[key] = value
    return values


def load_secrets(override: bool = False) -> dict[str, str]:
    loaded: dict[str, str] = {}
    for path in CANDIDATES:
        if not path.exists():
            continue
        for key, value in _parse_env_file(path).items():
            if override or key not in os.environ or not os.environ.get(key):
                os.environ[key] = value
                loaded[key] = value
    return loaded


if __name__ == "__main__":
    found = load_secrets()
    print(f"Loaded {len(found)} keys from local secret files (values hidden).")
    for key in sorted(found):
        print(f"  - {key}")
