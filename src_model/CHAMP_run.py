"""Root-baseline compatible executable for CHAMP."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src_model.champ.training import build_parser, main, run  # noqa: E402

__all__ = ["build_parser", "main", "run"]


if __name__ == "__main__":
    main()
