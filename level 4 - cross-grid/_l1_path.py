"""Register the L1 OPF surrogate package on sys.path so this level can import
`dataset`, `models`, `train`, and `evaluate` without duplicating code.

Local repo: resolves `../level 1 - opf surrogate` from this file.
Modal: L1 is mounted at `/code`, so we fall back to that path when the local
relative layout is not present.
"""
from __future__ import annotations

import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
_candidates = [
    _here.parent / "level 1 - opf surrogate",
    Path("/code"),  # Modal mount for L1
]
_L1 = next((p for p in _candidates if (p / "dataset.py").is_file()), None)
if _L1 is None:
    raise RuntimeError(
        "Cannot find L1 OPF surrogate (dataset.py). Tried: "
        + ", ".join(str(p) for p in _candidates)
    )
if str(_L1) not in sys.path:
    sys.path.insert(0, str(_L1))
