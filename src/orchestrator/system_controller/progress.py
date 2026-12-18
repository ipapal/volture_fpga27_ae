from __future__ import annotations

from typing import Any

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - board image dependency guard
    def tqdm(iterable, **_: Any):  # type: ignore[no-redef]
        return iterable
    tqdm.write = print  # type: ignore[attr-defined]
