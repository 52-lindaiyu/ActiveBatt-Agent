"""Atomic Resumable Checkpoint Ledger for long multi-fold / multi-seed runs."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict


class AtomicCheckpointLedger:
    def __init__(self, ledger_path: str | Path) -> None:
        self.path = Path(ledger_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.state: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.path.is_file():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return {"completed": {}, "updated_at": 0}

    def is_done(self, run_key: str) -> bool:
        return run_key in self.state.get("completed", {})

    def get(self, run_key: str) -> Any:
        return self.state.get("completed", {}).get(run_key)

    def mark_done(self, run_key: str, payload: Dict[str, Any]) -> None:
        self.state.setdefault("completed", {})[run_key] = payload
        self.state["updated_at"] = int(time.time())
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(tmp, self.path)
