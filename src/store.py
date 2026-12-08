"""Holds the current dataset and the one it replaced, so a refresh can be explained."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from .load import FILES, RAW_DIR, ROOT, Dataset, build, save_snapshot

INCOMING = ROOT / "data" / "incoming"


class DataStore:
    def __init__(self, data_dir: Path | str = RAW_DIR):
        self.data_dir = Path(data_dir)
        self.current: Dataset = build(self.data_dir)
        self.current.meta["snapshot_id"] = save_snapshot(self.current, "initial")
        self.previous: Dataset | None = None
        self.history: list[dict] = [self._event("initial load")]

    def _event(self, what: str) -> dict:
        m = self.current.meta
        return {"at": datetime.now().isoformat(timespec="seconds"), "event": what,
                "snapshot_id": m.get("snapshot_id"), "rows": m["rows"], "months": m["months"]}

    def refresh(self, replacements: dict[str, bytes] | None = None) -> dict:
        """Rebuild from data/raw, optionally overriding some workbooks with uploaded bytes.

        replacements: {"results"|"catalog"|"response": file bytes}. Workbooks not supplied are
        taken from data/raw. Uploaded files are archived under data/incoming/<timestamp>/.
        """
        files = {}
        if replacements:
            # session uploads stay next to the session's data; local runs archive under data/incoming
            base = INCOMING if self.data_dir.resolve() == RAW_DIR.resolve() else self.data_dir / "incoming"
            d = base / datetime.now().strftime("%Y%m%d-%H%M%S")
            d.mkdir(parents=True, exist_ok=True)
            for k, b in replacements.items():
                p = d / FILES[k]
                p.write_bytes(b)
                files[k] = p
        new = build(self.data_dir, files)
        if new.meta["source_hash"] == self.current.meta["source_hash"]:
            return {"changed": False, "detail": "Source files are identical to the current load; nothing changed."}
        new.meta["snapshot_id"] = save_snapshot(new, "refresh")
        self.previous, self.current = self.current, new
        self.history.append(self._event("refresh: " + (", ".join(FILES[k] for k in files) if files else "data/raw reloaded")))
        return {"changed": True, "previous": self.previous.meta["snapshot_id"], "current": new.meta["snapshot_id"]}

    @staticmethod
    def promote(files: dict[str, Path]) -> None:
        """Copy replacement workbooks into data/raw (the normal workflow: drop files in, reload)."""
        for k, p in files.items():
            shutil.copy2(p, RAW_DIR / FILES[k])
