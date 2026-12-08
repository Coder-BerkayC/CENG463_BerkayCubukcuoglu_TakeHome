"""Atomic Linux two-worker fit-attempt ledger. Tests use synthetic model IDs only."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from experiment_control import PreflightError, require_partition


def fit_key(*, dataset: str, model: str, scaler: str, candidate: dict, fold: int,
            partition: str = "train") -> str:
    require_partition(partition)
    if not dataset or not model or not scaler or not isinstance(candidate, dict):
        raise PreflightError("A complete fit identity is required")
    if not isinstance(fold, int) or isinstance(fold, bool) or fold < 0:
        raise PreflightError("Invalid fold ID")
    identity = {"dataset": dataset, "model": model, "scaler": scaler,
                "candidate": candidate, "fold": fold, "partition": partition}
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"),
                            allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class FitLedger:
    """Reserve a fit atomically before training. Failed attempts block further fits."""

    def __init__(self, path: Path, *, cap: int | None = 9000):
        self.path = Path(path)
        if cap is not None and (type(cap) is not int or cap < 1):
            raise ValueError("Invalid fit cap")
        self.cap = cap
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.path.with_name(self.path.name + ".lock")

    def _load(self) -> dict:
        if not self.path.exists():
            return {"version": 1, "cap": self.cap, "attempts": [], "active": {}}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data["cap"] != self.cap or data["version"] != 1:
            raise PreflightError("Ledger version or cap mismatch")
        return data

    def _save(self, data: dict) -> None:
        fd, tmp = tempfile.mkstemp(prefix=".fit_ledger_", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
                out.write("\n")
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, self.path)
            # Persist the directory entry as well as the JSON contents on Linux.
            dir_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def _transaction(self, updater):
        with self.lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                data = self._load()
                result = updater(data)
                self._save(data)
                return result
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def remove_cap(self, *, expected_keys: set[str]) -> None:
        """Atomic migration of an existing, fully reconciled completed ledger.

        Caller must hold the exclusive controller and worker guards and verify
        all checkpoints before calling. The old capped instance is deliberately
        unusable after migration; construct FitLedger(path, cap=None).
        """
        if self.cap is None or not self.path.is_file():
            raise PreflightError("Existing finite-cap ledger required")
        expected = set(expected_keys)
        if not expected:
            raise PreflightError("Published prior fit keys required")

        def update(data):
            attempts = data["attempts"]
            keys = {a["key"] for a in attempts}
            if (data["active"] or len(keys) != len(attempts) or keys != expected
                    or any(a["id"] != i or a["status"] != "completed"
                           or a["partition"] != "train"
                           for i, a in enumerate(attempts, 1))):
                raise PreflightError("Migration refused: prior ledger not fully reconciled")
            data["cap"] = None

        self._transaction(update)

    def reserve(self, key: str, *, partition: str = "train") -> int:
        require_partition(partition)
        if partition != "train":
            raise PreflightError("Fit ledger is train-only until final freeze")
        if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise PreflightError("Fit key must be a SHA256 hex string")

        def update(data):
            attempts = data["attempts"]
            if any(a["status"] == "failed" for a in attempts):
                raise PreflightError("Previous fit failed; stop and review")
            if self.cap is not None and len(attempts) >= self.cap:
                raise PreflightError("Fit cap reached")
            if key in data["active"] or any(a["key"] == key for a in attempts):
                raise PreflightError("Duplicate or in-progress fit key")
            if len(data["active"]) >= 2:
                raise PreflightError("Two-worker active reservation limit reached")
            attempt_id = len(attempts) + 1
            attempts.append({"id": attempt_id, "key": key, "partition": partition,
                             "status": "reserved"})
            data["active"][key] = attempt_id
            return attempt_id

        return self._transaction(update)

    def finish(self, key: str, *, success: bool, error: str | None = None) -> None:
        def update(data):
            if key not in data["active"]:
                raise PreflightError("No active fit reservation")
            attempt = data["attempts"][data["active"].pop(key) - 1]
            attempt["status"] = "completed" if success else "failed"
            if not success:
                attempt["error"] = (error or "unspecified failure")[:500]

        self._transaction(update)

    def assert_resume_ready(self) -> None:
        """Controller startup guard; call only before launching any workers.

        Active reservations are ambiguous after interruption. Never reclaim them
        automatically. The controller must stop/join all workers before review.
        """
        state = self.summary()
        if state["active"] or state["failed"]:
            raise PreflightError("Unresolved fit reservations or failures; stop and review")

    def mark_interrupted(self, *, all_workers_stopped: bool, reason: str) -> int:
        """Explicit review action, never a retry. Caller must prove worker shutdown.

        Any reserved attempt might already have consumed a fit. Retain its key and
        budget charge, mark failed and keep the fail-stop gate closed.
        """
        if all_workers_stopped is not True or not isinstance(reason, str) or not reason.strip():
            raise PreflightError("Confirmed worker shutdown and review reason required")

        def update(data):
            count = len(data["active"])
            for key, attempt_id in data["active"].items():
                attempt = data["attempts"][attempt_id - 1]
                attempt["status"] = "failed"
                attempt["error"] = ("Interrupted; " + reason.strip())[:500]
            data["active"].clear()
            return count

        return self._transaction(update)

    def status(self, key: str) -> str | None:
        """Inspect a persisted key under the same shared lock as summary."""
        with self.lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            try:
                for attempt in self._load()["attempts"]:
                    if attempt["key"] == key:
                        return attempt["status"]
                return None
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def summary(self) -> dict:
        with self.lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            try:
                data = self._load()
                return {"cap": self.cap, "attempts": len(data["attempts"]),
                        "completed": sum(x["status"] == "completed" for x in data["attempts"]),
                        "failed": sum(x["status"] == "failed" for x in data["attempts"]),
                        "active": len(data["active"])}
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
