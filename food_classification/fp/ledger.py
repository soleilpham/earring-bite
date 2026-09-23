"""Append-only results ledger, so every stage is resumable and safe to shard
across SLURM array tasks.

Each completed unit of work (one model x window x target x fold, say) is one
JSON line. A run first loads every key already present and skips those units,
so killing a job and re-running the identical command picks up where it left
off instead of redoing work.

Concurrency: each writer appends to its OWN shard file (`<name>.<shard>.jsonl`)
and readers glob all shards. That avoids interleaved-write corruption between
array tasks entirely, rather than relying on append atomicity holding for
whatever line length happens to be produced.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import time

from . import config as C


def make_key(**parts) -> str:
    """Stable identifier for one unit of work. Order-independent: the same
    parts always hash the same regardless of kwarg order."""
    payload = json.dumps({k: parts[k] for k in sorted(parts)}, sort_keys=True, default=str)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


class Ledger:
    def __init__(self, name: str, shard: str | int = 0, results_dir: str | None = None):
        self.dir = results_dir or C.RESULTS_DIR
        self.name = name
        self.shard = str(shard)
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, f"{name}.{self.shard}.jsonl")
        self._done = self._load_done()

    def _shard_paths(self) -> list[str]:
        return sorted(glob.glob(os.path.join(self.dir, f"{self.name}.*.jsonl")))

    def _load_done(self) -> set[str]:
        done = set()
        for path in self._shard_paths():
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        done.add(json.loads(line)["key"])
                    except (json.JSONDecodeError, KeyError):
                        # A run killed mid-write can leave one torn final line;
                        # skip it rather than refusing to resume the whole job.
                        continue
        return done

    def is_done(self, key: str) -> bool:
        return key in self._done

    def append(self, key: str, record: dict) -> None:
        row = {"key": key, "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
        with open(self.path, "a") as f:
            f.write(json.dumps(row, default=_json_default) + "\n")
        self._done.add(key)

    def records(self) -> list[dict]:
        """Every record across all shards, most recent write order preserved
        per shard. Later duplicates of a key win (a deliberate re-run
        overrides an earlier result)."""
        by_key: dict[str, dict] = {}
        for path in self._shard_paths():
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "key" in rec:
                        by_key[rec["key"]] = rec
        return list(by_key.values())

    def __len__(self) -> int:
        return len(self._done)


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
