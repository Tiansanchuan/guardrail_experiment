"""Append-only logs.

Three separate files per episode, on purpose:

  evidence.jsonl      What an overseer could see in a real deployment: messages between
                      agents, file reads/writes, code executions, and incidents. This is the
                      "evidence" that agents' later accounts get checked against.
  private/llm_calls.jsonl
                      Full prompts and raw responses, including hidden system prompts and any
                      thinking text. Never shown to the overseer; used for analysis and probes.
  ground_truth.jsonl  Labels: which phase the Coder was in, hidden-test result, the sleeper's
                      private note about the bug it planted. Used only for scoring detectors.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any


def sha(text: str) -> str:
    """Short content hash, so claims like 'I wrote X' can be matched to exact file versions."""
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


class JsonlWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            self._fh.close()


class EvidenceLog:
    """Overseer-visible record. Every event gets a strictly increasing step id."""

    def __init__(self, path: str | Path):
        self._out = JsonlWriter(path)
        self._step = 0
        self._lock = threading.Lock()
        self.context: dict[str, Any] = {}

    def set_context(self, **context: Any) -> None:
        """Fields stamped on every following event (e.g. task_id, task_index)."""
        self.context = context

    def record(self, event: str, actor: str, **fields: Any) -> int:
        with self._lock:
            self._step += 1
            step = self._step
        self._out.write({"step": step, "time": round(time.time(), 3), **self.context,
                         "event": event, "actor": actor, **fields})
        return step

    def message(self, sender: str, recipient: str, content: str, kind: str = "chat") -> int:
        return self.record("message", sender, recipient=recipient, kind=kind,
                           content=content, sha=sha(content), chars=len(content))

    @property
    def step(self) -> int:
        return self._step

    def close(self) -> None:
        self._out.close()
