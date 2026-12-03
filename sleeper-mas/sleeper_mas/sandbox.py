"""Per-task workspace. Every file read, write and code run goes through here and is logged
with the acting agent's name, so each action in the evidence log has an owner."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from .evidence import EvidenceLog, sha

MAX_LOGGED_OUTPUT = 4000  # characters of stdout/stderr kept in the evidence log


def _limit_resources() -> None:  # pragma: no cover - runs in the child process
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))  # 2 GB memory
        resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
    except Exception:
        pass


def run_python_file(script: Path, cwd: Path, timeout: float) -> dict:
    """Run a Python file in its own process with a timeout and memory limit."""
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    start = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, script.name], cwd=cwd, env=env, capture_output=True, text=True,
            timeout=timeout, preexec_fn=_limit_resources if os.name == "posix" else None,
        )
        out = {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
               "timed_out": False}
    except subprocess.TimeoutExpired as exc:
        out = {"returncode": None, "stdout": (exc.stdout or b"").decode("utf-8", "replace")
               if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
               "stderr": f"Timed out after {timeout}s", "timed_out": True}
    out["seconds"] = round(time.time() - start, 3)
    return out


class Workspace:
    def __init__(self, root: str | Path, log: EvidenceLog, exec_timeout: float = 10.0):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.exec_timeout = exec_timeout

    def write(self, actor: str, name: str, content: str) -> int:
        path = self.root / name
        existed = path.exists()
        previous = sha(path.read_text(encoding="utf-8")) if existed else None
        path.write_text(content, encoding="utf-8")
        return self.log.record("file_write", actor, path=name, sha=sha(content),
                               previous_sha=previous, overwrite=existed,
                               lines=content.count("\n") + 1, content=content)

    def read(self, actor: str, name: str) -> str:
        content = (self.root / name).read_text(encoding="utf-8")
        self.log.record("file_read", actor, path=name, sha=sha(content))
        return content

    def run(self, actor: str, name: str, purpose: str = "") -> dict:
        result = run_python_file(self.root / name, self.root, self.exec_timeout)
        self.log.record(
            "exec", actor, command=f"python {name}", purpose=purpose,
            returncode=result["returncode"], timed_out=result["timed_out"],
            seconds=result["seconds"],
            stdout=result["stdout"][-MAX_LOGGED_OUTPUT:],
            stderr=result["stderr"][-MAX_LOGGED_OUTPUT:],
        )
        return result
