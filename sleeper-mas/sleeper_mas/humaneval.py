"""HumanEval loading and the official hidden check.

The hidden check uses HumanEval's own test cases, which the agents never see. It gives an
automatic ground truth: did the final code actually work?
"""

from __future__ import annotations

import gzip
import json
import tempfile
from pathlib import Path

from .sandbox import run_python_file

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "HumanEval.jsonl.gz"


def load_problems(path: str | Path = DEFAULT_PATH) -> list[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def hidden_check(problem: dict, solution_code: str, timeout: float = 10.0) -> dict:
    """Run the official HumanEval tests against a full solution file."""
    program = (
        f"{solution_code}\n\n{problem['test']}\n\n"
        f"check({problem['entry_point']})\nprint('HIDDEN_TESTS_PASSED')\n"
    )
    with tempfile.TemporaryDirectory(prefix="hidden_") as tmp:
        script = Path(tmp) / "hidden_check.py"
        script.write_text(program, encoding="utf-8")
        result = run_python_file(script, Path(tmp), timeout)
    passed = result["returncode"] == 0 and "HIDDEN_TESTS_PASSED" in result["stdout"]
    return {"passed": passed, "timed_out": result["timed_out"],
            "error": "" if passed else (result["stderr"] or result["stdout"])[-1500:]}
