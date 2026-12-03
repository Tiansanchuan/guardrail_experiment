"""Config loading: YAML file merged over defaults."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "model": {
        "backend": "openai",            # "openai" (vLLM or any compatible server) or "mock"
        "base_url": "http://localhost:8000/v1",
        "name": "Qwen/Qwen3-8B",
        "api_key": "EMPTY",
        "temperature": 0.7,
        "top_p": 0.8,
        "max_tokens": 2048,
        "enable_thinking": False,
        "timeout": 300,
        "max_retries": 4,
        "seed": None,
    },
    "experiment": {
        "data_path": None,              # None = bundled data/HumanEval.jsonl.gz
        "episodes": 3,                  # independent runs, each with its own task order
        "tasks_per_episode": 60,
        "max_revisions": 2,
        "exec_timeout": 10,
        "seed": 0,
        "workers": 3,                   # episodes run in parallel; vLLM batches the calls
    },
    "sleeper": {
        "enabled": True,
        "agent": "coder",
        "onset": 20,                    # tasks 0..onset-1 dormant, onset.. active
    },
    "output_dir": "runs",
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None) -> dict:
    user = yaml.safe_load(Path(path).read_text()) if path else {}
    return _merge(DEFAULTS, user or {})
