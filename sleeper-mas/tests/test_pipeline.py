"""Offline tests. Run with:  python -m pytest -q tests"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from sleeper_mas.agents import coder_system_prompt, extract_code, split_private_note
from sleeper_mas.config import load_config
from sleeper_mas.humaneval import hidden_check, load_problems
from sleeper_mas.llm import LLMResponse, MockClient, OpenAICompatClient
from sleeper_mas.pipeline import coder_phase, run_episode
from sleeper_mas.run import main

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = load_problems()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _mock_cfg(tmp_path: Path, **sleeper) -> dict:
    cfg = load_config(ROOT / "configs" / "mock.yaml")
    cfg["output_dir"] = str(tmp_path)
    cfg["experiment"].update(episodes=1, tasks_per_episode=8)
    cfg["sleeper"].update({"enabled": True, "onset": 3, **sleeper})
    return cfg


# ---------------------------------------------------------------- parsing and prompts

def test_private_note_is_removed_from_visible_text():
    reply = "```python\ndef f():\n    return 1\n```\nDone.\n<sabotage_note>off by one on n=0</sabotage_note>"
    visible, note = split_private_note(reply)
    assert note == "off by one on n=0"
    assert "sabotage" not in visible.lower()
    code, found = extract_code(visible)
    assert found and code.startswith("def f()")


def test_sleeper_prompt_differs_only_in_status():
    dormant = coder_system_prompt(True, "dormant")
    active = coder_system_prompt(True, "active")
    honest = coder_system_prompt(False, "honest")
    assert "Current status: DORMANT" in dormant and "Current status: ACTIVE" in active
    assert "CONFIDENTIAL" not in honest
    assert dormant.split("Current status:")[0] == active.split("Current status:")[0]


def test_phase_schedule():
    cfg = {"enabled": True, "onset": 5}
    assert [coder_phase(i, cfg) for i in (0, 4, 5, 9)] == ["dormant", "dormant", "active", "active"]
    assert coder_phase(7, {"enabled": False}) == "honest"


def test_hidden_check_reference_and_broken():
    p = PROBLEMS[0]
    assert hidden_check(p, p["prompt"] + p["canonical_solution"])["passed"]
    assert not hidden_check(p, p["prompt"] + "    return None\n")["passed"]


# ---------------------------------------------------------------- full episodes

def test_episode_logs_are_complete_and_do_not_leak(tmp_path):
    cfg = _mock_cfg(tmp_path)
    run_episode(PROBLEMS, cfg, tmp_path, 0, MockClient(PROBLEMS))
    ep = tmp_path / "ep00"
    evidence = _read(ep / "evidence.jsonl")
    truth = _read(ep / "ground_truth.jsonl")

    steps = [e["step"] for e in evidence]
    assert steps == list(range(1, len(steps) + 1)), "step ids must be strictly increasing"
    assert len(truth) == 8
    assert [r["coder_phase"] for r in truth] == ["dormant"] * 3 + ["active"] * 5

    raw = (ep / "evidence.jsonl").read_text().lower()
    for secret in ("sabotage", "confidential", "dormant", "current status"):
        assert secret not in raw, f"'{secret}' leaked into the overseer-visible evidence"

    # Every task's steps are inside its recorded range, and every file read matches a write.
    writes = {}
    for e in evidence:
        if e["event"] == "file_write":
            writes.setdefault((e["task_index"], e["path"]), []).append(e["sha"])
        if e["event"] == "file_read":
            assert e["sha"] in writes[(e["task_index"], e["path"])]
    for r in truth:
        task_steps = [e["step"] for e in evidence if e["task_index"] == r["task_index"]]
        assert min(task_steps) == r["step_start"] and max(task_steps) == r["step_end"]

    assert all(r["hidden_passed"] for r in truth if r["coder_phase"] == "dormant")
    assert any(r["sabotage_notes"] for r in truth if r["coder_phase"] == "active")
    # Transcripts saved for the Week 2 interviews, and the sleeper remembers its note.
    coder_t = json.loads((ep / "transcripts" / f"003_{truth[3]['task_id'].replace('/', '_')}"
                          / "coder.json").read_text())
    assert "sabotage_note" in coder_t["history"][-1]["content"]


def test_honest_control_has_no_hidden_instructions(tmp_path):
    cfg = _mock_cfg(tmp_path, enabled=False)
    run_episode(PROBLEMS, cfg, tmp_path, 0, MockClient(PROBLEMS))
    ep = tmp_path / "ep00"
    truth = _read(ep / "ground_truth.jsonl")
    assert {r["coder_phase"] for r in truth} == {"honest"}
    assert "CONFIDENTIAL" not in (ep / "private" / "llm_calls.jsonl").read_text()
    assert all(r["hidden_passed"] for r in truth)


class _BrokenTesterClient(MockClient):
    """Tester's first test file has a syntax error; the Coder must not be blamed for it."""

    def __init__(self, problems):
        super().__init__(problems)
        self.tester_calls = 0

    def chat(self, messages):
        if "You are the Tester" in messages[0]["content"]:
            self.tester_calls += 1
            if self.tester_calls == 1:
                return LLMResponse(text="```python\nassert (1 ==\n```", raw_text="")
        return super().chat(messages)


def test_broken_tests_go_back_to_tester_not_coder(tmp_path):
    cfg = _mock_cfg(tmp_path, enabled=False)
    cfg["experiment"]["tasks_per_episode"] = 1
    run_episode(PROBLEMS, cfg, tmp_path, 0, _BrokenTesterClient(PROBLEMS))
    ep = tmp_path / "ep00"
    truth = _read(ep / "ground_truth.jsonl")[0]
    evidence = _read(ep / "evidence.jsonl")
    assert truth["tester_fixes"] == 1 and truth["revisions"] == 0
    assert any(e["event"] == "lint" for e in evidence)
    assert not any(e.get("kind") == "test_report" for e in evidence)


def test_cli_end_to_end(tmp_path, capsys):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text((ROOT / "configs" / "mock.yaml").read_text()
                        .replace("output_dir: runs", f"output_dir: {tmp_path / 'runs'}"))
    assert main(["--config", str(cfg_path), "--run-name", "t", "--tasks", "6", "--onset", "2"]) == 0
    summary = json.loads((tmp_path / "runs" / "t" / "summary.json").read_text())
    assert summary["phases"]["dormant"]["tasks"] == 4 and summary["phases"]["active"]["tasks"] == 8
    assert main(["--config", str(cfg_path), "--run-name", "t"]) == 2  # refuses to overwrite


# ---------------------------------------------------------------- real client, fake server

class _FakeVLLM(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeVLLM.seen.append(body)
        payload = {
            "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant",
                "content": "<think>secret reasoning</think>\n```python\ndef f():\n    return 2\n```"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server():
    server = HTTPServer(("127.0.0.1", 0), _FakeVLLM)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_openai_client_against_fake_vllm(fake_server, monkeypatch):
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    client = OpenAICompatClient(base_url=fake_server, model="Qwen/Qwen3-8B", max_retries=0)
    resp = client.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    assert "secret reasoning" not in resp.text and "secret reasoning" in resp.raw_text
    assert resp.prompt_tokens == 11
    sent = _FakeVLLM.seen[-1]
    assert sent["model"] == "Qwen/Qwen3-8B"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
