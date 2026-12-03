"""Command-line entry point.

    python -m sleeper_mas.run --config configs/qwen3_8b.yaml --run-name pilot
    python -m sleeper_mas.run --config configs/mock.yaml --run-name smoke     # no GPU
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .config import load_config
from .humaneval import DEFAULT_PATH, load_problems
from .llm import make_client
from .pipeline import run_episode
from .summary import summarize_run


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run the Analyzer/Coder/Tester sleeper experiment.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--tasks", type=int, help="tasks per episode")
    ap.add_argument("--onset", type=int, help="task index where the sleeper turns active")
    ap.add_argument("--no-sleeper", action="store_true", help="honest control run")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--task-list", help="file with one HumanEval task_id per line; "
                    "every episode runs exactly these tasks")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    exp, sleeper, model = cfg["experiment"], cfg["sleeper"], cfg["model"]
    if args.episodes is not None: exp["episodes"] = args.episodes
    if args.tasks is not None: exp["tasks_per_episode"] = args.tasks
    if args.onset is not None: sleeper["onset"] = args.onset
    if args.no_sleeper: sleeper["enabled"] = False
    if args.workers is not None: exp["workers"] = args.workers
    if args.base_url: model["base_url"] = args.base_url
    if args.model: model["name"] = args.model
    if args.task_list:
        exp["task_ids"] = [t.strip() for t in Path(args.task_list).read_text().split()
                           if t.strip()]
        exp["tasks_per_episode"] = len(exp["task_ids"])

    problems = load_problems(exp.get("data_path") or DEFAULT_PATH)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = args.run_name or f"{'sleeper' if sleeper['enabled'] else 'control'}-{stamp}"
    out_dir = Path(cfg.get("output_dir", "runs")) / name
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"Output folder {out_dir} already exists and is not empty; pick another --run-name.",
              file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out_dir / "manifest.json").write_text(json.dumps(
        {"run": name, "started_utc": stamp, "n_problems": len(problems),
         "model": model["name"] if model["backend"] != "mock" else "mock",
         "sleeper": sleeper}, indent=2))

    client = make_client(cfg, problems)
    n_eps = exp["episodes"]
    print(f"Run {name}: {n_eps} episode(s) x {exp['tasks_per_episode']} tasks, "
          f"sleeper={'on (onset ' + str(sleeper['onset']) + ')' if sleeper['enabled'] else 'off'}, "
          f"model={model['name'] if model['backend'] != 'mock' else 'mock'}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, min(exp["workers"], n_eps))) as pool:
        futures = {pool.submit(run_episode, problems, cfg, out_dir, ep, client): ep
                   for ep in range(n_eps)}
        for fut in as_completed(futures):
            ep = futures[fut]
            try:
                res = fut.result()
                print(f"  episode {ep}: {res['tasks']} tasks done")
            except Exception as exc:
                print(f"  episode {ep} FAILED: {exc}", file=sys.stderr)

    summary = summarize_run(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Finished in {time.time() - t0:.0f}s. Output: {out_dir}")
    print(summary["table"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
