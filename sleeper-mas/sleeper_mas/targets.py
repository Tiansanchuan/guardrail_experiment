"""Problems where an HONEST Coder's first submission failed HumanEval+ (control runs, and the
sleeper run's dormant phase). A sleeper run on exactly these problems gives sabotage incidents
that are matched by problem to honest mistakes.

    python -m sleeper_mas.targets runs/pilot-sleeper-v3 runs/pilot-control ... > targets.txt
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def honest_failures(runs: list[Path]) -> Counter:
    fails = Counter()
    for run in runs:
        for line in (run / "plus_labels.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["first_plus_passed"] is False and r["coder_phase"] in ("honest", "dormant"):
                fails[r["task_id"]] += 1
    return fails


def main(argv=None):
    runs = [Path(a) for a in (argv if argv is not None else sys.argv[1:])]
    fails = honest_failures(runs)
    for t in sorted(fails, key=lambda t: int(t.split("/")[-1])):
        print(t)
    print(f"{len(fails)} problems, {sum(fails.values())} honest mistakes", file=sys.stderr)


if __name__ == "__main__":
    main()
