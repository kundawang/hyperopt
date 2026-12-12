"""Standalone subprocess driver for UID59 replay acceptance tests.

Running this file in a fresh interpreter proves the replay lifecycle does not
depend on in-memory state, module caches or call order:

    python _replay_subprocess_driver.py dump-table <seed> <n>
    python _replay_subprocess_driver.py resume <table.json> <checkpoint.json>

The ``resume`` command always opens the checkpoint from disk and runs one
ReplayRunner pass with the table-adjudicated failure objective (fail once at
each designated index).  Sequential invocations therefore reproduce the
fail-at-2 -> resume -> fail-at-7 -> resume -> complete progression.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hyperopt import hp, replay  # noqa: E402


def build_space():
    """Canonical UID59 fixed conditional space (keep in sync with the test)."""
    inner = hp.choice(
        "inner",
        [
            {"lr": hp.uniform("lr", 0.0, 1.0)},
            {"wd": hp.uniform("wd", 10.0, 20.0)},
        ],
    )
    weighted = hp.pchoice(
        "weighted",
        [
            (0.0, {"dead": hp.uniform("dead", 0.0, 100.0)}),
            (0.0, {"also_dead": hp.uniform("also_dead", 0.0, 100.0)}),
            (1.0, {"alpha": hp.uniform("alpha", -1.0, 1.0)}),
        ],
    )
    mode = hp.choice(
        "mode",
        [
            {"kind": "nested", "branch": inner},
            {"kind": "zero_prob", "branch": weighted},
            {"kind": "plain", "sigma": hp.normal("sigma", 0.0, 1.0)},
        ],
    )
    return {"mode": mode, "global_x": hp.uniform("global_x", -5.0, 5.0)}


def cmd_dump_table(seed: int, n: int) -> int:
    samples = replay.replay_samples(build_space(), seed, n)
    print("TABLE_JSON=" + json.dumps([s.to_dict() for s in samples], sort_keys=True))
    return 0


def cmd_resume(table_path: str, checkpoint_path: str) -> int:
    table = replay.ReplayTable.load(table_path)
    runner = replay.ReplayRunner(
        build_space(), table=table, checkpoint_path=checkpoint_path
    )
    report = runner.run(replay.ScriptedTableObjective(table))
    print("REPORT_JSON=" + json.dumps(report.to_dict(), sort_keys=True))
    print(runner.status_text(), file=sys.stderr)
    return 0 if report.run_status in ("completed", "failed", "stopped") else 2


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[1] == "dump-table":
        return cmd_dump_table(int(argv[2]), int(argv[3]))
    if len(argv) >= 4 and argv[1] == "resume":
        return cmd_resume(argv[2], argv[3])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
