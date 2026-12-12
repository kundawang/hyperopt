"""Acceptance suite for replayable conditional sampling semantics (UID59).

The fixed space exercised here contains every element called out in the task:

* ``hp.choice`` (top-level ``mode``),
* a NESTED choice (``inner``) whose branches own continuous parameters,
* an ``hp.pchoice`` with two ZERO-probability branches and one live branch,
* always-on continuous parameters (``global_x`` / branch distributions).

Two gates are enforced, and both are backed by an INDEPENDENT seed table
(``replay_table_fixture.json``) produced by a separate builder process that
drove the pristine ``hyperopt.rand.suggest`` primitive -- this module never
generates its own oracle from ``hyperopt.replay``.

Gate 1 -- functional correctness / compatibility:
    every task's label table and resolved config equals the independent
    table item by item, repeatedly and across fresh processes / hash seeds /
    dict insertion orders; plain ``hp.uniform`` agrees with direct numpy
    draws and with ``pyll.sample``.

Gate 2 -- state lifecycle:
    failure positions come from the table (indices 2 and 7). A failed task
    does not move the immutable seed table; recovery in a NEW process skips
    completed tasks, retries the failed index with the identical sample, and
    continues from the deterministic checkpoint until every task is in a
    locatable terminal state (completed / stopped / failed).
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hyperopt import (
    STATUS_OK,
    ReplayRunner,
    ReplayTable,
    ScriptedTableObjective,
    SpaceMismatchError,
    Trials,
    derive_task_seeds,
    fmin,
    hp,
    rand,
    replay,
)
from hyperopt.fmin import load_checkpoint
from hyperopt.pyll.stochastic import sample as pyll_sample

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = Path(__file__).with_name("replay_table_fixture.json")
SEED = 590059
N_TASKS = 10
FAIL_AT = [2, 7]


# ---------------------------------------------------------------------------
# Fixed space -- textually identical to the independent table builder
# ---------------------------------------------------------------------------


def fixed_replay_space():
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


def space_with_reordered_top_keys():
    """Same logical space but top-level dict keys inserted in reverse order."""
    space = fixed_replay_space()
    return {"global_x": space["global_x"], "mode": space["mode"]}


@pytest.fixture(scope="module")
def table():
    return ReplayTable.load(FIXTURE_PATH)


# ---------------------------------------------------------------------------
# Oracle / fixture integrity
# ---------------------------------------------------------------------------


def test_fixture_table_covers_required_space_elements(table):
    assert table.seed == SEED
    assert table.n_tasks == N_TASKS
    assert set(table.fail_at) == {2, 7}
    rows = table.tasks

    # choice + nested choice both actually occur across the fixed sequence.
    mode_indices = [r["vals"].get("mode") for r in rows]
    assert set(mode_indices) == {0, 1, 2}  # all three top branches sampled
    nested = [r for r in rows if r["vals"].get("mode") == 0]
    assert any(r["vals"].get("inner") == 0 and "lr" in r["vals"] for r in nested)
    assert any(r["vals"].get("inner") == 1 and "wd" in r["vals"] for r in nested)

    # The zero-probability branches are never selected; the live pchoice arm
    # (categorical index 2 -> alpha) is reached at least once.
    zero_arm = [r for r in rows if r["vals"].get("mode") == 1]
    assert zero_arm
    for r in zero_arm:
        assert r["vals"].get("weighted") == 2
        assert r["vals"].get("alpha") is not None
        assert r["vals"].get("dead") is None
        assert r["vals"].get("also_dead") is None

    # Every task has the always-on continuous parameter.
    assert all(isinstance(r["vals"].get("global_x"), float) for r in rows)

    # Failure positions are exactly the table-adjudicated ones.
    assert [i for i, r in enumerate(rows) if r["failure"]] == FAIL_AT


def test_derive_task_seeds_matches_outer_stream_convention():
    seeds = derive_task_seeds(SEED, N_TASKS)
    outer = np.random.default_rng(SEED)
    expected = [int(outer.integers(2**31 - 1)) for _ in range(N_TASKS)]
    assert seeds == expected
    # Pure function: repeated calls and unrelated RNG use do not change it.
    _ = np.random.default_rng(999).uniform(0, 1, size=10**6)
    assert derive_task_seeds(SEED, N_TASKS) == expected


# ---------------------------------------------------------------------------
# Gate 1: item-by-item agreement with the independent table
# ---------------------------------------------------------------------------


def test_gate1_replay_samples_match_independent_table_exactly(table):
    samples = replay.replay_samples(fixed_replay_space(), table.seed, table.n_tasks)
    assert len(samples) == N_TASKS
    for sample, row in zip(samples, table.tasks):
        assert sample.index == row["index"]
        assert sample.rng_seed == row["rng_seed"]
        # Exact item-by-item equality of the canonical label assignment.
        assert sample.vals == row["vals"], (
            f"task {sample.index} vals mismatch:\n"
            f"  got {sample.vals}\n  exp {row['vals']}"
        )
        # Resolved nested configuration matches too.
        assert sample.config == row["config"], f"task {sample.index} config mismatch"


def test_gate1_repeated_runs_and_key_order_are_identical(table):
    first = replay.replay_samples(fixed_replay_space(), SEED, N_TASKS)
    second = replay.replay_samples(fixed_replay_space(), SEED, N_TASKS)
    reordered = replay.replay_samples(space_with_reordered_top_keys(), SEED, N_TASKS)

    def signature(samples):
        return json.dumps(
            [s.to_dict() for s in samples], sort_keys=True, ensure_ascii=False
        )

    assert signature(first) == signature(second)
    assert signature(first) == signature(reordered)

    # The runner path (which compares against the table) agrees as well.
    runner = ReplayRunner(fixed_replay_space(), table=table, strict_table=True)
    report = runner.run(lambda config, ctx: {"status": STATUS_OK, "index": ctx.index})
    assert report.run_status == "completed"
    assert all(t["status"] == "completed" for t in report.tasks)


def test_gate1_plain_uniform_matches_direct_numpy_and_pyll_sample():
    # Ordinary continuous sampling must keep the established direct semantics.
    low, high, seed = -2.0, 3.0, 12345
    space = hp.uniform("x", low, high)
    seeds = derive_task_seeds(seed, 6)
    for i, sd in enumerate(seeds):
        # Stock vectorized single-task path draws size=1 ...
        expected_vec = float(np.random.default_rng(sd).uniform(low, high, size=1)[0])
        sample = replay.sample_task(space, i, sd)
        assert sample.vals["x"] == expected_vec

        # ... while the direct pyll.sample entry uses the scalar draw shape.
        direct = pyll_sample(space, rng=np.random.default_rng(sd))
        expected_scalar = float(np.random.default_rng(sd).uniform(low, high))
        assert float(direct) == expected_scalar
        assert expected_vec == expected_scalar  # PCG64 scalar/size-1 agree here


def test_gate1_choice_seeding_keeps_legacy_sequence():
    # Pinned legacy behavior of hyperopt.rand.suggest (see test_rand).
    domain = replay.Domain(
        lambda _c: None,
        {
            "loss": hp.choice("flip", [0.0, 1.0]),
            "status": STATUS_OK,
        },
    )
    docs = rand.suggest(list(range(10)), domain, Trials(), seed=np.random.PCG64(123))
    vals = [d["misc"]["vals"]["flip"][0] for d in docs]
    assert vals == [0, 1, 1, 0, 1, 0, 0, 0, 0, 0]


DRIVER_PATH = Path(__file__).with_name("_replay_subprocess_driver.py")


def _run_driver(*args, hashseed=None):
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    if hashseed is not None:
        env["PYTHONHASHSEED"] = hashseed
    proc = subprocess.run(
        [sys.executable, str(DRIVER_PATH), *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        timeout=240,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    return proc.stdout


def test_gate1_cross_process_hashseed_runs_are_identical(table):
    outputs = {}
    for hashseed in ("0", "1", "random"):
        out = _run_driver("dump-table", SEED, N_TASKS, hashseed=hashseed)
        line = next(l for l in out.splitlines() if l.startswith("TABLE_JSON="))
        outputs[hashseed] = json.loads(line[len("TABLE_JSON=") :])
    assert outputs["0"] == outputs["1"] == outputs["random"]
    # And the cross-process table matches the committed independent fixture.
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for got, row in zip(outputs["0"], fixture["tasks"]):
        assert got["vals"] == row["vals"]
        assert got["config"] == row["config"]


# ---------------------------------------------------------------------------
# Gate 2: failure lifecycle + checkpoint recovery
# ---------------------------------------------------------------------------


class CountingObjective:
    """Objective recording every call and failing at table positions once."""

    def __init__(self, table, counter):
        self.table = table
        self.counter = counter

    def __call__(self, config, ctx):
        self.counter["calls"].append(ctx.index)
        spec = self.table.fail_at.get(ctx.index)
        if spec is not None and ctx.attempts == 1:
            raise replay.TableAdjudicatedFailure(
                spec.get("message", f"failure at {ctx.index}")
            )
        return {"status": STATUS_OK, "index": ctx.index, "loss": float(ctx.index)}


def _run_stage_in_process(space, table, ckpt_path, objective=None):
    runner = ReplayRunner(space, table=table, checkpoint_path=str(ckpt_path))
    report = runner.run(objective or ScriptedTableObjective(table))
    return runner, report


def test_gate2_failure_resume_retry_and_completion_lifecycle(table, tmp_path):
    ckpt = tmp_path / "replay-checkpoint.json"
    space = fixed_replay_space()
    counter = {"calls": []}
    objective = CountingObjective(table, counter)

    # ---- Stage 1: first table-designated failure (index 2) stops the run ----
    runner1, rep1 = _run_stage_in_process(space, table, ckpt, objective)
    assert rep1.run_status == "failed"
    assert rep1.next_index == FAIL_AT[0]
    r1 = runner1.task_records()
    assert r1[2]["status"] == "failed"
    assert r1[2]["attempts"] == 1
    assert r1[2]["error"]["type"] == "TableAdjudicatedFailure"
    assert "task 2" in r1[2]["error"]["message"]
    assert [t["index"] for t in rep1.tasks if t["status"] == "completed"] == [0, 1]
    # The failed task's fully determined sample is durably recorded (no
    # half-sample ambiguity) and already matches the table.
    assert r1[2]["sample"]["vals"] == table.expected_vals(2)

    # Checkpoint on disk is the locatable state of record.
    disk = json.loads(ckpt.read_text(encoding="utf-8"))
    assert disk["format"] == replay.REPLAY_CHECKPOINT_FORMAT
    assert disk["run_status"] == "failed"
    assert disk["next_index"] == 2
    assert disk["task_seeds"] == derive_task_seeds(SEED, N_TASKS)

    # ---- Stage 2: fresh runner object from disk; retry 2, fail at 7 --------
    runner2, rep2 = _run_stage_in_process(space, table, ckpt, objective)
    assert rep2.run_status == "failed"
    assert rep2.next_index == FAIL_AT[1]
    r2 = runner2.task_records()
    # Task 2 was retried with the SAME deterministic sample and now passes.
    assert r2[2]["status"] == "completed"
    assert r2[2]["attempts"] == 2
    assert r2[2]["sample"]["vals"] == table.expected_vals(2)
    assert r2[2]["sample"]["vals"] == r1[2]["sample"]["vals"]
    # Tasks 3..6 ran; task 7 hits its table-designated first-attempt failure.
    assert [i for i, t in enumerate(r2) if t["status"] == "completed"] == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert r2[7]["status"] == "failed" and r2[7]["attempts"] == 1
    assert r2[7]["error"]["type"] == "TableAdjudicatedFailure"
    # The objective was invoked exactly once per first attempt plus one retry
    # for task 2; no completed task was re-run.
    assert counter["calls"] == [0, 1, 2, 2, 3, 4, 5, 6, 7]

    # ---- Stage 3: recovery retries 7 and runs 8,9 to completion -----------
    runner3, rep3 = _run_stage_in_process(space, table, ckpt, objective)
    assert rep3.run_status == "completed"
    assert rep3.next_index == N_TASKS
    r3 = runner3.task_records()
    assert all(t["status"] == "completed" for t in r3)
    assert r3[7]["attempts"] == 2
    assert r3[7]["sample"]["vals"] == table.expected_vals(7)
    # Every committed sample matches the independent table item by item.
    for i, rec in enumerate(r3):
        assert rec["sample"]["vals"] == table.expected_vals(i), i
        assert rec["sample"]["config"] == table.tasks[i]["config"], i
    assert counter["calls"] == [0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 8, 9]

    # ---- Stage 4: another run is a no-op: no objective calls ---------------
    calls_before = len(counter["calls"])
    runner4, rep4 = _run_stage_in_process(space, table, ckpt, objective)
    assert rep4.run_status == "completed"
    assert len(counter["calls"]) == calls_before
    assert all(
        t["attempts"] == (2 if i in FAIL_AT else 1)
        for i, t in enumerate(runner4.task_records())
    )

    # Human-readable status is locatable per index.
    text = runner4.status_text()
    assert "status=completed" in text and "[ 2] completed attempts=2" in text


def test_gate2_failures_isolated_when_continue_policy(table, tmp_path):
    """stop_on_failure=False: both table positions fail once but the sequence
    of samples is unaffected because each task owns its table seed."""
    ckpt = tmp_path / "isolated.json"
    space = fixed_replay_space()
    runner = ReplayRunner(
        space, table=table, checkpoint_path=str(ckpt), stop_on_failure=False
    )
    report = runner.run(ScriptedTableObjective(table))
    # Scripted objective fails only on attempt 1; with continue policy the
    # failed tasks remain FAILED (no automatic retry within one run).
    assert report.run_status == "failed"
    recs = runner.task_records()
    assert recs[2]["status"] == "failed" and recs[7]["status"] == "failed"
    completed = [i for i, t in enumerate(recs) if t["status"] == "completed"]
    assert completed == [0, 1, 3, 4, 5, 6, 8, 9]
    for i in range(N_TASKS):
        if recs[i].get("sample"):
            assert recs[i]["sample"]["vals"] == table.expected_vals(i)


def test_gate2_stop_status_boundary_and_resume(table, tmp_path):
    ckpt = tmp_path / "stopped.json"
    space = fixed_replay_space()

    def stop_after_two_done(report):
        return report["counts"]["completed"] >= 2

    runner = ReplayRunner(
        space, table=table, checkpoint_path=str(ckpt), stop_fn=stop_after_two_done
    )
    report = runner.run(lambda config, ctx: {"status": STATUS_OK, "index": ctx.index})
    assert report.run_status == "stopped"
    assert report.next_index == 2
    assert report.tasks[0]["status"] == "completed"
    assert report.tasks[1]["status"] == "completed"
    assert report.tasks[2]["status"] in ("pending", "stopped")
    disk = json.loads(ckpt.read_text(encoding="utf-8"))
    assert disk["run_status"] == "stopped"

    # Resume without the stop predicate: the boundary task and the rest finish.
    runner2 = ReplayRunner(space, table=table, checkpoint_path=str(ckpt))
    rep2 = runner2.run(lambda config, ctx: {"status": STATUS_OK, "index": ctx.index})
    assert rep2.run_status == "completed"
    assert all(t["status"] == "completed" for t in runner2.task_records())
    for i, rec in enumerate(runner2.task_records()):
        assert rec["sample"]["vals"] == table.expected_vals(i)


def test_gate2_checkpoint_rejects_space_or_seed_mismatch(table, tmp_path):
    ckpt = tmp_path / "mismatch.json"
    space = fixed_replay_space()
    runner = ReplayRunner(space, table=table, checkpoint_path=str(ckpt))
    runner.run(ScriptedTableObjective(table, fail_once=False))

    other_space = {"x": hp.uniform("x", 0, 1)}
    with pytest.raises(SpaceMismatchError):
        ReplayRunner(other_space, seed=SEED, n_tasks=N_TASKS, checkpoint_path=str(ckpt))
    with pytest.raises(SpaceMismatchError):
        ReplayRunner(space, seed=SEED + 1, n_tasks=N_TASKS, checkpoint_path=str(ckpt))


def test_gate2_table_mismatch_is_a_locatable_failure(tmp_path):
    """A tampered oracle must be detected and recorded as a failed task."""
    bad = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    bad["tasks"][0]["vals"]["global_x"] = 999.0
    bad_path = tmp_path / "bad-table.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    bad_table = ReplayTable.load(bad_path)
    ckpt = tmp_path / "bad-ckpt.json"
    runner = ReplayRunner(
        fixed_replay_space(), table=bad_table, checkpoint_path=str(ckpt)
    )
    report = runner.run(ScriptedTableObjective(bad_table, fail_once=False))
    assert report.run_status == "failed"
    rec0 = runner.task_records()[0]
    assert rec0["status"] == "failed"
    assert rec0["error"]["type"] == "SampleTableMismatch"
    assert "global_x" in rec0["error"]["message"]
    # The mismatch is durable in the checkpoint and reloadable.
    disk = json.loads(ckpt.read_text(encoding="utf-8"))
    assert disk["tasks"][0]["status"] == "failed"
    assert disk["tasks"][0]["error"]["type"] == "SampleTableMismatch"


def test_gate2_checkpoint_writes_are_atomic(table, tmp_path):
    path = tmp_path / "atomic.json"
    doc = {"format": replay.REPLAY_CHECKPOINT_FORMAT, "tasks": [], "seed": 1}
    replay.write_replay_checkpoint(path, doc)
    replay.write_replay_checkpoint(path, {**doc, "seed": 2})
    assert json.loads(path.read_text(encoding="utf-8"))["seed"] == 2
    leftovers = [
        p.name for p in tmp_path.iterdir() if p.name.startswith(".replay-checkpoint-")
    ]
    assert leftovers == []
    assert replay.load_replay_checkpoint(path)["seed"] == 2


# ---------------------------------------------------------------------------
# Gate 2 through the stock fmin checkpoint entry (rstate continuity)
# ---------------------------------------------------------------------------


def test_fmin_checkpoint_restores_rstate_and_matches_uninterrupted_rand(tmp_path):
    space = hp.uniform("x", -5.0, 5.0)
    seed = 20261212
    ckpt = tmp_path / "fmin-ckpt.pkl"

    # Independent uninterrupted reference: 6 tasks with one seeded stream.
    ref = Trials()
    fmin(
        fn=lambda x: (x - 3.0) ** 2,
        space=space,
        algo=rand.suggest,
        max_evals=6,
        trials=ref,
        rstate=np.random.default_rng(seed),
        return_argmin=False,
        show_progressbar=False,
        verbose=False,
    )
    ref_vals = [t["misc"]["vals"]["x"][0] for t in ref._dynamic_trials]

    # Split run A: first 3 tasks, checkpoint carries trials + rstate.
    run_a = Trials()
    fmin(
        fn=lambda x: (x - 3.0) ** 2,
        space=space,
        algo=rand.suggest,
        max_evals=3,
        trials=run_a,
        rstate=np.random.default_rng(seed),
        return_argmin=False,
        show_progressbar=False,
        verbose=False,
        trials_save_file=str(ckpt),
    )
    assert ckpt.exists()
    saved_trials, saved_rstate = load_checkpoint(str(ckpt))
    assert saved_rstate is not None
    assert len(saved_trials) == 3

    # Resume through the public entry with trials=None and NO explicit rstate:
    # both history and the random stream come from the checkpoint.
    fmin(
        fn=lambda x: (x - 3.0) ** 2,
        space=space,
        algo=rand.suggest,
        max_evals=6,
        trials=None,
        return_argmin=False,
        show_progressbar=False,
        verbose=False,
        trials_save_file=str(ckpt),
    )
    resumed, resumed_rstate = load_checkpoint(str(ckpt))
    assert resumed_rstate is not None
    resumed_vals = [t["misc"]["vals"]["x"][0] for t in resumed._dynamic_trials]
    assert resumed.tids == ref.tids
    assert resumed_vals == ref_vals


def test_fmin_legacy_bare_trials_checkpoint_remains_loadable(tmp_path):
    path = tmp_path / "legacy.pkl"
    legacy = Trials()
    with open(path, "wb") as f:
        pickle.dump(legacy, f)
    trials, rstate = load_checkpoint(str(path))
    assert isinstance(trials, Trials)
    assert rstate is None


def test_fmin_explicit_rstate_overrides_checkpoint_rstate(tmp_path):
    """An explicit rstate must drive new samples even when a checkpoint exists."""
    space = hp.uniform("x", 0.0, 1.0)
    ckpt = tmp_path / "override.pkl"

    # Build a checkpoint holding 2 trials and a seed-1 stream.
    seed_trials = Trials()
    fmin(
        fn=lambda x: x,
        space=space,
        algo=rand.suggest,
        max_evals=2,
        trials=seed_trials,
        rstate=np.random.default_rng(1),
        return_argmin=False,
        show_progressbar=False,
        verbose=False,
        trials_save_file=str(ckpt),
    )
    assert len(seed_trials) == 2

    # Resume with an explicit seed-777 generator and ask for 4 total evals:
    # the two NEW tids (2, 3) must follow the explicit stream's seed table.
    fmin(
        fn=lambda x: x,
        space=space,
        algo=rand.suggest,
        max_evals=4,
        trials=None,
        rstate=np.random.default_rng(777),
        return_argmin=False,
        show_progressbar=False,
        verbose=False,
        trials_save_file=str(ckpt),
    )
    resumed, _ = load_checkpoint(str(ckpt))
    assert resumed.tids == [0, 1, 2, 3]

    new_seeds = derive_task_seeds(777, 2)  # exactly two outer integer draws
    expected_new = [
        replay.sample_task(space, 2 + j, new_seeds[j]).vals["x"] for j in range(2)
    ]
    got_new = [t["misc"]["vals"]["x"][0] for t in resumed._dynamic_trials[2:]]
    assert got_new == expected_new


# ---------------------------------------------------------------------------
# Fresh-process resume: no in-memory residue / cache / call-order dependence
# ---------------------------------------------------------------------------


def test_gate2_resume_across_fresh_subprocesses(table, tmp_path):
    """Three sequential fresh interpreters share only the JSON checkpoint."""
    ckpt = tmp_path / "proc-checkpoint.json"
    stages = [
        ("stage1", "failed", 2),
        ("stage2", "failed", 7),
        ("stage3", "completed", N_TASKS),
    ]
    for stage, expected_status, expected_next in stages:
        out = _run_driver("resume", FIXTURE_PATH, ckpt)
        line = next(l for l in out.splitlines() if l.startswith("REPORT_JSON="))
        report = json.loads(line[len("REPORT_JSON=") :])
        assert report["run_status"] == expected_status, (stage, report["run_status"])
        assert report["next_index"] == expected_next, stage

    final = json.loads(ckpt.read_text(encoding="utf-8"))
    assert final["run_status"] == "completed"
    table_data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for rec, row in zip(final["tasks"], table_data["tasks"]):
        assert rec["status"] == "completed"
        assert rec["sample"]["vals"] == row["vals"]
    assert final["tasks"][2]["attempts"] == 2
    assert final["tasks"][7]["attempts"] == 2
