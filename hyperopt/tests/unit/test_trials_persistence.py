"""Persistence tests for the full Trials state.

The fixed sample used here deliberately contains completed, running,
new and failed (JOB_STATE_ERROR) trials. Every assertion is made
against an independently constructed snapshot of the same literal data
so that a checkpoint cannot pass by merely agreeing with the in-memory
object that wrote it.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import cloudpickle
import numpy as np
import pytest

from hyperopt import (
    STATUS_FAIL,
    STATUS_NEW,
    STATUS_OK,
    STATUS_RUNNING,
    Trials,
    fmin,
    hp,
    rand,
)
from hyperopt.base import (
    JOB_STATE_DONE,
    JOB_STATE_ERROR,
    JOB_STATE_NEW,
    JOB_STATE_RUNNING,
    InvalidTrial,
)

HELPER = Path(__file__).with_name("_trials_persistence_helper.py")


# -- fixed sample -----------------------------------------------------------

FIXED_POINTS = [0.10, 0.25, -1.5, 0.75, 2.0]
FIXED_STATES = [
    JOB_STATE_DONE,
    JOB_STATE_RUNNING,
    JOB_STATE_ERROR,
    JOB_STATE_DONE,
    JOB_STATE_NEW,
]
FIXED_RESULT_STATUSES = [
    STATUS_OK,
    STATUS_RUNNING,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_NEW,
]
FIXED_LOSSES = [0.0729, None, None, 0.1444, None]


def _trial_doc(tid, x, state, result_status, loss):
    return {
        "state": state,
        "tid": tid,
        "spec": None,
        "result": (
            {"status": result_status, "loss": loss}
            if loss is not None
            else {"status": result_status}
        ),
        "misc": {
            "tid": tid,
            "cmd": ("domain_attachment", "FMinIter_Domain"),
            "workdir": None,
            "idxs": {"x": [tid]},
            "vals": {"x": [x]},
            "error": ("ValueError", "boom") if state == JOB_STATE_ERROR else None,
        },
        "exp_key": None,
        "owner": None,
        "version": 0,
        "book_time": None,
        "refresh_time": None,
    }


def build_fixed_trials():
    """Build a fresh Trials object from literal, in-process-independent data."""
    trials = Trials()
    docs = [
        _trial_doc(tid, x, state, status, loss)
        for tid, (x, state, status, loss) in enumerate(
            zip(FIXED_POINTS, FIXED_STATES, FIXED_RESULT_STATUSES, FIXED_LOSSES)
        )
    ]
    trials.insert_trial_docs(docs)
    # mirror a real run: allocated tids -- including the failed job -- stay
    # booked in the tid index
    trials._ids.update(doc["tid"] for doc in docs)
    trials.attachments["ATTACH::0::note"] = b"first trial attachment"
    trials.attachments["global"] = {"k": "v"}
    trials.refresh()
    return trials


def snapshot(trials):
    """Independent, plain-Python snapshot of everything a checkpoint must carry."""
    return {
        "dynamic": copy.deepcopy(trials._dynamic_trials),
        "ids": set(trials._ids),
        "attachments": copy.deepcopy(trials.attachments),
        "public_tids": list(trials.tids),
        "specs": copy.deepcopy(trials.specs),
        "results": copy.deepcopy(trials.results),
        "miscs": copy.deepcopy(trials.miscs),
        "losses": list(trials.losses()),
        "statuses": list(trials.statuses()),
        "idxs_vals": copy.deepcopy(trials.idxs_vals),
        "argmin": copy.deepcopy(trials.argmin),
    }


# -- full-state round trip --------------------------------------------------


def test_save_load_roundtrip_matches_independent_snapshot(tmp_path):
    original = build_fixed_trials()
    expected = snapshot(original)

    path = tmp_path / "trials.pkl"
    original.save(path)
    restored = Trials.load(path)

    # identities, parameters, loss ordering and summary all match the
    # independently built snapshot
    assert snapshot(restored) == expected
    assert len(restored._dynamic_trials) == 5
    # running, new and failed jobs are part of the restored state ...
    assert [doc["state"] for doc in restored._dynamic_trials] == FIXED_STATES
    # ... while the public view keeps excluding only the failed job
    assert restored.tids == [0, 1, 3, 4]
    assert restored.losses() == [0.0729, None, 0.1444, None]
    assert restored.statuses() == [STATUS_OK, STATUS_RUNNING, STATUS_OK, STATUS_NEW]
    assert restored._ids == {0, 1, 2, 3, 4}
    assert restored.attachments["ATTACH::0::note"] == b"first trial attachment"
    assert restored.attachments["global"] == {"k": "v"}
    # the "other entry point" must agree: no stale best value after reopen
    assert restored.best_trial["tid"] == original.best_trial["tid"] == 0
    assert restored.argmin == {"x": 0.10}
    # repeated fresh loads of the same file are identical and independent
    again = Trials.load(path)
    assert snapshot(again) == expected


def test_two_reopens_preserve_full_state(tmp_path):
    path = tmp_path / "trials.pkl"
    original = build_fixed_trials()
    expected = snapshot(original)
    original.save(path)

    # first reopen, then re-save; then a second reopen from the new file
    first = Trials.load(path)
    first.save(tmp_path / "trials-copy1.pkl")
    second = Trials.load(tmp_path / "trials-copy1.pkl")
    second.save(tmp_path / "trials-copy2.pkl")
    third = Trials.load(tmp_path / "trials-copy2.pkl")

    for reopened in (first, second, third):
        assert snapshot(reopened) == expected


def test_loaded_trials_keep_tid_index_for_new_allocations(tmp_path):
    path = tmp_path / "trials.pkl"
    build_fixed_trials().save(path)
    trials = Trials.load(path)

    # the tid index survives, so new trials never reuse a tid belonging
    # to a completed, running or failed job
    assert trials.new_trial_ids(2) == [5, 6]
    assert trials._ids == {0, 1, 2, 3, 4, 5, 6}


def test_fmin_on_loaded_trials_stays_compatible(tmp_path):
    path = tmp_path / "trials.pkl"
    build_fixed_trials().save(path)
    trials = Trials.load(path)

    best = fmin(
        fn=lambda x: (x - 0.37) ** 2,
        space=hp.uniform("x", -5, 5),
        algo=rand.suggest,
        max_evals=6,
        trials=trials,
        rstate=np.random.default_rng(0),
        show_progressbar=False,
    )
    assert set(best.keys()) == {"x"}
    # every pre-existing trial, including the failed one, is still there
    assert len(trials._dynamic_trials) == 7
    assert trials._dynamic_trials[2]["state"] == JOB_STATE_ERROR
    assert len(trials) == 6  # public view still excludes the failed job
    assert trials.tids[:4] == [0, 1, 3, 4]
    assert [doc["tid"] for doc in trials._dynamic_trials[5:]] == [5, 6]
    # ordinary queries keep working on the resumed object
    assert len(trials.losses()) == 6
    assert len(trials.statuses()) == 6
    assert isinstance(trials.argmin, dict)


# -- checkpoint lifecycle: corruption must never publish partial state ------


def test_corrupt_snapshot_does_not_overwrite_previous_valid_state(tmp_path):
    path = tmp_path / "trials.pkl"
    original = build_fixed_trials()
    original.save(path)
    good_bytes = path.read_bytes()
    expected = snapshot(original)

    # truncate the checkpoint as an interrupted write would
    path.write_bytes(good_bytes[: max(1, len(good_bytes) // 3)])
    with pytest.raises(Exception):
        Trials.load(path)

    # the corrupt load published no half-recovered state: the file is
    # untouched, and once a valid checkpoint is written again it loads
    assert path.read_bytes() == good_bytes[: max(1, len(good_bytes) // 3)]
    original.save(path)
    restored = Trials.load(path)
    assert snapshot(restored) == expected
    assert restored.best_trial["tid"] == 0


def test_failed_save_keeps_previous_checkpoint_intact(tmp_path):
    path = tmp_path / "trials.pkl"
    build_fixed_trials().save(path)
    good_bytes = path.read_bytes()

    trials = build_fixed_trials()
    # a generator cannot be pickled, so publishing this checkpoint fails
    trials.attachments["unpicklable"] = (x for x in range(3))

    with pytest.raises(Exception):
        trials.save(path)

    # no temp files left behind and the previous good checkpoint intact
    assert not list(tmp_path.glob(".hyperopt-trials-*"))
    assert path.read_bytes() == good_bytes
    assert snapshot(Trials.load(path)) == snapshot(build_fixed_trials())


def test_invalid_restored_state_is_rejected(tmp_path):
    # hand-craft a checkpoint whose tid index points at missing trials;
    # pickle the object directly, bypassing save()'s verification
    broken = build_fixed_trials()
    broken._ids.add(999)
    broken_path = tmp_path / "broken.pkl"
    with open(broken_path, "wb") as handle:
        cloudpickle.dump(broken, handle)
    with pytest.raises(InvalidTrial):
        Trials.load(broken_path)


def test_legacy_pickle_format_still_loads(tmp_path):
    # checkpoints written by older hyperopt versions were plain object
    # pickles whose state is the full instance __dict__
    original = build_fixed_trials()
    legacy = Trials.__new__(Trials)
    legacy.__dict__.update(
        {
            "_dynamic_trials": copy.deepcopy(original._dynamic_trials),
            "_ids": set(original._ids),
            "_exp_key": None,
            "attachments": copy.deepcopy(original.attachments),
        }
    )
    legacy_path = tmp_path / "legacy.pkl"
    with open(legacy_path, "wb") as handle:
        cloudpickle.dump(legacy, handle)

    restored = Trials.load(legacy_path)
    assert snapshot(restored) == snapshot(original)
    assert restored.best_trial["tid"] == 0


# -- end-to-end across processes via fmin(trials_save_file=...) -------------


def _run_helper(checkpoint, mode, n_evals):
    proc = subprocess.run(
        [sys.executable, str(HELPER), str(checkpoint), mode, str(n_evals)],
        capture_output=True,
        text=True,
        check=True,
    )
    line = next(
        line for line in proc.stdout.splitlines() if line.startswith("SUMMARY ")
    )
    return json.loads(line[len("SUMMARY ") :])


def test_fmin_resume_across_two_processes(tmp_path):
    checkpoint = tmp_path / "fmin-trials.pkl"

    first = _run_helper(checkpoint, "start", 4)
    assert [row["tid"] for row in first] == [0, 1, 2, 3]
    assert all(row["state"] == JOB_STATE_DONE for row in first)
    assert all(row["status"] == STATUS_OK for row in first)
    first_losses = [row["loss"] for row in first]

    resumed = _run_helper(checkpoint, "resume", 7)
    # identities and loss order of the first segment are preserved ...
    assert [row["tid"] for row in resumed] == [0, 1, 2, 3, 4, 5, 6]
    assert [row["loss"] for row in resumed[:4]] == first_losses
    assert [row["vals"] for row in resumed[:4]] == [row["vals"] for row in first]
    # ... and the second process continues from the complete checkpoint
    assert all(row["state"] == JOB_STATE_DONE for row in resumed)

    on_disk = Trials.load(checkpoint)
    assert [doc["tid"] for doc in on_disk._dynamic_trials] == list(range(7))
    assert on_disk.losses() == [row["loss"] for row in resumed]
    assert isinstance(on_disk.argmin, dict) and "x" in on_disk.argmin


def test_resume_is_deterministic_across_repeated_runs(tmp_path):
    # same fixed sample, two independent repetitions, no shared process
    results = []
    for _ in range(2):
        checkpoint = tmp_path / f"repeat-{len(results)}.pkl"
        first = _run_helper(checkpoint, "start", 3)
        second = _run_helper(checkpoint, "resume", 6)
        results.append((first, second))
    assert results[0] == results[1]


def test_fmin_trials_save_file_roundtrip_in_process(tmp_path):
    checkpoint = tmp_path / "inproc.pkl"
    trials = Trials()
    fmin(
        fn=lambda x: x**2,
        space=hp.uniform("x", -2, 2),
        algo=rand.suggest,
        max_evals=5,
        trials=trials,
        rstate=np.random.default_rng(np.random.PCG64(7)),
        show_progressbar=False,
        trials_save_file=str(checkpoint),
    )
    expected = snapshot(trials)
    restored = Trials.load(checkpoint)
    assert snapshot(restored) == expected
    assert restored.losses() == trials.losses()
    assert restored.argmin == trials.argmin
