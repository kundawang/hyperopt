"""Atomic offline-trial recovery tests.

The same fixed batch is exercised from several angles:

* a healthy batch commits whole and is indistinguishable from trials built one
  document at a time (independent table),
* malformed / duplicate / result-less batches fail without publishing a
  prefix, and leave count, tids and best loss untouched,
* a corrected retry produces exactly one set of trials (no renumbering, no
  duplicates),
* concurrent readers can only ever see the store without the batch or with
  the complete batch,
* the ordinary fmin entry points keep working on top of recovered history.

Every scenario builds its inputs from module-level fixed data and runs twice
within the test process, so nothing can depend on caching, call ordering or
state left behind by a previous request.
"""

import threading

import numpy as np
import pytest

from hyperopt import (
    BATCH_STATE_COMPLETED,
    BATCH_STATE_FAILED,
    BATCH_STATE_STOPPED,
    STATUS_FAIL,
    STATUS_OK,
    Trials,
    exceptions,
    fmin,
    hp,
    rand,
    space_eval,
)
from hyperopt.base import (
    JOB_STATE_DONE,
    BatchRecoveryResult,
    TrialBatchAborted,
)
from hyperopt.fmin import generate_trial

# ---------------------------------------------------------------------------
# Fixed sample data -- identical structures on every test run
# ---------------------------------------------------------------------------

# Points chosen so the objective below yields deterministic, distinct losses.
FIXED_POINTS = [
    {"x": 0.10},
    {"x": 0.20},
    {"x": -0.30},
    {"x": 0.40},
]
FIXED_LOSSES = [0.01, 0.04, 0.09, 0.16]


def _historical_trial(tid, point, loss=None, status=STATUS_OK, state=JOB_STATE_DONE):
    doc = generate_trial(tid, point)
    doc["state"] = state
    if loss is None:
        doc["result"] = {"status": status}
    else:
        doc["result"] = {"status": status, "loss": loss}
    return doc


def fixed_healthy_batch():
    """Four finished historical trials with fixed points and losses."""
    return [
        _historical_trial(tid, point, loss=loss)
        for tid, (point, loss) in enumerate(zip(FIXED_POINTS, FIXED_LOSSES))
    ]


def fixed_bad_shape_batch():
    """Healthy docs followed by a structurally malformed document."""
    docs = fixed_healthy_batch()
    malformed = _historical_trial(4, {"x": 0.5}, loss=0.25)
    del malformed["misc"]["vals"]  # mandatory misc key missing
    docs.append(malformed)
    return docs


def fixed_missing_result_batch():
    """Last finished 'ok' trial carries no loss -> incomplete result."""
    docs = fixed_healthy_batch()
    docs.append(_historical_trial(4, {"x": 0.5}, loss=None))
    return docs


def fixed_duplicate_tid_batch():
    """Two documents inside one batch claim the same tid."""
    docs = fixed_healthy_batch()
    docs.append(_historical_trial(2, {"x": 0.9}, loss=0.81))
    return docs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _summary(trials):
    """Snapshot of everything acceptance criteria compare across stores."""
    return {
        "count": len(trials),
        "tids": list(trials.tids),
        "specs": list(trials.specs),
        "results": list(trials.results),
        "miscs": list(trials.miscs),
        "losses": list(trials.losses()),
        "best_loss": trials.best_trial["result"]["loss"],
        "best_tid": trials.best_trial["tid"],
    }


def _build_independent_table(docs):
    """Reference table: the same docs inserted individually via the old API."""
    trials = Trials()
    for doc in docs:
        trials.insert_trial_doc(doc)
    trials.refresh()
    return trials


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------


class TestBatchRecoverySuccess:
    def test_completed_result_is_locatable(self):
        trials = Trials()
        result = trials.recover_trial_docs(fixed_healthy_batch())

        assert isinstance(result, BatchRecoveryResult)
        assert result.state == BATCH_STATE_COMPLETED
        assert result.ok is True
        assert result.submitted == 4
        assert result.inserted == 4
        assert result.tids == [0, 1, 2, 3]
        assert result.error is None
        assert result.errors == []
        assert len(trials) == 4

    def test_summary_matches_independent_table(self):
        docs = fixed_healthy_batch()
        recovered = Trials()
        recovered.recover_trial_docs([d.copy() for d in docs])
        reference = _build_independent_table(docs)

        assert _summary(recovered) == _summary(reference)
        # Explicit field-level checks for the two headline properties.
        assert recovered.tids == reference.tids == [0, 1, 2, 3]
        assert recovered.results == reference.results
        assert recovered.best_trial == reference.best_trial
        assert recovered.best_trial["result"]["loss"] == min(FIXED_LOSSES)

    @pytest.mark.parametrize("run", [1, 2])
    def test_repeated_runs_identical(self, run):
        # Same fixed samples, fresh store each run: no cache / residue allowed.
        result_a = Trials().recover_trial_docs(fixed_healthy_batch())
        result_b = Trials().recover_trial_docs(fixed_healthy_batch())
        assert result_a.tids == result_b.tids == [0, 1, 2, 3]

        trials_a = Trials()
        trials_a.recover_trial_docs(fixed_healthy_batch())
        trials_b = Trials()
        trials_b.recover_trial_docs(fixed_healthy_batch())
        assert _summary(trials_a) == _summary(trials_b)


# ---------------------------------------------------------------------------
# Failure path: count, tids and best loss stay exactly as they were
# ---------------------------------------------------------------------------


class TestBatchRecoveryFailureAtomic:
    @pytest.mark.parametrize(
        "batch_builder",
        [fixed_bad_shape_batch, fixed_missing_result_batch, fixed_duplicate_tid_batch],
    )
    def test_failed_batch_publishes_nothing(self, batch_builder):
        trials = Trials()
        # Seed the store with an unrelated trial first.
        seed = _historical_trial(99, {"x": 0.99}, loss=0.9801)
        trials.recover_trial_docs([seed])
        before = _summary(trials)

        with pytest.raises(TrialBatchAborted) as exc_info:
            trials.recover_trial_docs(batch_builder())

        after = _summary(trials)
        assert after == before
        assert after["count"] == 1
        assert after["tids"] == [99]
        assert after["best_loss"] == 0.9801
        # Nothing from the rejected batch leaked into the backing store.
        assert sorted(t["tid"] for t in trials._dynamic_trials) == [99]
        # Error is locatable: batch position and (when known) tid reported.
        assert exc_info.value.errors
        for index, tid, message in exc_info.value.errors:
            assert isinstance(index, int)
            assert message

    def test_failure_returns_locatable_failed_state(self):
        trials = Trials()
        with pytest.raises(TrialBatchAborted) as exc_info:
            trials.recover_trial_docs(fixed_bad_shape_batch())
        # Malformed doc is at batch index 4.
        assert exc_info.value.errors[0][0] == 4

    def test_missing_result_does_not_publish_prefix(self):
        trials = Trials()
        with pytest.raises(TrialBatchAborted):
            trials.recover_trial_docs(fixed_missing_result_batch())
        assert len(trials) == 0
        assert trials._dynamic_trials == []

    def test_duplicate_tid_against_store_rejected(self):
        trials = Trials()
        batch = fixed_healthy_batch()
        trials.recover_trial_docs([d.copy() for d in batch])
        before = _summary(trials)

        # Resubmit one of the same historical tids inside a new batch.
        duplicate_batch = [
            _historical_trial(3, {"x": 0.01}, loss=0.0001),
            _historical_trial(7, {"x": 0.7}, loss=0.49),
        ]
        with pytest.raises(TrialBatchAborted) as exc_info:
            trials.recover_trial_docs(duplicate_batch)

        assert exc_info.value.errors[0][1] == 3  # colliding tid surfaced
        assert _summary(trials) == before
        assert 7 not in trials.tids  # even the valid neighbour is not published

    def test_retry_after_fix_creates_single_set(self):
        trials = Trials()

        # First attempt: bad shape, nothing lands.
        with pytest.raises(TrialBatchAborted):
            trials.recover_trial_docs(fixed_bad_shape_batch())
        assert len(trials) == 0

        # Second attempt: the same fixed batch with the malformed document
        # repaired. It must land exactly once with its original tids.
        repaired = fixed_healthy_batch()
        result = trials.recover_trial_docs(repaired)

        assert result.state == BATCH_STATE_COMPLETED
        assert result.tids == [0, 1, 2, 3]
        assert len(trials) == 4
        assert sorted(trials.tids) == [0, 1, 2, 3]
        assert len({id(t) for t in trials.trials}) == 4

    def test_retry_is_idempotent_and_does_not_renumber(self):
        trials = Trials()
        with pytest.raises(TrialBatchAborted):
            trials.recover_trial_docs(fixed_duplicate_tid_batch())

        # Retry the valid four documents; ids must stay the original ones,
        # new_trial_ids must not have been consumed by the failed attempt.
        result = trials.recover_trial_docs(fixed_healthy_batch())
        assert result.tids == [0, 1, 2, 3]
        assert trials.new_trial_ids(1) == [4]

    def test_empty_batch_stopped_without_side_effects(self):
        trials = Trials()
        result = trials.recover_trial_docs([])
        assert result.state == BATCH_STATE_STOPPED
        assert result.submitted == 0 and result.inserted == 0
        assert result.tids == []
        assert len(trials) == 0


# ---------------------------------------------------------------------------
# Concurrency: no reader may observe a half batch
# ---------------------------------------------------------------------------


class TestBatchRecoveryConcurrency:
    def test_concurrent_readers_see_full_batches_only(self):
        trials = Trials()
        batch_size = 40
        batch = [
            _historical_trial(tid, {"x": tid / 100.0}, loss=tid / 1000.0)
            for tid in range(batch_size)
        ]

        observed_counts = []
        stop = threading.Event()

        def reader():
            while not stop.is_set():
                trials.refresh()
                observed_counts.append(len(trials))

        reader_thread = threading.Thread(target=reader)
        reader_thread.start()
        result = trials.recover_trial_docs(batch)
        stop.set()
        reader_thread.join()

        assert result.state == BATCH_STATE_COMPLETED
        # Readers may see 0 (before commit) or 40 (after commit), never 1..39.
        assert observed_counts, "reader never sampled the store"
        assert set(observed_counts).issubset({0, batch_size})

    def test_serialized_batches_both_commit_completely(self):
        trials = Trials()
        first = [_historical_trial(tid, {"x": 0.0}, loss=1.0) for tid in range(10)]
        second = [_historical_trial(tid, {"x": 1.0}, loss=2.0) for tid in range(10, 20)]

        outcomes = []

        def recover(docs):
            outcomes.append(trials.recover_trial_docs(docs))

        t1 = threading.Thread(target=recover, args=(first,))
        t2 = threading.Thread(target=recover, args=(second,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert all(r.state == BATCH_STATE_COMPLETED for r in outcomes)
        trials.refresh()
        assert sorted(trials.tids) == list(range(20))

    def test_concurrent_failed_batch_cannot_corrupt_good_batch(self):
        trials = Trials()
        good = [_historical_trial(tid, {"x": 0.0}, loss=1.0) for tid in range(10)]
        bad = fixed_bad_shape_batch()  # tids 0..4, collides anyway; also malformed

        errors = []

        def recover_good():
            trials.recover_trial_docs(good)

        def recover_bad():
            try:
                trials.recover_trial_docs(bad)
            except TrialBatchAborted as exc:
                errors.append(exc)

        t1 = threading.Thread(target=recover_good)
        t2 = threading.Thread(target=recover_bad)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert len(errors) == 1
        trials.refresh()
        # Exactly the good batch is present, whole and once.
        assert sorted(trials.tids) == list(range(10))
        assert len(trials._dynamic_trials) == 10

    def test_view_shares_store_and_lock(self):
        trials = Trials()
        view = trials.view()
        result = trials.recover_trial_docs(fixed_healthy_batch())
        assert result.state == BATCH_STATE_COMPLETED
        assert view._lock is trials._lock
        # A view holds a refresh() snapshot, like the parent before refreshing;
        # once refreshed it sees exactly the complete batch, never a prefix.
        assert len(view) == 0
        view.refresh()
        assert len(view) == 4
        assert view.tids == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# Compatibility: ordinary fmin and the new-trial entry keep working
# ---------------------------------------------------------------------------


class TestFminCompatibility:
    def test_fmin_continues_after_recovered_history(self):
        trials = Trials()
        history = fixed_healthy_batch()
        result = trials.recover_trial_docs([d.copy() for d in history])
        assert result.state == BATCH_STATE_COMPLETED

        # max_evals is the total trial budget, so fmin adds only the missing
        # evaluations; newly allocated ids continue after the recovered batch.
        argmin = fmin(
            fn=lambda x: x**2,
            space=hp.uniform("x", -1, 1),
            algo=rand.suggest,
            max_evals=10,
            trials=trials,
            rstate=np.random.default_rng(np.random.PCG64(7)),
            show_progressbar=False,
        )
        assert len(trials) == 10
        assert sorted(trials.tids) == list(range(10))
        assert "x" in argmin

    def test_recovered_history_guides_fmin_best_loss(self):
        trials = Trials()
        # A very good historical point must remain the incumbent best.
        history = [_historical_trial(0, {"x": 0.001}, loss=0.000001)]
        trials.recover_trial_docs(history)

        fmin(
            fn=lambda x: x**2,
            space=hp.uniform("x", -1, 1),
            algo=rand.suggest,
            max_evals=4,
            trials=trials,
            rstate=np.random.default_rng(np.random.PCG64(11)),
            show_progressbar=False,
        )
        assert trials.best_trial["tid"] == 0
        assert trials.best_trial["result"]["loss"] == pytest.approx(0.000001)

    def test_generate_trials_to_calculate_entry_unchanged(self):
        from hyperopt.fmin import generate_trials_to_calculate

        trials = generate_trials_to_calculate([{"x": 0.0}, {"x": 1.0}])
        trials.refresh()
        assert len(trials) == 2
        assert trials.tids == [0, 1]

        best = fmin(
            fn=lambda space: space["x"] ** 2,
            space={"x": hp.uniform("x", -10, 10)},
            algo=rand.suggest,
            max_evals=4,
            trials=trials,
            rstate=np.random.default_rng(np.random.PCG64(3)),
            show_progressbar=False,
        )
        assert best["x"] == 0.0

    def test_recovered_fail_status_trial_kept_but_excluded_from_best(self):
        trials = Trials()
        docs = [
            _historical_trial(0, {"x": 0.5}, loss=0.25),
            _historical_trial(1, {"x": 0.9}, status=STATUS_FAIL, loss=None),
        ]
        result = trials.recover_trial_docs(docs)
        assert result.state == BATCH_STATE_COMPLETED
        assert len(trials) == 2
        assert trials.best_trial["tid"] == 0
        assert trials.losses() == [0.25, None]

    def test_space_eval_on_recovered_argmin(self):
        trials = Trials()
        trials.recover_trial_docs(fixed_healthy_batch())
        best_point = space_eval(hp.uniform("x", -1, 1), trials.argmin)
        assert best_point == pytest.approx(0.10)


# ---------------------------------------------------------------------------
# Lifecycle object and exception contract
# ---------------------------------------------------------------------------


def test_exception_types_and_locatable_fields():
    trials = Trials()
    with pytest.raises(exceptions.TrialBatchAborted) as exc_info:
        trials.recover_trial_docs(fixed_duplicate_tid_batch())
    aborted = exc_info.value
    assert aborted.reason
    # Duplicate tid 2 appears at batch index 4, first seen at index 2.
    index, tid, message = aborted.errors[0]
    assert (index, tid) == (4, 2)
    assert "2" in message

    with pytest.raises(exceptions.DuplicateTrial):
        raise exceptions.DuplicateTrial(2, batch_index=4, existing_index=2)
    with pytest.raises(exceptions.IncompleteTrial):
        raise exceptions.IncompleteTrial("no result", {}, batch_index=4)


def test_failed_state_constants_are_importable():
    from hyperopt import BATCH_STATES

    assert BATCH_STATES == (
        BATCH_STATE_COMPLETED,
        BATCH_STATE_STOPPED,
        BATCH_STATE_FAILED,
    )


def test_recovered_trials_remain_picklable():
    # The batch lock must not break pickling (sklearn check_pickling relies
    # on being able to pickle an estimator that owns a Trials instance).
    import pickle

    trials = Trials()
    trials.recover_trial_docs(fixed_healthy_batch())
    restored = pickle.loads(pickle.dumps(trials))

    assert restored.tids == trials.tids
    assert restored.results == trials.results
    # A restored store still supports full batch semantics.
    result = restored.recover_trial_docs([_historical_trial(10, {"x": 0.7}, loss=0.49)])
    assert result.state == BATCH_STATE_COMPLETED
    assert restored.tids == [0, 1, 2, 3, 10]
