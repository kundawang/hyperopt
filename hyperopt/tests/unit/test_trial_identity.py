"""Identity lifecycle tests for hyperopt.base.Trials.

These tests pin down the parallel trial-identity contract:

* every visible trial number (tid) corresponds to exactly one entry in the
  independent identity table and one stored document;
* tids are minted from a strictly monotonic high-water mark, so a transient
  storage failure, an error state or a cancellation never makes a number
  available for reuse;
* a retry after failure receives a fresh, non-conflicting tid and its log
  (parameters / error record) stays traceable under the failed identity;
* duplicate tids are rejected instead of silently overwriting an identity;
* the sequence is deterministic: a fixed sample rerun yields the same
  parameters, states and numbers with no reliance on caches, call ordering
  or leftovers from a previous request.
"""

import pickle
import threading

import numpy as np
import pytest

from hyperopt import STATUS_FAIL, STATUS_OK, Trials, fmin, hp, rand
from hyperopt.base import (
    JOB_STATE_CANCEL,
    JOB_STATE_DONE,
    JOB_STATE_ERROR,
    JOB_STATE_NEW,
    JOB_STATE_RUNNING,
    trials_from_docs,
)
from hyperopt.exceptions import DuplicateTrial
from hyperopt.fmin import generate_trial


def _doc(tid, state, x=None, error=None):
    doc = generate_trial(tid, {"x": tid * 10 if x is None else x})
    doc["state"] = state
    if error is not None:
        doc["misc"]["error"] = error
    if state == JOB_STATE_DONE:
        doc["result"] = {"status": STATUS_OK, "loss": float(tid)}
    elif state == JOB_STATE_ERROR:
        doc["result"] = {"status": STATUS_FAIL}
    return doc


class TestTrialIdentityLedger:
    def test_monotonic_ids_independent_of_visible_count(self):
        # Error/cancel identities stay registered, so later allocations
        # continue past their numbers instead of reusing them.
        trials = Trials()
        ids = trials.new_trial_ids(3)
        assert ids == [0, 1, 2]

        docs = [
            _doc(0, JOB_STATE_DONE),
            _doc(1, JOB_STATE_ERROR, error=("RuntimeError", "boom")),
            _doc(2, JOB_STATE_CANCEL, error=("CancelledError", "stop")),
        ]
        trials.insert_trial_docs(docs)
        trials.refresh()

        # visible view only carries valid states ...
        assert trials.tids == [0]
        # ... but the identity table remembers all three numbers
        assert trials.identity_tids == {0, 1, 2}
        # and fresh allocations never repeat 1 or 2
        assert trials.new_trial_ids(2) == [3, 4]

    def test_fixed_interleaved_sequence_matches_identity_table(self):
        # Deterministic interleaving of success / failure / cancellation /
        # duplicate-tid / recovery: every visible number must map 1:1 to the
        # independent identity table.
        trials = Trials()
        log = []

        # 1. two fresh ids, one succeeds, one fails
        t0, t1 = trials.new_trial_ids(2)
        trials.insert_trial_docs([_doc(t0, JOB_STATE_DONE)])
        trials.insert_trial_docs(
            [_doc(t1, JOB_STATE_ERROR, error=("ValueError", "bad"))]
        )
        log.append(t1)
        trials.refresh()

        # 2. a cancelled identity
        (t2,) = trials.new_trial_ids(1)
        trials.insert_trial_docs(
            [_doc(t2, JOB_STATE_CANCEL, error=("CancelledError", "timeout"))]
        )
        log.append(t2)
        trials.refresh()

        # 3. duplicate tid insertion must be rejected, not silently stored
        with pytest.raises(DuplicateTrial):
            trials.insert_trial_docs([_doc(t1, JOB_STATE_NEW, x=999)])
        with pytest.raises(DuplicateTrial):
            trials.insert_trial_doc(_doc(t2, JOB_STATE_NEW, x=999))

        # 4. retry ("recovery") gets a brand-new, non-conflicting identity
        (t3,) = trials.new_trial_ids(1)
        assert t3 not in (t0, t1, t2)
        trials.insert_trial_docs([_doc(t3, JOB_STATE_DONE)])
        trials.refresh()

        # identity table is the bijection reference
        trials.assert_identity_consistency()
        assert trials.identity_tids == {0, 1, 2, 3}
        assert sorted(t["tid"] for t in trials._all_trials) == [0, 1, 2, 3]
        # visible view: only the two successful jobs
        assert trials.tids == [0, 3]

        # failed/cancelled identities remain individually locatable with
        # their original parameters and error records
        failed = {t["tid"]: t for t in trials.failed_trials}
        cancelled = {t["tid"]: t for t in trials.cancelled_trials}
        assert set(failed) == {1}
        assert set(cancelled) == {2}
        assert failed[1]["misc"]["error"] == ("ValueError", "bad")
        assert failed[1]["misc"]["vals"]["x"] == [10]
        assert cancelled[2]["misc"]["error"] == ("CancelledError", "timeout")

        # failed/cancelled do not participate in completion statistics
        assert trials.count_by_state_unsynced(JOB_STATE_DONE) == 2
        assert trials.count_by_state_unsynced(JOB_STATE_ERROR) == 1
        assert trials.count_by_state_unsynced(JOB_STATE_CANCEL) == 1
        assert len(trials) == 2

    def test_duplicate_rejected_even_when_original_hidden(self):
        # The original bug: after refresh hides an error job, a second task
        # was handed the same number. That must now raise.
        trials = Trials()
        (tid,) = trials.new_trial_ids(1)
        trials.insert_trial_docs(
            [_doc(tid, JOB_STATE_ERROR, error=("RuntimeError", "x"))]
        )
        trials.refresh()
        assert tid not in trials.tids  # hidden from the visible view

        with pytest.raises(DuplicateTrial):
            trials.insert_trial_docs([_doc(tid, JOB_STATE_DONE)])

        # nothing was partially written
        assert len(trials._all_trials) == 1
        trials.assert_identity_consistency()

    def test_batch_insert_is_atomic_on_duplicate(self):
        trials = Trials()
        trials.insert_trial_docs([_doc(0, JOB_STATE_DONE)])
        trials.refresh()

        good = _doc(5, JOB_STATE_NEW)
        bad = _doc(0, JOB_STATE_NEW)  # collides with existing identity
        with pytest.raises(DuplicateTrial):
            trials.insert_trial_docs([good, bad])

        # neither doc from the failed batch was stored
        assert [t["tid"] for t in trials._all_trials] == [0]
        trials.assert_identity_consistency()

        # duplicate inside a single batch is rejected too
        with pytest.raises(DuplicateTrial):
            trials.insert_trial_docs([_doc(7, JOB_STATE_NEW), _doc(7, JOB_STATE_DONE)])
        assert 7 not in trials.identity_tids

    def test_transient_store_failure_never_reuses_number(self):
        # Simulate: two workers reserve numbers; worker A's store raises
        # transiently. A's number stays reserved and the retry gets a new one.
        trials = Trials()

        a_ids = trials.new_trial_ids(1)  # worker A reserves 0
        b_ids = trials.new_trial_ids(1)  # worker B reserves 1
        assert a_ids == [0]
        assert b_ids == [1]

        # worker A's storage attempt fails *before* a doc is stored
        # (nothing to roll back: the reservation is intentionally kept so
        # the number cannot be handed to anyone else)

        # worker B stores successfully; its logs bind to tid 1
        trials.insert_trial_docs([_doc(1, JOB_STATE_DONE)])
        trials.refresh()

        # worker A recovers and re-requests an id: must not get 0 again from
        # a "len-based" allocator, and must not collide with B's tid 1
        retry_ids = trials.new_trial_ids(1)
        assert retry_ids == [2]
        trials.insert_trial_docs([_doc(2, JOB_STATE_DONE)])
        trials.refresh()

        trials.assert_identity_consistency()
        assert trials.tids == [1, 2]
        assert trials.identity_tids == {0, 1, 2}
        # tid 0 remains a recognizable, never-completed identity reservation
        assert trials.count_by_state_unsynced(JOB_STATE_DONE) == 2

    def test_concurrent_id_reservation_disjoint(self):
        trials = Trials()
        all_ids = []
        barrier = threading.Barrier(8)

        def reserve():
            barrier.wait()
            all_ids.extend(trials.new_trial_ids(25))

        threads = [threading.Thread(target=reserve) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(all_ids) == 200
        assert len(set(all_ids)) == 200
        assert sorted(all_ids) == list(range(200))
        assert trials.identity_tids == set(range(200))

    def test_pickle_round_trip_preserves_identity_lifecycle(self):
        trials = Trials()
        trials.insert_trial_docs(
            [
                _doc(0, JOB_STATE_DONE),
                _doc(1, JOB_STATE_ERROR, error=("E", "e")),
                _doc(2, JOB_STATE_CANCEL, error=("C", "c")),
            ]
        )
        trials.refresh()

        restored = pickle.loads(pickle.dumps(trials))
        restored.assert_identity_consistency()
        assert restored.identity_tids == {0, 1, 2}
        # allocation continues monotonically after recovery from disk
        assert restored.new_trial_ids(2) == [3, 4]
        # failed identity still traceable after the round trip
        assert [t["tid"] for t in restored.failed_trials] == [1]

    def test_loaded_docs_advance_high_water_mark(self):
        # trials_from_docs / externally supplied docs must be adopted into
        # the identity table so new allocations cannot collide with them.
        docs = [
            _doc(0, JOB_STATE_DONE),
            _doc(1, JOB_STATE_ERROR, error=("E", "e")),
        ]
        trials = trials_from_docs(docs)
        assert trials.identity_tids == {0, 1}
        assert trials.new_trial_ids(2) == [2, 3]
        trials.assert_identity_consistency()

    def test_loaded_docs_with_duplicate_tid_rejected(self):
        docs = [_doc(0, JOB_STATE_DONE), _doc(0, JOB_STATE_ERROR)]
        with pytest.raises(DuplicateTrial):
            trials_from_docs(docs)

    def test_view_shares_identity_table(self):
        trials = Trials()
        view = trials.view(exp_key="exp-a")
        assert view.new_trial_ids(2) == [0, 1]
        # the parent must see ids minted through the view and continue the
        # same sequence rather than restarting at 0
        assert trials.identity_tids == {0, 1}
        assert trials.new_trial_ids(1) == [2]
        assert view.identity_tids == {0, 1, 2}

    def test_delete_all_resets_numbering(self):
        trials = Trials()
        trials.insert_trial_docs([_doc(0, JOB_STATE_DONE), _doc(1, JOB_STATE_ERROR)])
        trials.refresh()
        trials.delete_all()
        assert trials.identity_tids == set()
        assert trials.new_trial_ids(2) == [0, 1]

    def test_cancel_identity_is_kept_and_traceable(self):
        # new -> running -> cancel (SparkTrials timeout style): the
        # cancelled identity stays stored with its error record and its
        # number is never re-minted.
        trials = Trials()
        docs = []
        states = [JOB_STATE_DONE, JOB_STATE_RUNNING, JOB_STATE_CANCEL, JOB_STATE_NEW]
        for tid, state in enumerate(states):
            doc = _doc(tid, state)
            if state == JOB_STATE_CANCEL:
                doc["misc"]["error"] = ("CancelledError", "timeout")
            docs.append(doc)
        trials.insert_trial_docs(docs)
        trials.refresh()

        # cancelled doc is hidden from the optimization view ...
        assert 2 not in trials.tids
        # ... but remains a first-class, locatable identity
        cancelled = trials.cancelled_trials
        assert [t["tid"] for t in cancelled] == [2]
        assert cancelled[0]["misc"]["error"] == ("CancelledError", "timeout")
        assert cancelled[0]["misc"]["vals"]["x"] == [20]
        assert trials.identity_tids == {0, 1, 2, 3}
        # numbering continues past the cancelled identity
        assert trials.new_trial_ids(1) == [4]
        # cancelled identities do not count as completed
        assert trials.count_by_state_unsynced(JOB_STATE_DONE) == 1
        assert trials.count_by_state_unsynced(JOB_STATE_CANCEL) == 1


class TestFminIdentityLifecycle:
    @staticmethod
    def _run_fixed_fmin(trials, seed, max_evals=12, failing_tids=(2, 7)):
        # Deterministic objective: chosen parameter points fail at fixed
        # tids, every other trial succeeds with a traceable loss.
        calls = []

        def objective(x):
            calls.append(x)
            tid = len(calls) - 1
            if tid in failing_tids:
                raise RuntimeError("planned failure at tid %d" % tid)
            return {"loss": (x - 0.3) ** 2, "status": STATUS_OK}

        fmin(
            fn=objective,
            space=hp.uniform("x", 0, 1),
            algo=rand.suggest,
            max_evals=max_evals,
            trials=trials,
            rstate=np.random.default_rng(seed),
            catch_eval_exceptions=True,
            show_progressbar=False,
            return_argmin=False,
        )
        return calls

    def test_fmin_failed_identities_are_kept_and_not_reused(self):
        trials = Trials()
        self._run_fixed_fmin(trials, seed=20240101)

        trials.assert_identity_consistency()
        all_tids = [t["tid"] for t in trials._all_trials]
        assert all_tids == list(range(12))
        assert len(set(all_tids)) == 12

        failed = trials.failed_trials
        assert sorted(t["tid"] for t in failed) == [2, 7]
        for t in failed:
            # failed identity stays recognizable with its error attached
            assert t["state"] == JOB_STATE_ERROR
            assert "error" in t["misc"]
        # failed jobs are excluded from the visible view and completion count
        assert len(trials) == 10
        assert trials.count_by_state_unsynced(JOB_STATE_DONE) == 10
        assert trials.count_by_state_unsynced(JOB_STATE_ERROR) == 2
        # successful logs are still bound to their own tids/params
        for t in trials.trials:
            assert t["state"] == JOB_STATE_DONE
            assert t["result"]["status"] == STATUS_OK
            assert t["misc"]["tid"] == t["tid"]

    def test_fmin_rerun_same_fixed_sample_is_identical(self):
        # The same fixed sample rerun from scratch must produce exactly the
        # same tids, parameters and states twice -- no cache/order/leftover
        # dependence.
        first = Trials()
        first_calls = self._run_fixed_fmin(first, seed=424242)

        second = Trials()
        second_calls = self._run_fixed_fmin(second, seed=424242)

        assert first_calls == second_calls
        first_records = [
            (t["tid"], t["state"], t["misc"]["vals"], t["result"].get("status"))
            for t in first._all_trials
        ]
        second_records = [
            (t["tid"], t["state"], t["misc"]["vals"], t["result"].get("status"))
            for t in second._all_trials
        ]
        assert first_records == second_records
        assert [t["tid"] for t in first.failed_trials] == [
            t["tid"] for t in second.failed_trials
        ]

    def test_fmin_continuation_after_failures_keeps_monotonic_tids(self):
        # Resume an experiment on a Trials object that already contains
        # failed identities: new jobs must not reuse their numbers.
        trials = Trials()
        self._run_fixed_fmin(trials, seed=7, max_evals=6, failing_tids=(1, 4))
        assert trials.identity_tids == {0, 1, 2, 3, 4, 5}

        # exhaust() schedules from the count of visible (valid-state)
        # trials, so raise the budget to enqueue another batch; tids must
        # continue past 5 and leave the failed identities 1 and 4 untouched.
        self._run_fixed_fmin(trials, seed=7, max_evals=10, failing_tids=())
        trials.assert_identity_consistency()
        all_tids = [t["tid"] for t in trials._all_trials]
        # the six new jobs received fresh monotonic tids, never 1 or 4
        assert all_tids == list(range(12))
        assert sorted(t["tid"] for t in trials.failed_trials) == [1, 4]
        assert 1 not in trials.tids and 4 not in trials.tids
        assert len(trials.trials) == 10

    def test_fmin_statuses_are_locatable(self):
        trials = Trials()
        self._run_fixed_fmin(trials, seed=99)
        states = {t["tid"]: t["state"] for t in trials._all_trials}
        # explicit, locatable lifecycle states for every identity
        for tid, state in states.items():
            assert state in (JOB_STATE_DONE, JOB_STATE_ERROR)
        assert states[2] == JOB_STATE_ERROR
        assert states[7] == JOB_STATE_ERROR
        assert states[0] == JOB_STATE_DONE
