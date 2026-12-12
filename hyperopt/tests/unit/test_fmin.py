import pickle
import tempfile
import time
import unittest
from timeit import default_timer as timer

import numpy as np
import pytest

from hyperopt import (
    STATUS_FAIL,
    STATUS_OK,
    Trials,
    exceptions,
    fmin,
    hp,
    rand,
    space_eval,
    tpe,
)
from hyperopt.base import (
    JOB_STATE_DONE,
    JOB_STATE_ERROR,
    JOB_STATE_RUNNING,
)
from hyperopt.early_stop import no_progress_loss
from hyperopt.fmin import generate_trials_to_calculate, load_checkpoint, save_checkpoint


def test_quadratic1_rand():
    trials = Trials()

    argmin = fmin(
        fn=lambda x: (x - 3) ** 2,
        space=hp.uniform("x", -5, 5),
        algo=rand.suggest,
        max_evals=500,
        trials=trials,
        rstate=np.random.default_rng(np.random.PCG64(123)),
    )

    assert len(trials) == 500
    assert abs(argmin["x"] - 3.0) < 0.25


def test_quadratic1_tpe(trials=Trials()):
    argmin = fmin(
        fn=lambda x: (x - 3) ** 2,
        space=hp.uniform("x", -5, 5),
        algo=tpe.suggest,
        max_evals=50,
        trials=trials,
        rstate=np.random.default_rng(np.random.PCG64(123)),
    )

    assert len(trials) == 50, len(trials)
    assert abs(argmin["x"] - 3.0) < 0.25, argmin


def test_quadratic1_anneal():
    trials = Trials()
    import hyperopt.anneal

    N = 30

    def fn(x):
        return (x - 3) ** 2

    argmin = fmin(
        fn=fn,
        space=hp.uniform("x", -5, 5),
        algo=hyperopt.anneal.suggest,
        max_evals=N,
        trials=trials,
        rstate=np.random.default_rng(np.random.PCG64(123)),
    )

    print(argmin)

    assert len(trials) == N
    assert abs(argmin["x"] - 3.0) < 0.25


def test_duplicate_label_is_error():
    trials = Trials()

    def fn(xy):
        x, y = xy
        return x**2 + y**2

    with pytest.raises(exceptions.DuplicateLabel):
        fmin(
            fn=fn,
            space=[hp.uniform("x", -5, 5), hp.uniform("x", -5, 5)],
            algo=rand.suggest,
            max_evals=500,
            trials=trials,
            rstate=np.random.default_rng(0),
        )


def test_space_eval():
    space = hp.choice(
        "a",
        [
            ("case 1", 1 + hp.lognormal("c1", 0, 1)),
            ("case 2", hp.uniform("c2", -10, 10)),
        ],
    )

    assert space_eval(space, {"a": 0, "c1": 1.0}) == ("case 1", 2.0)
    assert space_eval(space, {"a": 1, "c2": 3.5}) == ("case 2", 3.5)


def test_set_fmin_rstate():
    def lossfn(x):
        return (x - 3) ** 2

    trials_seed0 = Trials()
    argmin_seed0 = fmin(
        fn=lossfn,
        space=hp.uniform("x", -5, 5),
        algo=rand.suggest,
        max_evals=1,
        trials=trials_seed0,
        rstate=np.random.default_rng(0),
    )
    assert len(trials_seed0) == 1
    trials_seed1 = Trials()
    argmin_seed1 = fmin(
        fn=lossfn,
        space=hp.uniform("x", -5, 5),
        algo=rand.suggest,
        max_evals=1,
        trials=trials_seed1,
        rstate=np.random.default_rng(1),
    )
    assert len(trials_seed1) == 1
    assert argmin_seed0 != argmin_seed1


def test_fmin_return_argmin():
    def fn(x):
        return x

    space = hp.choice("x", [100, 5, 10])
    # With return_argmin=False it should return the
    # best parameter values
    best_parameter = fmin(
        fn=fn,
        space=space,
        max_evals=10,
        algo=rand.suggest,
        return_argmin=False,
        rstate=np.random.default_rng(0),
    )
    assert best_parameter == 5

    # With return_argmin=True it should return the
    # optimal point in the sample space
    best_args = fmin(
        fn=fn,
        space=space,
        max_evals=10,
        algo=rand.suggest,
        return_argmin=True,
        rstate=np.random.default_rng(0),
    )
    assert best_args["x"] == 1


class TestFmin(unittest.TestCase):
    class SomeError(Exception):
        # XXX also test domain.exceptions mechanism that actually catches this
        pass

    def eval_fn(self, space):
        raise TestFmin.SomeError()

    def setUp(self):
        self.trials = Trials()

    def test_catch_eval_exceptions_True(self):
        # -- should go to max_evals, catching all exceptions, so all jobs
        #    should have JOB_STATE_ERROR
        fmin(
            self.eval_fn,
            space=hp.uniform("x", 0, 1),
            algo=rand.suggest,
            trials=self.trials,
            max_evals=2,
            catch_eval_exceptions=True,
            return_argmin=False,
        )
        trials = self.trials
        assert len(trials) == 0
        assert len(trials._dynamic_trials) == 2
        assert trials._dynamic_trials[0]["state"] == JOB_STATE_ERROR
        assert trials._dynamic_trials[0]["misc"]["error"] != None
        assert trials._dynamic_trials[1]["state"] == JOB_STATE_ERROR
        assert trials._dynamic_trials[1]["misc"]["error"] != None

    def test_catch_eval_exceptions_False(self):
        with self.assertRaises(TestFmin.SomeError):
            fmin(
                self.eval_fn,
                space=hp.uniform("x", 0, 1),
                algo=rand.suggest,
                trials=self.trials,
                max_evals=2,
                catch_eval_exceptions=False,
            )
        print(len(self.trials))
        assert len(self.trials) == 0
        assert len(self.trials._dynamic_trials) == 1


def test_status_fail_tpe():
    trials = Trials()

    argmin = fmin(
        fn=lambda x: (
            {"loss": (x - 3) ** 2, "status": STATUS_OK}
            if (x < 0)
            else {"status": STATUS_FAIL}
        ),
        space=hp.uniform("x", -5, 5),
        algo=tpe.suggest,
        max_evals=50,
        trials=trials,
    )

    assert len(trials) == 50, len(trials)
    assert argmin["x"] < 0, argmin
    assert "loss" in trials.best_trial["result"], "loss" in trials.best_trial["result"]
    assert trials.best_trial["result"]["loss"] >= 9, trials.best_trial["result"]["loss"]


class TestGenerateTrialsToCalculate(unittest.TestCase):
    def test_generate_trials_to_calculate(self):
        points = [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]
        best = fmin(
            fn=lambda space: space["x"] ** 2 + space["y"] ** 2,
            space={"x": hp.uniform("x", -10, 10), "y": hp.uniform("y", -10, 10)},
            algo=tpe.suggest,
            max_evals=10,
            points_to_evaluate=points,
        )
        assert best["x"] == 0.0
        assert best["y"] == 0.0


def test_timeout():
    def fn(x):
        return [time.sleep(1), x][1]

    space = hp.choice("x", range(20))

    start_time_1 = timer()
    fmin(
        fn=fn,
        space=space,
        max_evals=10,
        timeout=1,
        algo=rand.suggest,
        return_argmin=False,
        rstate=np.random.default_rng(0),
    )
    end_time_1 = timer()
    assert (end_time_1 - start_time_1) < 2
    assert (end_time_1 - start_time_1) > 0.9

    start_time_5 = timer()
    fmin(
        fn=fn,
        space=space,
        max_evals=10,
        timeout=5,
        algo=rand.suggest,
        return_argmin=False,
        rstate=np.random.default_rng(0),
    )
    end_time_5 = timer()
    assert (end_time_5 - start_time_5) < 6
    assert (end_time_5 - start_time_5) > 4.9


def test_invalid_timeout():
    def fn(x):
        return [time.sleep(1), x][1]

    space = hp.choice("x", range(20))

    for wrong_timeout in [-1, True]:
        expected_message = f"The timeout argument should be None or a positive value. Given value: {wrong_timeout}"
        try:
            fmin(
                fn=fn,
                space=space,
                max_evals=10,
                timeout=wrong_timeout,
                algo=rand.suggest,
                return_argmin=False,
                rstate=np.random.default_rng(0),
            )
        except Exception as e:
            assert str(e) == expected_message


def test_loss_threshold():
    loss_threshold = 0.001
    hypopt_trials = Trials()
    fmin(
        fn=lambda x: x**2,
        space=hp.uniform("x", -10, 10),
        loss_threshold=loss_threshold,
        algo=rand.suggest,
        trials=hypopt_trials,
        rstate=np.random.default_rng(0),
    )
    best_loss = hypopt_trials.best_trial["result"]["loss"]
    assert best_loss <= loss_threshold
    assert len(hypopt_trials) > 0


def test_invalid_loss_threshold():
    def fn(x):
        return [time.sleep(1), x][1]

    space = hp.choice("x", range(20))

    for wrong_loss_threshold in ["a", True]:
        expected_message = (
            "The loss_threshold argument should be None "
            f"or a numeric value. Given value: {wrong_loss_threshold}"
        )
        try:
            fmin(
                fn=fn,
                space=space,
                max_evals=10,
                loss_threshold=wrong_loss_threshold,
                algo=rand.suggest,
                return_argmin=False,
                rstate=np.random.default_rng(0),
            )
        except Exception as e:
            assert str(e) == expected_message


def test_early_stop():
    trials = Trials()

    # basic stop after 100 trials
    def stop(trial, count=0):
        return count + 1 >= 100, [count + 1]

    fmin(
        fn=lambda x: x,
        space=hp.uniform("x", -5, 5),
        algo=rand.suggest,
        max_evals=500,
        trials=trials,
        early_stop_fn=stop,
    )

    assert len(trials) == 100


def test_early_stop_no_progress_loss():
    trials = generate_trials_to_calculate([{"x": -100}])
    fmin(
        fn=lambda x: x,
        space=hp.uniform("x", -5, 5),
        algo=rand.suggest,
        max_evals=500,
        trials=trials,
        early_stop_fn=no_progress_loss(10),
    )

    assert len(trials) == 10


def test_annotated_params_space():
    def objective(x: hp.uniform("x", -10, 10), y: hp.uniform("y", -10, 10)):
        return (x * y) ** 2

    trials = Trials()
    fmin(objective, space="annotated", algo=tpe.suggest, max_evals=10, trials=trials)

    assert len(trials) == 10


def test_invalid_annotated_params_space():
    def objective(x: hp.uniform("x", -10, 10), y: float):
        return (x * y) ** 2

    with pytest.raises(exceptions.InvalidAnnotatedParameter):
        fmin(objective, space="annotated", algo=tpe.suggest, max_evals=10)


# ---------------------------------------------------------------------------
# Resumable search checkpoints
#
# A hard cancellation (KeyboardInterrupt / SIGTERM / process kill) can land
# while serial_evaluate has already flipped a trial to RUNNING but before any
# result was submitted. Resuming fmin must then:
#   * re-queue that interrupted trial exactly once (no replay, no skip),
#   * keep tids and the sampled configuration order identical to an
#     uninterrupted run with the same seed,
#   * persist a definitive terminal state for failures,
#   * stay compatible with normal completion, max_evals and early stopping.
# ---------------------------------------------------------------------------


SEED = 1234
MAX_EVALS = 6
SPACE = hp.uniform("x", -5, 5)


def _quadratic(x):
    return (x - 3.0) ** 2


def _reference_history():
    """Independent, uninterrupted run with the fixed sample."""
    ref = Trials()
    fmin(
        fn=_quadratic,
        space=SPACE,
        algo=tpe.suggest,
        max_evals=MAX_EVALS,
        trials=ref,
        rstate=np.random.default_rng(np.random.PCG64(SEED)),
        show_progressbar=False,
    )
    return ref


class TestResumableCheckpoint(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.save_file = self.tmpdir.name + "/checkpoint.pkl"

    def tearDown(self):
        self.tmpdir.cleanup()

    def _run_until_hard_cancel(self):
        """Two completions then a hard kill during the third evaluation."""
        trials = Trials()
        calls = {"n": 0}

        class HardCancel(BaseException):
            pass

        def obj(x):
            calls["n"] += 1
            if calls["n"] == 3:
                raise HardCancel("process killed during evaluation #3")
            return {"loss": _quadratic(x), "status": STATUS_OK}

        with self.assertRaises(HardCancel):
            fmin(
                fn=obj,
                space=SPACE,
                algo=tpe.suggest,
                max_evals=MAX_EVALS,
                trials=trials,
                rstate=np.random.default_rng(np.random.PCG64(SEED)),
                show_progressbar=False,
                trials_save_file=self.save_file,
            )
        return trials

    def test_hard_cancel_leaves_running_orphan(self):
        trials = self._run_until_hard_cancel()
        states = {t["tid"]: t["state"] for t in trials._dynamic_trials}
        self.assertEqual(
            states,
            {0: JOB_STATE_DONE, 1: JOB_STATE_DONE, 2: JOB_STATE_RUNNING},
        )
        # The RUNNING trial never submitted a result.
        orphan = next(t for t in trials._dynamic_trials if t["tid"] == 2)
        self.assertNotIn("loss", orphan["result"])

    def test_resume_matches_independent_history(self):
        ref = _reference_history()
        trials = self._run_until_hard_cancel()

        # Persist the killed-process view (tid 2 stuck RUNNING) to disk.
        _, rstate = load_checkpoint(self.save_file)
        orphan = next(t for t in trials._dynamic_trials if t["tid"] == 2)
        self.assertEqual(orphan["state"], JOB_STATE_RUNNING)
        save_checkpoint(trials, rstate, self.save_file)

        # Resume through the public entry point: trials=None restores both
        # history and rstate from the checkpoint, no in-memory residue.
        fmin(
            fn=_quadratic,
            space=SPACE,
            algo=tpe.suggest,
            max_evals=MAX_EVALS,
            trials=None,
            show_progressbar=False,
            trials_save_file=self.save_file,
        )
        resumed, resumed_rstate = load_checkpoint(self.save_file)
        self.assertIsNotNone(resumed_rstate)

        # Same tids and same per-tid sampled configurations as the reference.
        self.assertEqual(resumed.tids, ref.tids)
        self.assertEqual(
            [t["misc"]["vals"] for t in resumed._dynamic_trials],
            [t["misc"]["vals"] for t in ref._dynamic_trials],
        )
        # Same loss order, every value located at the same tid.
        for t_res, t_ref in zip(resumed._dynamic_trials, ref._dynamic_trials):
            self.assertEqual(t_res["tid"], t_ref["tid"])
            self.assertEqual(t_res["state"], JOB_STATE_DONE)
            self.assertAlmostEqual(
                t_res["result"]["loss"], t_ref["result"]["loss"], places=12
            )

    def test_resume_does_not_replay_finished_trials(self):
        # Hard-cancel fixture already leaves tid 2 as a RUNNING orphan on disk.
        trials = self._run_until_hard_cancel()
        _, rstate = load_checkpoint(self.save_file)
        save_checkpoint(trials, rstate, self.save_file)

        evals = {"n": 0}

        def counting_obj(x):
            evals["n"] += 1
            return {"loss": _quadratic(x), "status": STATUS_OK}

        fmin(
            fn=counting_obj,
            space=SPACE,
            algo=tpe.suggest,
            max_evals=MAX_EVALS,
            trials=None,
            show_progressbar=False,
            trials_save_file=self.save_file,
        )
        # Only the four unfinished trials (tids 2,3,4,5) are evaluated;
        # the two already-completed trials (0,1) are never replayed.
        self.assertEqual(evals["n"], 4)
        resumed, _ = load_checkpoint(self.save_file)
        self.assertEqual(
            sorted(t["tid"] for t in resumed._dynamic_trials), [0, 1, 2, 3, 4, 5]
        )
        self.assertTrue(
            all(t["state"] == JOB_STATE_DONE for t in resumed._dynamic_trials)
        )

    def test_failure_keeps_slot_and_tids_never_collide(self):
        ref = _reference_history()
        trials = self._run_until_hard_cancel()
        _, rstate = load_checkpoint(self.save_file)
        save_checkpoint(trials, rstate, self.save_file)

        calls = {"n": 0}

        class Boom(Exception):
            pass

        def failing_obj(x):
            calls["n"] += 1
            if calls["n"] == 2:  # tid 3 fails
                raise Boom("objective failure")
            return {"loss": _quadratic(x), "status": STATUS_OK}

        fmin(
            fn=failing_obj,
            space=SPACE,
            algo=tpe.suggest,
            max_evals=MAX_EVALS,
            trials=None,
            catch_eval_exceptions=True,
            show_progressbar=False,
            trials_save_file=self.save_file,
        )
        resumed, _ = load_checkpoint(self.save_file)
        states = {t["tid"]: t["state"] for t in resumed._dynamic_trials}
        # No duplicate tids; the failure occupies tid 3 and is terminal.
        self.assertEqual(sorted(states), [0, 1, 2, 3, 4, 5])
        self.assertEqual(states[3], JOB_STATE_ERROR)
        self.assertEqual(
            [tid for tid, s in states.items() if s == JOB_STATE_DONE],
            [0, 1, 2, 4, 5],
        )
        # Completed trials still match the independent history tid-by-tid.
        ref_loss = {t["tid"]: t["result"]["loss"] for t in ref._dynamic_trials}
        for t in resumed._dynamic_trials:
            if t["state"] == JOB_STATE_DONE:
                self.assertAlmostEqual(
                    t["result"]["loss"], ref_loss[t["tid"]], places=12
                )
        # Nothing left in an unfinished state.
        self.assertTrue(
            all(s in (JOB_STATE_DONE, JOB_STATE_ERROR) for s in states.values())
        )

    def test_checkpoint_roundtrip_persists_rstate(self):
        self._run_until_hard_cancel()
        trials, rstate = load_checkpoint(self.save_file)
        self.assertIsNotNone(rstate)
        # rstate is a live, usable numpy Generator with advancing state.
        a = rstate.integers(2**31 - 1)
        b = rstate.integers(2**31 - 1)
        self.assertNotEqual(a, b)
        # Re-saving then re-loading preserves the trials states.
        save_checkpoint(trials, rstate, self.save_file)
        again, again_rstate = load_checkpoint(self.save_file)
        self.assertEqual(
            [t["state"] for t in again._dynamic_trials],
            [t["state"] for t in trials._dynamic_trials],
        )
        self.assertIsNotNone(again_rstate)

    def test_legacy_bare_trials_checkpoint_loads(self):
        # Older hyperopt releases pickled only the Trials object.
        legacy = Trials()
        with open(self.save_file, "wb") as f:
            pickle.dump(legacy, f)
        loaded_trials, loaded_rstate = load_checkpoint(self.save_file)
        self.assertIsInstance(loaded_trials, Trials)
        self.assertIsNone(loaded_rstate)

    def test_normal_completion_and_max_evals_unchanged(self):
        # Plain run with a save file still terminates exactly at max_evals.
        trials = Trials()
        fmin(
            fn=_quadratic,
            space=SPACE,
            algo=tpe.suggest,
            max_evals=4,
            trials=trials,
            rstate=np.random.default_rng(np.random.PCG64(SEED)),
            show_progressbar=False,
            trials_save_file=self.save_file,
        )
        self.assertEqual(len(trials), 4)
        on_disk, _ = load_checkpoint(self.save_file)
        self.assertEqual(len(on_disk), 4)
        self.assertTrue(
            all(t["state"] == JOB_STATE_DONE for t in on_disk._dynamic_trials)
        )

    def test_early_stop_entrypoint_remains_compatible(self):
        trials = Trials()

        def stop(trial, count=0):
            return count + 1 >= 3, [count + 1]

        fmin(
            fn=_quadratic,
            space=SPACE,
            algo=rand.suggest,
            max_evals=10,
            trials=trials,
            early_stop_fn=stop,
            show_progressbar=False,
            trials_save_file=self.save_file,
        )
        self.assertEqual(len(trials), 3)
        on_disk, _ = load_checkpoint(self.save_file)
        self.assertEqual(len(on_disk), 3)

    def test_repeated_fixed_sample_is_deterministic(self):
        first = _reference_history()
        second = _reference_history()
        self.assertEqual(first.tids, second.tids)
        for a, b in zip(first._dynamic_trials, second._dynamic_trials):
            self.assertEqual(a["misc"]["vals"], b["misc"]["vals"])
            self.assertAlmostEqual(a["result"]["loss"], b["result"]["loss"], places=12)
