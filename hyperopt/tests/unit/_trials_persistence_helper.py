"""Helper for test_trials_persistence.py: run one fmin segment in a fresh
Python process so that resuming from a checkpoint cannot rely on any
in-process state, cached data or call ordering.

Usage:
    python _trials_persistence_helper.py <checkpoint> <mode> <n_evals>

mode is "start" (fresh fmin) or "resume" (load checkpoint, then continue).
A JSON summary of every trial in insertion order is printed on the last
line of stdout.
"""

import json
import sys

import numpy as np

from hyperopt import Trials, fmin, hp, rand


def objective(x):
    return {"loss": (x - 0.37) ** 2, "status": "ok"}


def summarize(trials):
    out = []
    for doc in trials._dynamic_trials:
        out.append(
            {
                "tid": doc["tid"],
                "state": doc["state"],
                "status": doc["result"].get("status"),
                "loss": doc["result"].get("loss"),
                "vals": doc["misc"]["vals"],
            }
        )
    return out


def main():
    checkpoint, mode, n_evals = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rstate = np.random.default_rng(np.random.PCG64(20240517))
    if mode == "start":
        trials = None
    elif mode == "resume":
        trials = Trials.load(checkpoint)
    else:  # pragma: no cover - defensive, exercised only on misuse
        raise ValueError(mode)
    fmin(
        fn=objective,
        space=hp.uniform("x", -5.0, 5.0),
        algo=rand.suggest,
        max_evals=n_evals,
        trials=trials,
        rstate=rstate,
        show_progressbar=False,
        trials_save_file=checkpoint,
    )
    loaded = Trials.load(checkpoint)
    print("SUMMARY " + json.dumps(summarize(loaded)))


if __name__ == "__main__":
    main()
