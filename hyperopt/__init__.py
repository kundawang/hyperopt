from importlib.metadata import PackageNotFoundError, version

# -- syntactic sugar
# -- exceptions
# -- Import built-in optimization algorithms
from . import anneal, atpe, exceptions, hp, mix, rand, replay, tpe
from .base import (
    JOB_STATE_DONE,
    JOB_STATE_ERROR,
    JOB_STATE_NEW,
    JOB_STATE_RUNNING,
    JOB_STATES,
    STATUS_FAIL,
    STATUS_NEW,
    STATUS_OK,
    STATUS_RUNNING,
    STATUS_STRINGS,
    STATUS_SUSPENDED,
    Ctrl,
    Domain,
    Trials,
    trials_from_docs,
)
from .fmin import FMinIter, fmin, fmin_pass_expr_memo_ctrl, partial, space_eval
from .replay import (
    REPLAY_CHECKPOINT_FORMAT,
    REPLAY_TABLE_FORMAT,
    RUN_COMPLETED,
    RUN_FAILED,
    RUN_RUNNING,
    RUN_STOPPED,
    TASK_COMPLETED,
    TASK_FAILED,
    TASK_PENDING,
    TASK_RUNNING,
    TASK_STOPPED,
    ReplayError,
    ReplayRunner,
    ReplayTable,
    SampleTableMismatch,
    ScriptedTableObjective,
    SpaceMismatchError,
    TableAdjudicatedFailure,
    TaskSample,
    canonical_space_digest,
    derive_task_seeds,
    load_replay_checkpoint,
    load_replay_table,
    replay_samples,
    run_replay,
    sample_task,
    values_match_table,
    write_replay_checkpoint,
)

# -- spark extension
from .spark import SparkTrials

try:
    __version__ = version("hyperopt")
except PackageNotFoundError:
    __version__ = "unknown"
