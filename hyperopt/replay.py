"""Replayable sampling semantics and checkpointed task lifecycle.

The random search space of a hyperopt program is a pyll graph whose
stochastic nodes are evaluated while a task is sampled.  When a *conditional*
space contains ``hp.choice`` / nested choices / ``hp.pchoice`` branches with
zero probability, two properties are required for reproducible runs:

1. **Item-by-item replayability.**  For a fixed space and base seed the
   sample assigned to task ``i`` must be a pure function of
   ``(space, seed, i)``.  This module derives an immutable *seed table*
   (``task_seeds[i]`` -- the same scalar outer-stream draws that
   :class:`hyperopt.fmin.FMinIter` makes one per enqueued task) and gives
   every task its own ``numpy.random.Generator`` seeded from that table
   entry.  Dict insertion order, ``PYTHONHASHSEED``, the number of inactive
   (zero-probability / unselected) branches and the call order of unrelated
   requests cannot move a later task's draws, because each task owns an
   independent RNG and the canonical label map is sorted when reports are
   compared.

2. **Failure-isolated lifecycle.**  A task that fails never advances a shared
   random stream: the seed table is precomputed and immutable, the task's
   private RNG is discarded with the failed attempt, and the durable
   checkpoint records the committed status of every index.  Recovery opens
   the checkpoint from disk (no in-memory residue), skips completed tasks,
   and retries the failed index with the *same* table seed -- reproducing the
   sample of the uninterrupted reference table exactly.

The module is intentionally additive: the sampling math is the proven
``hyperopt.rand`` / ``pyll.rec_eval`` vectorized path, so ordinary
``hp.uniform`` and direct ``pyll.sample(..., rng=...)`` results are unchanged.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from . import pyll
from .base import Domain

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Format / status constants
# ---------------------------------------------------------------------------

REPLAY_TABLE_FORMAT = "hyperopt-replay-table/v1"
REPLAY_CHECKPOINT_FORMAT = "hyperopt-replay-checkpoint/v1"
CHECKPOINT_VERSION = 1

#: Upper bound used by the stock FMinIter outer seed draw.
SEED_UPPER_BOUND = 2**31 - 1

#: Per-task lifecycle states (stored in checkpoint ``tasks[*].status``).
TASK_PENDING = "pending"
TASK_RUNNING = "running"
TASK_COMPLETED = "completed"
TASK_FAILED = "failed"
TASK_STOPPED = "stopped"

TASK_STATES = (
    TASK_PENDING,
    TASK_RUNNING,
    TASK_COMPLETED,
    TASK_FAILED,
    TASK_STOPPED,
)

#: Whole-run lifecycle states (``checkpoint["run_status"]`` / report).
RUN_RUNNING = "running"
RUN_COMPLETED = "completed"
RUN_STOPPED = "stopped"
RUN_FAILED = "failed"

RUN_STATES = (RUN_RUNNING, RUN_COMPLETED, RUN_STOPPED, RUN_FAILED)

_TERMINAL_RUN_STATES = (RUN_COMPLETED, RUN_STOPPED, RUN_FAILED)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ReplayError(Exception):
    """Base class for replay-table / checkpoint failures."""


class CheckpointFormatError(ReplayError):
    """A checkpoint file is missing required fields or has an bad format."""


class SpaceMismatchError(ReplayError):
    """A checkpoint/table belongs to a different space or seed than the runner."""


class SampleTableMismatch(ReplayError):
    """A freshly sampled task does not match the independent seed table."""

    def __init__(self, index, diff):
        self.index = index
        self.diff = diff
        super().__init__(f"task {index} sample does not match seed table: {diff}")


# ---------------------------------------------------------------------------
# JSON / canonicalization helpers
# ---------------------------------------------------------------------------


def to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars/arrays and arbitrary containers to JSON types."""
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):  # pragma: no cover - handled above
        return int(obj)
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    return repr(obj)


def _canonical_graph(obj: Any) -> Any:
    """Deterministic, hashable representation of a pyll space graph.

    Apply node *position* order is semantic (switch option indices and
    choice positions), so it is preserved; keyword arguments are sorted by
    name so dict construction order cannot affect the digest.
    """
    if isinstance(obj, pyll.Literal):
        return {"literal": _canonical_graph(obj._obj)}
    if isinstance(obj, pyll.Apply):
        return {
            "apply": obj.name,
            "pos": [_canonical_graph(a) for a in obj.pos_args],
            "kw": sorted(
                [(str(k), _canonical_graph(v)) for k, v in obj.named_args],
                key=lambda item: item[0],
            ),
        }
    if isinstance(obj, np.ndarray):
        return {
            "ndarray": True,
            "dtype": str(obj.dtype),
            "shape": list(obj.shape),
            "bytes": obj.tobytes().hex() if obj.size <= 256 else f"size={obj.size}",
        }
    if isinstance(obj, np.generic):
        return {"np_scalar": (type(obj).__name__, _canonical_graph(obj.item()))}
    if isinstance(obj, Mapping):
        return {
            "dict": sorted(
                [(str(k), _canonical_graph(v)) for k, v in obj.items()],
                key=lambda item: item[0],
            )
        }
    if isinstance(obj, (list, tuple)):
        return [_canonical_graph(v) for v in obj]
    return obj


def canonical_space_digest(space: Any) -> str:
    """Return a stable short digest of a search space (structure + literals)."""
    import hashlib

    expr = pyll.as_apply(space)
    canonical = _canonical_graph(expr)
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Deterministic seed table
# ---------------------------------------------------------------------------


def derive_task_seeds(
    seed: int, n_tasks: int, upper: int = SEED_UPPER_BOUND
) -> list[int]:
    """Derive the immutable per-task seed table.

    The derivation performs ``n_tasks`` sequential scalar
    ``Generator.integers(upper)`` draws from ``np.random.default_rng(seed)``
    -- exactly the stream :class:`hyperopt.fmin.FMinIter` consumes while
    handing a seed to each ``algo`` call.  Precomputing the table up front
    means a failed/retried task reuses its own entry and can never shift the
    seeds of later tasks.
    """
    if not isinstance(n_tasks, (int, np.integer)) or n_tasks < 0:
        raise ValueError("n_tasks must be a non-negative integer")
    base = np.random.default_rng(seed)
    return [int(base.integers(upper)) for _ in range(int(n_tasks))]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


@dataclass
class TaskSample:
    """One replayed task sample.

    ``vals`` maps every labelled hyperparameter to its Python scalar when the
    node is active for this task and to ``None`` when the branch containing it
    was not selected (the hyperopt ``misc.vals`` convention).  ``config`` is
    the fully resolved nested space value the objective receives.
    """

    index: int
    rng_seed: int | None
    vals: dict[str, Any]
    config: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "rng_seed": self.rng_seed,
            "vals": to_jsonable(self.vals),
            "config": to_jsonable(self.config),
        }


def _resolve_config(domain: Domain, vals: Mapping[str, Any]) -> Any:
    active = {k: v for k, v in vals.items() if v is not None}
    memo = domain.memo_from_config(active)
    return pyll.rec_eval(domain.expr, memo=memo)


def sample_task(
    space: Any,
    index: int,
    rng_seed: int | np.integer | np.random.Generator | np.random.SeedSequence,
    domain: Domain | None = None,
) -> TaskSample:
    """Sample task ``index`` from ``space`` with a private seeded RNG.

    Uses the same vectorized graph evaluation as ``hyperopt.rand.suggest``
    (so results are the established hyperopt sampling semantics) but with an
    explicit per-task generator instead of a shared outer stream.  Inactive
    branches only receive size-0 draws and therefore consume no variates and
    cannot influence the active path.
    """
    own_domain = domain is None
    if own_domain:
        domain = Domain(lambda _cfg: None, space)
    if isinstance(rng_seed, np.random.Generator):
        rng = rng_seed
        seed_value: int | None = None
    elif isinstance(rng_seed, np.random.SeedSequence):
        rng = np.random.default_rng(rng_seed)
        seed_value = None
    else:
        seed_value = int(rng_seed)
        rng = np.random.default_rng(seed_value)

    idxs, vals = pyll.rec_eval(
        domain.s_idxs_vals,
        memo={domain.s_new_ids: [int(index)], domain.s_rng: rng},
    )
    flat: dict[str, Any] = {}
    for label, raw in vals.items():
        arr = np.asarray(raw)
        if arr.size == 0:
            flat[label] = None
        else:
            flat[label] = to_jsonable(arr.ravel()[0])
    config = to_jsonable(_resolve_config(domain, flat))
    return TaskSample(index=int(index), rng_seed=seed_value, vals=flat, config=config)


def replay_samples(
    space: Any,
    seed: int,
    n_tasks: int,
    *,
    domain: Domain | None = None,
) -> list[TaskSample]:
    """Return the deterministic table of ``n_tasks`` samples for ``seed``."""
    shared_domain = domain if domain is not None else Domain(lambda _cfg: None, space)
    seeds = derive_task_seeds(seed, n_tasks)
    return [
        sample_task(space, i, seeds[i], domain=shared_domain) for i in range(n_tasks)
    ]


def values_match_table(
    actual: Mapping[str, Any], expected: Mapping[str, Any], *, atol: float = 1e-12
) -> list[str]:
    """Compare two label tables item by item; return a list of diff strings."""
    diffs: list[str] = []
    keys = sorted(set(actual) | set(expected))
    for key in keys:
        a = actual.get(key, "<missing>")
        e = expected.get(key, "<missing>")
        if a is None or e is None:
            if a != e:
                diffs.append(f"{key}: actual={a!r} expected={e!r}")
            continue
        if isinstance(e, (int, np.integer)) and isinstance(a, (int, np.integer)):
            if int(a) != int(e):
                diffs.append(f"{key}: actual={a!r} expected={e!r}")
        elif isinstance(e, (float, np.floating)) or isinstance(a, (float, np.floating)):
            if not np.isclose(float(a), float(e), rtol=0.0, atol=atol, equal_nan=True):
                diffs.append(f"{key}: actual={a!r} expected={e!r}")
        elif a != e:
            diffs.append(f"{key}: actual={a!r} expected={e!r}")
    return diffs


# ---------------------------------------------------------------------------
# Independent sample table
# ---------------------------------------------------------------------------


class ReplayTable:
    """A JSON-compatible independent seed/sample table.

    The table is the oracle for a replay scenario: it records the expected
    per-task assignments (and optionally the table-adjudicated failure
    positions).  It is normally produced by an independent builder script and
    loaded from JSON, but may also be constructed from an in-memory mapping.
    """

    def __init__(self, data: Mapping[str, Any]):
        if not isinstance(data, Mapping):
            raise ReplayError("sample table must be a mapping")
        self.data = dict(data)
        self.format = self.data.get("format", REPLAY_TABLE_FORMAT)
        if "seed" not in self.data or "tasks" not in self.data:
            raise ReplayError("sample table requires 'seed' and 'tasks'")
        self.seed = int(self.data["seed"])
        self.tasks: list[dict[str, Any]] = list(self.data["tasks"])
        self.n_tasks = int(self.data.get("n_tasks", len(self.tasks)))
        if len(self.tasks) != self.n_tasks:
            raise ReplayError(
                f"table n_tasks={self.n_tasks} but has {len(self.tasks)} task rows"
            )
        self.fail_at: dict[int, dict[str, Any]] = {}
        for row in self.tasks:
            failure = row.get("failure")
            if failure:
                self.fail_at[int(row["index"])] = failure
        for idx in self.data.get("fail_at", []):
            self.fail_at.setdefault(int(idx), {"type": "TableAdjudicatedFailure"})

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ReplayTable:
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    @classmethod
    def coerce(
        cls, table: ReplayTable | Mapping[str, Any] | str | os.PathLike[str] | None
    ) -> ReplayTable | None:
        if table is None:
            return None
        if isinstance(table, ReplayTable):
            return table
        if isinstance(table, (str, os.PathLike)):
            return cls.load(table)
        return cls(table)

    def row(self, index: int) -> dict[str, Any]:
        return self.tasks[index]

    def expected_vals(self, index: int) -> dict[str, Any]:
        return dict(self.tasks[index].get("vals", {}))


def load_replay_table(path: str | os.PathLike[str]) -> ReplayTable:
    return ReplayTable.load(path)


# ---------------------------------------------------------------------------
# Atomic JSON checkpoint
# ---------------------------------------------------------------------------


def write_replay_checkpoint(
    path: str | os.PathLike[str], doc: Mapping[str, Any]
) -> None:
    """Atomically write a checkpoint document (temp file + os.replace).

    Readers never observe a partially written document: they either see the
    previous checkpoint or the new one.  The file is pretty-printed JSON so
    the lifecycle state is directly locatable by humans and tooling.
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=".replay-checkpoint-", suffix=".tmp", dir=directory
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(dict(doc), f, ensure_ascii=False, indent=2, sort_keys=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise


def load_replay_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict) or "tasks" not in doc:
        raise CheckpointFormatError(f"not a replay checkpoint: {path}")
    return doc


# ---------------------------------------------------------------------------
# Scripted objective driven by the table's failure positions
# ---------------------------------------------------------------------------


class TableAdjudicatedFailure(RuntimeError):
    """Raised at a position designated by the independent sample table."""


class ScriptedTableObjective:
    """Objective that fails on the first attempt at table-designated indices.

    This makes the "failure position is judged by the independent sample
    table" scenario executable without hand-written control flow: at an index
    listed in ``table.fail_at`` the first call raises the error recorded in
    the table (or :class:`TableAdjudicatedFailure`); a retry (attempt >= 2)
    succeeds and records the configured ``handler`` result.
    """

    def __init__(
        self,
        table: ReplayTable,
        *,
        fail_once: bool = True,
        handler: Callable[[dict[str, Any], TaskContext], Any] | None = None,
        error_type: type[BaseException] = TableAdjudicatedFailure,
    ):
        self.table = table
        self.fail_once = fail_once
        self.handler = handler
        self.error_type = error_type

    def __call__(self, config: dict[str, Any], ctx: TaskContext) -> Any:
        spec = self.table.fail_at.get(ctx.index)
        if spec is not None and (not self.fail_once or ctx.attempts == 1):
            etype_name = spec.get("type", "TableAdjudicatedFailure")
            message = spec.get(
                "message", f"table-designated failure at task {ctx.index}"
            )
            if etype_name in ("RuntimeError", "TableAdjudicatedFailure"):
                error_cls = self.error_type
            else:
                # Preserve the declared type name in the recorded error even
                # when the concrete class is not importable here.
                error_cls = type(etype_name, (self.error_type,), {})
            raise error_cls(message)
        if self.handler is not None:
            return self.handler(config, ctx)
        return {"status": "completed", "index": ctx.index, "loss": 0.0}


# ---------------------------------------------------------------------------
# Runner context / report
# ---------------------------------------------------------------------------


@dataclass
class TaskContext:
    index: int
    sample: TaskSample
    attempts: int
    checkpoint_path: str | None = None
    runner: ReplayRunner | None = field(default=None, repr=False)

    @property
    def config(self) -> Any:
        return self.sample.config

    @property
    def vals(self) -> dict[str, Any]:
        return self.sample.vals


@dataclass
class ReplayReport:
    run_status: str
    seed: int
    n_tasks: int
    next_index: int
    space_digest: str
    checkpoint_path: str | None
    counts: dict[str, int]
    tasks: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_status": self.run_status,
            "seed": self.seed,
            "n_tasks": self.n_tasks,
            "next_index": self.next_index,
            "space_digest": self.space_digest,
            "checkpoint_path": self.checkpoint_path,
            "counts": self.counts,
            "tasks": self.tasks,
        }

    def format_text(self) -> str:
        lines = [
            f"ReplayRun status={self.run_status} seed={self.seed} "
            f"tasks={self.n_tasks} next_index={self.next_index} "
            f"digest={self.space_digest}",
            f"  counts={self.counts}",
        ]
        for t in self.tasks:
            err = t.get("error")
            suffix = f" error={err['type']}: {err['message']}" if err else ""
            lines.append(
                f"  [{t['index']:2d}] {t['status']:<9s} attempts={t['attempts']}"
                f" rng_seed={t.get('rng_seed')}{suffix}"
            )
        if self.checkpoint_path:
            lines.append(f"  checkpoint={self.checkpoint_path}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Checkpointed replay runner
# ---------------------------------------------------------------------------


class ReplayRunner:
    """Drive a fixed sequence of sampled tasks with durable lifecycle state.

    Parameters
    ----------
    space:
        The hyperopt search space (``hp`` graph or plain dict of hp nodes).
    seed:
        Base seed for the immutable task seed table.  Ignored when ``table``
        supplies its own seed unless ``seed`` is given explicitly.
    n_tasks:
        Number of tasks.  Defaults to the table length.
    checkpoint_path:
        JSON checkpoint file.  When it exists it is loaded at construction and
        the runner resumes from it; the space digest / seed / seed table must
        match or :class:`SpaceMismatchError` is raised.
    table:
        Optional :class:`ReplayTable` (mapping / JSON path / instance) used
        as the independent oracle for samples and failure positions.
    objective:
        Callable invoked as ``objective(config)`` or
        ``objective(config, ctx)`` (signature inspected).  May also be a
        :class:`ScriptedTableObjective`.
    fail_schedule:
        Optional mapping ``{index: error_message_or_exception_type}`` used
        when no table failure metadata is supplied.
    stop_fn:
        Optional ``callable(report_dict) -> bool`` checked at task boundaries;
        returning True stops the run with status ``stopped`` at that index.
    stop_on_failure:
        When True (default) the first failed task terminates the run with
        status ``failed`` so the durable checkpoint can drive recovery.
    strict_table:
        When True (default) every sampled label table is compared against
        ``table`` and mismatches raise :class:`SampleTableMismatch`.
    """

    def __init__(
        self,
        space: Any,
        seed: int | None = None,
        n_tasks: int | None = None,
        *,
        checkpoint_path: str | os.PathLike[str] | None = None,
        table: ReplayTable | Mapping[str, Any] | str | os.PathLike[str] | None = None,
        objective: Callable[..., Any] | None = None,
        fail_schedule: Mapping[int, Any] | None = None,
        stop_fn: Callable[[dict[str, Any]], bool] | None = None,
        stop_on_failure: bool = True,
        strict_table: bool = True,
    ):
        self.space = space
        self.space_digest = canonical_space_digest(space)
        self.domain = Domain(lambda _cfg: None, space)

        self.table = ReplayTable.coerce(table)
        if seed is None:
            seed = self.table.seed if self.table is not None else None
        if seed is None:
            raise ReplayError("a seed is required (pass seed= or a table with 'seed')")
        self.seed = int(seed)

        if n_tasks is None:
            n_tasks = self.table.n_tasks if self.table is not None else None
        if n_tasks is None:
            raise ReplayError("n_tasks is required when no table is supplied")
        self.n_tasks = int(n_tasks)
        if self.table is not None and self.n_tasks != self.table.n_tasks:
            raise ReplayError(
                f"n_tasks={self.n_tasks} disagrees with table n_tasks={self.table.n_tasks}"
            )

        # The immutable deterministic sequence of per-task RNG seeds.
        self.task_seeds = derive_task_seeds(self.seed, self.n_tasks)

        self.checkpoint_path = os.fspath(checkpoint_path) if checkpoint_path else None
        self.objective = objective
        self.stop_fn = stop_fn
        self.stop_on_failure = stop_on_failure
        self.strict_table = strict_table and self.table is not None

        self.fail_schedule: dict[int, dict[str, str]] = {}
        if self.table is not None:
            for idx, spec in self.table.fail_at.items():
                self.fail_schedule[idx] = dict(spec)
        if fail_schedule:
            for idx, spec in fail_schedule.items():
                if isinstance(spec, type) and issubclass(spec, BaseException):
                    spec = {"type": spec.__name__, "message": str(spec())}
                elif isinstance(spec, BaseException):
                    spec = {"type": type(spec).__name__, "message": str(spec)}
                elif isinstance(spec, str):
                    spec = {"type": "ScheduledFailure", "message": spec}
                self.fail_schedule[int(idx)] = dict(spec)

        self._doc = self._load_or_init_checkpoint()

    # -- checkpoint state ---------------------------------------------------

    def _initial_tasks(self) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "status": TASK_PENDING,
                "attempts": 0,
                "rng_seed": self.task_seeds[i],
                "sample": None,
                "result": None,
                "error": None,
                "errors": [],
                "updated_at": None,
            }
            for i in range(self.n_tasks)
        ]

    def _new_document(self, run_status: str = RUN_RUNNING) -> dict[str, Any]:
        now = _utcnow_iso()
        return {
            "format": REPLAY_CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "created_at": now,
            "updated_at": now,
            "space_digest": self.space_digest,
            "seed": self.seed,
            "n_tasks": self.n_tasks,
            "task_seeds": list(self.task_seeds),
            "fail_at": {str(k): v for k, v in sorted(self.fail_schedule.items())},
            "run_status": run_status,
            "next_index": 0,
            "stop_reason": None,
            "tasks": self._initial_tasks(),
        }

    def _load_or_init_checkpoint(self) -> dict[str, Any]:
        if not self.checkpoint_path or not os.path.exists(self.checkpoint_path):
            return self._new_document(RUN_RUNNING)
        doc = load_replay_checkpoint(self.checkpoint_path)
        if doc.get("space_digest") != self.space_digest:
            raise SpaceMismatchError(
                "checkpoint space digest "
                f"{doc.get('space_digest')!r} != current {self.space_digest!r}; "
                "refusing to resume a checkpoint built for a different space"
            )
        if int(doc.get("seed", -1)) != self.seed:
            raise SpaceMismatchError(
                f"checkpoint seed {doc.get('seed')!r} != current seed {self.seed!r}"
            )
        if int(doc.get("n_tasks", -1)) != self.n_tasks:
            raise SpaceMismatchError(
                f"checkpoint n_tasks {doc.get('n_tasks')!r} != current {self.n_tasks!r}"
            )
        saved_seeds = doc.get("task_seeds")
        if saved_seeds is not None and [int(s) for s in saved_seeds] != self.task_seeds:
            raise SpaceMismatchError(
                "checkpoint task_seeds do not match the deterministic table"
            )
        # Repair/normalize task records defensively.
        tasks = doc.get("tasks", [])
        if len(tasks) != self.n_tasks:
            raise CheckpointFormatError(
                f"checkpoint has {len(tasks)} task records, expected {self.n_tasks}"
            )
        for i, rec in enumerate(tasks):
            rec.setdefault("index", i)
            rec.setdefault("attempts", 0)
            rec.setdefault("sample", None)
            rec.setdefault("result", None)
            rec.setdefault("error", None)
            rec.setdefault("errors", [])
            rec.setdefault("rng_seed", self.task_seeds[i])
        doc.setdefault("fail_at", {})
        doc.setdefault("stop_reason", None)
        return doc

    def _persist(self) -> None:
        if not self.checkpoint_path:
            return
        self._doc["updated_at"] = _utcnow_iso()
        write_replay_checkpoint(self.checkpoint_path, self._doc)

    # -- reporting ----------------------------------------------------------

    @property
    def doc(self) -> dict[str, Any]:
        return self._doc

    def task_records(self) -> list[dict[str, Any]]:
        return self._doc["tasks"]

    def report(self) -> ReplayReport:
        tasks = []
        counts = {
            TASK_PENDING: 0,
            TASK_RUNNING: 0,
            TASK_COMPLETED: 0,
            TASK_FAILED: 0,
            TASK_STOPPED: 0,
        }
        for rec in self._doc["tasks"]:
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            tasks.append(
                {
                    "index": rec["index"],
                    "status": rec["status"],
                    "attempts": rec["attempts"],
                    "rng_seed": rec.get("rng_seed"),
                    "error": rec.get("error"),
                    "has_sample": rec.get("sample") is not None,
                    "result": rec.get("result"),
                }
            )
        next_index = self._doc.get("next_index", 0)
        return ReplayReport(
            run_status=self._doc["run_status"],
            seed=self.seed,
            n_tasks=self.n_tasks,
            next_index=int(next_index),
            space_digest=self.space_digest,
            checkpoint_path=self.checkpoint_path,
            counts=counts,
            tasks=tasks,
        )

    def status_text(self) -> str:
        return self.report().format_text()

    # -- objective dispatch -------------------------------------------------

    @staticmethod
    def _call_objective(
        objective: Callable[..., Any], sample: TaskSample, ctx: TaskContext
    ) -> Any:
        try:
            sig = inspect.signature(objective)
        except (TypeError, ValueError):
            return objective(sample.config)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        has_var_args = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        if has_var_args or len(positional) >= 2:
            return objective(sample.config, ctx)
        return objective(sample.config)

    def _check_table(self, sample: TaskSample) -> None:
        if not self.strict_table or self.table is None:
            return
        expected = self.table.expected_vals(sample.index)
        diffs = values_match_table(sample.vals, expected)
        if diffs:
            raise SampleTableMismatch(sample.index, diffs)

    # -- main loop ----------------------------------------------------------

    def run(
        self,
        objective: Callable[..., Any] | None = None,
        *,
        stop_on_failure: bool | None = None,
    ) -> ReplayReport:
        """Run (or resume) the task sequence until completion/stop/failure.

        Completed tasks in the checkpoint are skipped entirely (no re-sample
        and no objective call).  A failed/orphan-running task is retried with
        its original deterministic table seed.  The returned
        :class:`ReplayReport` always carries a locatable per-task status.
        """
        objective = objective if objective is not None else self.objective
        if objective is None:
            objective = (
                ScriptedTableObjective(self.table)
                if self.table is not None
                else (lambda config: {"status": "completed"})
            )
        if stop_on_failure is not None:
            self.stop_on_failure = stop_on_failure

        self._doc["run_status"] = RUN_RUNNING
        self._doc["stop_reason"] = None
        self._persist()

        for i in range(self.n_tasks):
            rec = self._doc["tasks"][i]

            if rec["status"] == TASK_COMPLETED:
                continue

            # Boundary stop requested by the caller's predicate.
            if self.stop_fn is not None:
                snapshot = self.report().to_dict()
                try:
                    should_stop = bool(self.stop_fn(snapshot))
                except Exception:
                    logger.exception("stop_fn raised at task %d", i)
                    should_stop = False
                if should_stop:
                    self._doc["run_status"] = RUN_STOPPED
                    self._doc["next_index"] = i
                    self._doc["stop_reason"] = "stop_fn requested stop at boundary"
                    rec["status"] = (
                        TASK_STOPPED if rec["status"] == TASK_PENDING else rec["status"]
                    )
                    rec["updated_at"] = _utcnow_iso()
                    self._persist()
                    logger.info("Replay run stopped at task boundary %d", i)
                    return self.report()

            rec["status"] = TASK_RUNNING
            rec["attempts"] = int(rec.get("attempts", 0)) + 1
            rec["updated_at"] = _utcnow_iso()
            self._doc["next_index"] = i
            self._persist()  # durable RUNNING marker (survives a hard kill)

            try:
                sample = sample_task(
                    self.space, i, self.task_seeds[i], domain=self.domain
                )
                self._check_table(sample)
                rec["sample"] = sample.to_dict()
                self._persist()  # the deterministic sample is now committed

                ctx = TaskContext(
                    index=i,
                    sample=sample,
                    attempts=rec["attempts"],
                    checkpoint_path=self.checkpoint_path,
                    runner=self,
                )
                result = self._call_objective(objective, sample, ctx)
                rec["result"] = to_jsonable(result)
                rec["status"] = TASK_COMPLETED
                rec["error"] = None
                rec["updated_at"] = _utcnow_iso()
                self._doc["next_index"] = i + 1
                self._persist()
                logger.debug(
                    "replay task %d completed (attempt %d)", i, rec["attempts"]
                )

            except Exception as exc:  # noqa: BLE001 - lifecycle must capture any task failure
                import traceback

                error_doc = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(limit=8),
                }
                rec["status"] = TASK_FAILED
                rec["error"] = {k: v for k, v in error_doc.items() if k != "traceback"}
                rec["errors"].append(error_doc)
                rec["updated_at"] = _utcnow_iso()
                self._doc["run_status"] = RUN_FAILED
                self._doc["next_index"] = i
                self._persist()
                logger.error(
                    "replay task %d failed: %s: %s", i, type(exc).__name__, exc
                )
                if self.stop_on_failure:
                    return self.report()
                # Isolated failure policy: continue with the next table entry.
                self._doc["run_status"] = RUN_RUNNING
                self._persist()

        # The loop ran to its end.  The terminal run status is derived from the
        # durable task records: under ``stop_on_failure=False`` a failed task
        # stays FAILED (no automatic retry inside the same pass), so the run
        # is reported failed rather than overwriting the failure with completed.
        if any(rec["status"] == TASK_FAILED for rec in self._doc["tasks"]):
            self._doc["run_status"] = RUN_FAILED
        else:
            self._doc["run_status"] = RUN_COMPLETED
        self._doc["next_index"] = self.n_tasks
        self._persist()
        logger.info("Replay run finished with status %s", self._doc["run_status"])
        return self.report()

    def stop(self, reason: str = "requested by caller") -> ReplayReport:
        """Mark the run stopped at the current next index (cooperative)."""
        i = int(self._doc.get("next_index", 0))
        self._doc["run_status"] = RUN_STOPPED
        self._doc["stop_reason"] = reason
        self._persist()
        return self.report()


def run_replay(
    space: Any,
    seed: int | None = None,
    n_tasks: int | None = None,
    *,
    checkpoint_path: str | os.PathLike[str] | None = None,
    table: ReplayTable | Mapping[str, Any] | str | os.PathLike[str] | None = None,
    objective: Callable[..., Any] | None = None,
    fail_schedule: Mapping[int, Any] | None = None,
    stop_fn: Callable[[dict[str, Any]], bool] | None = None,
    stop_on_failure: bool = True,
    strict_table: bool = True,
) -> ReplayReport:
    """Construct a :class:`ReplayRunner` and run it in one call."""
    runner = ReplayRunner(
        space,
        seed,
        n_tasks,
        checkpoint_path=checkpoint_path,
        table=table,
        objective=objective,
        fail_schedule=fail_schedule,
        stop_fn=stop_fn,
        stop_on_failure=stop_on_failure,
        strict_table=strict_table,
    )
    return runner.run()


# -- flake8 likes a trailing newline
