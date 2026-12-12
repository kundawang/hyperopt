""" """


class BadSearchSpace(Exception):
    """Something is wrong in the description of the search space"""


class DuplicateLabel(BadSearchSpace):
    """A search space included a duplicate label"""


class InvalidTrial(ValueError):
    """Non trial-like object used as Trial"""

    def __init__(self, msg, obj):
        ValueError.__init__(self, msg + " " + str(obj))
        self.obj = obj


class DuplicateTrial(InvalidTrial):
    """A trial id is already present in the Trials store or repeated in a batch

    ``existing_tid`` is the tid that collided, ``batch_index`` is the position
    of the offending trial inside the submitted batch (``None`` when the
    collision is against a trial already stored), and ``existing_index`` is the
    position of the first occurrence (inside the batch when both occurrences
    are part of the same submission).
    """

    def __init__(self, tid, batch_index=None, existing_index=None):
        self.tid = tid
        self.batch_index = batch_index
        self.existing_index = existing_index
        InvalidTrial.__init__(
            self,
            "duplicate trial id %r (batch_index=%r, existing_index=%r)"
            % (tid, batch_index, existing_index),
            tid,
        )


class IncompleteTrial(InvalidTrial):
    """A recovered trial is finished (state DONE) but lacks a usable result

    Offline history may only be accepted as a coherent batch: a finished trial
    must carry a result dict, and an ``ok`` result must carry a loss value.
    """

    def __init__(self, msg, obj, batch_index=None):
        self.batch_index = batch_index
        InvalidTrial.__init__(self, msg, obj)


class TrialBatchAborted(Exception):
    """A batch recovery was rejected or failed without publishing any trial

    The whole batch is rolled back: the Trials store keeps the same trial
    count, trial ids and best loss it had before the submission. The original
    validation error is preserved as ``__cause__`` (see ``raise ... from``).
    """

    def __init__(self, reason, errors=None):
        self.reason = reason
        # list of (batch_index, tid_or_None, error_message)
        self.errors = list(errors or [])
        super().__init__(reason)


class InvalidResultStatus(ValueError):
    """Status of fmin evaluation was not in base.STATUS_STRINGS"""

    def __init__(self, result):
        ValueError.__init__(self)
        self.result = result


class InvalidLoss(ValueError):
    """fmin evaluation returned invalid loss value"""

    def __init__(self, result):
        ValueError.__init__(self)
        self.result = result


class AllTrialsFailed(Exception):
    """All optimization steps have finished with status base.STATUS_FAIL"""


class InvalidAnnotatedParameter(ValueError):
    """fn has a type hint that is not from hp."""

    def __init__(self, result):
        ValueError.__init__(self)
        self.result = result


__all__ = [
    "BadSearchSpace",
    "DuplicateLabel",
    "DuplicateTrial",
    "IncompleteTrial",
    "InvalidTrial",
    "InvalidResultStatus",
    "InvalidLoss",
    "AllTrialsFailed",
    "InvalidAnnotatedParameter",
    "TrialBatchAborted",
]


# -- flake8 doesn't like blank last line
