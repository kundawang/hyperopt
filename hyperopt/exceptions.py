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


class DuplicateTrial(ValueError):
    """A trial document reuses a tid already held by another identity.

    Trial ids are allocated from a monotonic identity table and must never be
    reused, not even after the original identity failed or was cancelled.
    """

    def __init__(self, tid, existing=None, new=None):
        ValueError.__init__(
            self,
            f"duplicate trial id {tid!r}: each tid must map to exactly one "
            "trial identity across all states (new/running/done/error/cancel)",
        )
        self.tid = tid
        self.existing = existing
        self.new = new


# -- flake8 doesn't like blank last line
