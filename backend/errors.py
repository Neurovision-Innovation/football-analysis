"""Shared domain exceptions without import cycles."""


class AnalysisCancelled(Exception):
    """Raised inside the analyzer when the caller requested a stop."""


class StaleAttempt(Exception):
    """A worker from an earlier attempt tried to change a retried job."""
