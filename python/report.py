"""InjectionReport: the attempts of an injector and its failures by cause.

``Injector.report()`` returns one. GenerationFailure and InjectionShortfall
carry one. The numbers come from the record that the C++ injector keeps of
its failed attempts.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

from . import dataclasses as _dataclasses


def _pdg_name(pdg: int) -> str:
    """Return the name of a PDG code, or the number if it has no name."""
    try:
        return _dataclasses.ParticleType(int(pdg)).name
    except (ValueError, TypeError):
        return str(pdg)


# One-line remedy for each FailureReason of the C++ library, by the name of
# the enum member. A reason without a hint gives a generic line.
_REASON_HINTS: Dict[str, str] = {
    "NoTargetsOnPath":
        "the sampled path crosses no interaction target; widen the vertex "
        "distribution's region or check the detector materials",
    "NoPathThroughVolume":
        "the primary direction never enters the injection volume; check the "
        "direction distribution and the volume placement",
    "NoColumnDepthSolution":
        "no column-depth solution along the path; the energy or geometry "
        "leaves the vertex sampler with no root",
    "KinematicallyForbidden":
        "the sampled kinematics are below threshold; check masses and the "
        "primary energy range",
    "Unspecified":
        "failure reason not tagged; inspect the exemplar message",
}


class FailureCount:
    """The failed attempts of one depth in the tree, particle and cause.

    ``pdg`` is the primary at depth 0, and deeper the parent of the failed daughter.
    """

    __slots__ = ("depth", "pdg", "reason", "count", "exemplar")

    def __init__(self, depth: int, pdg: int, reason, count: int, exemplar: str):
        self.depth = depth
        self.pdg = pdg
        self.reason = reason
        self.count = count
        self.exemplar = exemplar

    @property
    def reason_name(self) -> str:
        """The name of the FailureReason."""
        return self.reason.name

    @property
    def particle(self) -> str:
        """The particle as text; at depth 1 and deeper, "daughter of" the parent."""
        if self.depth == 0:
            return _pdg_name(self.pdg)
        return "daughter of " + _pdg_name(self.pdg)

    @property
    def hint(self) -> str:
        """One line on what to change for this cause."""
        return _REASON_HINTS.get(self.reason_name, "inspect the exemplar message")

    def __repr__(self):
        return ("FailureCount(depth={} particle={} reason={} count={})"
                .format(self.depth, self.particle, self.reason_name, self.count))


class InjectionReport:
    """The attempts of a run and its failures by cause.

    Attributes:
        attempts: The number of attempts made.
        successes: The number of attempts that gave an event.
        by_vertex: A list of FailureCount, the largest count first. A saved
            injector does not keep the causes, so after siren.load the list
            holds only the failures made since.
        last_failed_tree: The tree of the most recent failed attempt, as far as
            it got. It can be empty.
    """

    __slots__ = ("attempts", "successes", "by_vertex", "last_failed_tree")

    def __init__(self, attempts: int, successes: int,
                 by_vertex: List[FailureCount],
                 last_failed_tree=None):
        self.attempts = attempts
        self.successes = successes
        self.by_vertex = list(by_vertex)
        self.last_failed_tree = last_failed_tree

    @classmethod
    def from_ledger(cls, ledger, *, attempts: int, successes: int,
                    last_failed_tree=None) -> "InjectionReport":
        """Build a report from a C++ FailureLedger.

        ledger.entries() maps (depth, parent_or_primary_pdg, FailureReason) to
        (count, exemplar).
        """
        by_vertex = [FailureCount(depth, pdg, reason, count, exemplar)
                     for (depth, pdg, reason), (count, exemplar) in ledger.entries().items()]
        by_vertex.sort(key=lambda failure: failure.count, reverse=True)
        return cls(attempts, successes, by_vertex, last_failed_tree)

    @property
    def failures(self) -> int:
        """The number of failed attempts, with or without a recorded cause."""
        return self.attempts - self.successes

    @property
    def efficiency(self) -> float:
        """The fraction of attempts that gave an event; NaN without attempts."""
        if self.attempts <= 0:
            return float("nan")
        return self.successes / self.attempts

    def dominant(self) -> Optional[FailureCount]:
        """Return the FailureCount with the most failed attempts, or None."""
        if not self.by_vertex:
            return None
        return max(self.by_vertex, key=lambda failure: failure.count)

    def __str__(self):
        efficiency = self.efficiency
        lines = ["InjectionReport: {}/{} succeeded (efficiency {})".format(
            self.successes, self.attempts,
            "{:.1%}".format(efficiency) if math.isfinite(efficiency) else "n/a")]
        if not self.failures:
            lines.append("  no failures")
            return "\n".join(lines)
        row = "  {:<6} {:<24} {:<26} {:>8}"
        if self.by_vertex:
            lines.append(row.format("depth", "particle", "reason", "count"))
        for failure in self.by_vertex:
            lines.append(row.format(
                failure.depth, failure.particle, failure.reason_name, failure.count))
        without_cause = self.failures - sum(failure.count for failure in self.by_vertex)
        if without_cause:
            lines.append("  {} failures have no recorded cause; a saved injector does not "
                         "keep the causes".format(without_cause))
        dominant = self.dominant()
        if dominant is not None:
            lines.append("  dominant: {} ({}x) -- {}".format(
                dominant.reason_name, dominant.count, dominant.hint))
        return "\n".join(lines)
