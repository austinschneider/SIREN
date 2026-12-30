"""InjectionReport and WeightBreakdown: what an injector and a weight are made of.

``Injector.report()`` returns an InjectionReport: the attempts of the injector
and its failures by cause. GenerationFailure and InjectionShortfall carry one.
The numbers come from the record that the C++ injector keeps of its failed
attempts.

``Weighter.explain(tree)`` returns a WeightBreakdown: the weight of one event
and its factors.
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
        events: The number of attempts that gave an event.
        by_vertex: A list of FailureCount, the largest count first. A saved
            injector does not keep the causes, so after siren.load the list
            holds only the failures made since.
        last_failed_tree: The tree of the most recent failed attempt, as far as
            it got. It can be empty.
    """

    __slots__ = ("attempts", "events", "by_vertex", "last_failed_tree")

    def __init__(self, attempts: int, events: int,
                 by_vertex: List[FailureCount],
                 last_failed_tree=None):
        self.attempts = attempts
        self.events = events
        self.by_vertex = list(by_vertex)
        self.last_failed_tree = last_failed_tree

    @classmethod
    def from_ledger(cls, ledger, *, attempts: int, events: int,
                    last_failed_tree=None) -> "InjectionReport":
        """Build a report from a C++ FailureLedger.

        ledger.entries() maps (depth, parent_or_primary_pdg, FailureReason) to
        (count, exemplar).
        """
        by_vertex = [FailureCount(depth, pdg, reason, count, exemplar)
                     for (depth, pdg, reason), (count, exemplar) in ledger.entries().items()]
        by_vertex.sort(key=lambda failure: failure.count, reverse=True)
        return cls(attempts, events, by_vertex, last_failed_tree)

    @property
    def failures(self) -> int:
        """The number of failed attempts, with or without a recorded cause."""
        return self.attempts - self.events

    @property
    def efficiency(self) -> float:
        """The fraction of attempts that gave an event; NaN without attempts."""
        if self.attempts <= 0:
            return float("nan")
        return self.events / self.attempts

    def dominant(self) -> Optional[FailureCount]:
        """Return the FailureCount with the most failed attempts, or None."""
        if not self.by_vertex:
            return None
        return max(self.by_vertex, key=lambda failure: failure.count)

    def __str__(self):
        efficiency = self.efficiency
        lines = ["InjectionReport: {} events from {} attempts (efficiency {})".format(
            self.events, self.attempts,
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


class WeightBreakdown:
    """The weight of one event and its factors. ``Weighter.explain`` returns one.

    Attributes:
        total: The weight, as ``weighter(tree)`` returns it. NaN where
            ``weighter(tree)`` raises WeightCalculationError.
        base_total: The weight before ``event_factor``.
        event_factor: The product of the event factors of the weighter. None
            if it has none, or if they were not evaluated because
            ``base_total`` is NaN.
        flags: Why ``total`` is NaN although ``base_total`` is not: an event
            factor that is not usable. The flags of a vertex are in ``vertices``.
        unit: The unit of ``base_total``, as a ``siren.injection.WeightUnit``.
            ``event_factor`` is not included.
        vertices: The factors of each vertex, for each injector.

    ``print(breakdown)`` gives these as a table.
    """

    __slots__ = ("total", "base_total", "event_factor", "flags", "unit", "vertices", "_table")

    def __init__(self, engine_breakdown):
        """Take the EventWeightBreakdown of the C++ weighter, which has no event factor."""
        self.total = self.base_total = engine_breakdown.total
        self.event_factor = None
        self.flags = []
        self.unit = engine_breakdown.unit
        self.vertices = list(engine_breakdown.vertices)
        self._table = str(engine_breakdown)

    def __str__(self):
        if self.event_factor is None and not self.flags:
            return self._table
        # The first line of the table is the weight before event_factor.
        _, rest = self._table.split("\n", 1)
        lines = ["Event weight = %g" % self.total]
        if self.event_factor is None:
            lines.append("  weight before event_factor = %g" % self.base_total)
        else:
            lines.append("  event_factor = %g, weight before it = %g"
                         % (self.event_factor, self.base_total))
        lines.extend("  flag: " + flag for flag in self.flags)
        return "\n".join(lines) + "\n" + rest
