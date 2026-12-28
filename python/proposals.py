"""Final-state proposals for a Vertex.

A proposal states how the final state of an interaction is sampled. The choice
does not change the physical result: each event weight holds the ratio of the
physical density to the density of the proposal. A good proposal lowers the
spread of the weights.

    Vertex(..., final_state=siren.proposals.isotropic())
    Vertex(..., final_state=0.3 * siren.proposals.isotropic()
                            + 0.7 * siren.proposals.physical())

A weighted sum is a mixture: each final state is drawn from one term, chosen
with a probability equal to its coefficient. The coefficients of the
proposal given to a Vertex must sum to 1.

The objects of this module are descriptions. The C++ proposal
(siren.injection.FinalStateProposal) needs the interaction signature and, for
physical(), the model. Both are known only when the injector is built, so the
C++ object is made then, once per signature.
"""

import math

from . import injection as _injection
from . import interactions as _interactions

__all__ = ["Proposal", "Mixture", "isotropic", "physical"]


class Proposal:
    """A description of a C++ proposal.

    Args:
        build: build(signature, *, model, detector) returns the
            siren.injection.FinalStateProposal for one signature. `model` is
            the interaction model of that signature.
        label: A short name for messages.
    """

    def __init__(self, build, label="proposal"):
        self.build = build
        self.label = label

    # A sum or a product is a Mixture.
    def __rmul__(self, scalar):
        return scalar * Mixture([(1.0, self)])

    __mul__ = __rmul__

    def __add__(self, other):
        return Mixture([(1.0, self)]) + other

    def __repr__(self):
        return self.label


class Mixture:
    """A weighted sum of proposals.

    The coefficients follow ordinary algebra: `0.3 * (0.5 * a + 0.5 * b) +
    0.7 * c` gives a and b 0.15 each. When the mixture is given to a Vertex,
    its coefficients must sum to 1.

    Args:
        entries: A list of (coefficient, Proposal).

    Raises:
        ValueError: The list is empty, or a coefficient is negative or not finite.
    """

    def __init__(self, entries):
        self.entries = [(float(weight), proposal) for weight, proposal in entries]
        if not self.entries:
            raise ValueError("Mixture: cannot construct from an empty list of proposals")
        for weight, proposal in self.entries:
            if not (math.isfinite(weight) and weight >= 0.0):
                raise ValueError(
                    "Mixture: the weight {!r} of proposal {!r} must be finite and not "
                    "negative".format(weight, proposal))

    def __rmul__(self, scalar):
        if not isinstance(scalar, (int, float)):
            return NotImplemented
        return Mixture([(scalar * weight, proposal) for weight, proposal in self.entries])

    __mul__ = __rmul__

    def __add__(self, other):
        if isinstance(other, Proposal):
            other = Mixture([(1.0, other)])
        if not isinstance(other, Mixture):
            return NotImplemented
        return Mixture(self.entries + other.entries)

    def __repr__(self):
        return " + ".join(
            "{:g} * {}".format(weight, proposal.label) for weight, proposal in self.entries)

    def _compile(self, signature, *, model, detector=None):
        """Build the siren.injection.MixtureProposal for one signature.

        Raises ValueError if the coefficients do not sum to 1, and
        MeasureCompatibilityError if the densities of the terms cannot be
        expressed in one common measure.
        """
        total = sum(weight for weight, _ in self.entries)
        if not math.isclose(total, 1.0, rel_tol=1e-9):
            raise ValueError(
                "the coefficients of the final-state proposal {!r} sum to {:g}; "
                "they must sum to 1".format(self, total))
        return _injection.MixtureProposal(
            [proposal.build(signature, model=model, detector=detector)
             for _, proposal in self.entries],
            [weight / total for weight, _ in self.entries])


def isotropic():
    """Propose a two-body final state, uniform in solid angle in the rest frame."""
    def build(signature, *, model, detector):
        return _injection.Isotropic2BodyProposal()

    return Proposal(build, label="isotropic")


def physical():
    """Propose the final state with the sampler of the interaction model itself.

    This is what a Vertex without `final_state` uses. Name it to give the
    model a share in a mixture.
    """
    def build(signature, *, model, detector):
        if isinstance(model, _interactions.Decay):
            return _injection.PhysicalDecayProposal(model, signature)
        if isinstance(model, _interactions.CrossSection):
            return _injection.PhysicalCrossSectionProposal(model, signature)
        raise TypeError(
            "physical(): model {!r} is neither a Decay nor a CrossSection".format(model))

    return Proposal(build, label="physical")
