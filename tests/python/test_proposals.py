"""Proposals and mixtures: the coefficients, physical(), and the check of the measures.

The tests need no detector model and no data files.
"""

import pytest

siren = pytest.importorskip("siren")
proposals = pytest.importorskip("siren.proposals")


# ------------------------------------------------------------------ #
#  Helpers                                                             #
# ------------------------------------------------------------------ #


def _scatter_signature():
    sig = siren.dataclasses.InteractionSignature()
    sig.primary_type = siren.particles.NuMu
    sig.target_type = siren.dataclasses.ParticleType.O16Nucleus
    sig.secondary_types = [siren.particles.NuMu, siren.dataclasses.ParticleType.O16Nucleus]
    return sig


def coefficients(mixture):
    return [weight for weight, _ in mixture.entries]


# ------------------------------------------------------------------ #
#  The coefficients of a mixture                                       #
# ------------------------------------------------------------------ #

class TestCoefficients:

    def test_a_sum_keeps_the_coefficients(self):
        a, b, c = proposals.isotropic(), proposals.isotropic(), proposals.physical()
        assert coefficients(0.3 * a + 0.7 * b) == [0.3, 0.7]
        assert coefficients(a * 3.0 + b) == [3.0, 1.0]
        assert coefficients(0.5 * a + 0.5 * b + c) == [0.5, 0.5, 1.0]
        assert coefficients(c + (0.5 * a + 0.5 * b)) == [1.0, 0.5, 0.5]
        assert [proposal for _, proposal in (0.3 * a + 0.7 * c).entries] == [a, c]

    def test_a_term_may_have_no_share(self):
        mixture = 0.0 * proposals.isotropic() + 1.0 * proposals.isotropic()
        assert list(mixture._compile(_scatter_signature(), model=None).weights) == [0.0, 1.0]

    def test_empty_mixture_rejected(self):
        with pytest.raises(ValueError):
            proposals.Mixture([])

    def test_negative_weight_rejected(self):
        with pytest.raises(ValueError):
            proposals.Mixture([(-0.5, proposals.isotropic()),
                               (1.5, proposals.isotropic())])

    def test_nonfinite_weight_rejected(self):
        with pytest.raises(ValueError):
            proposals.Mixture([(float("nan"), proposals.isotropic())])
        with pytest.raises(ValueError):
            proposals.Mixture([(float("inf"), proposals.isotropic())])


# ------------------------------------------------------------------ #
#  physical() late binding                                             #
# ------------------------------------------------------------------ #

class TestPhysical:

    def test_physical_routes_cross_section(self):
        sig = _scatter_signature()
        xs = siren.interactions.DummyCrossSection()
        ch = proposals.physical()
        built = ch.build(sig, model=xs, detector=None)
        assert isinstance(built, siren.injection.PhysicalCrossSectionProposal)

    def test_physical_compiles_via_mixture(self):
        sig = _scatter_signature()
        xs = siren.interactions.DummyCrossSection()
        mix = proposals.Mixture([(1.0, proposals.physical())])
        mcps = mix._compile(sig, model=xs)
        assert isinstance(mcps.proposals[0], siren.injection.PhysicalCrossSectionProposal)


class TestProducts:

    def test_scaled_mixture_composition_splits_shares(self):
        """p * mix_a + q * channel gives each sub-channel its share of the total."""
        composed = (0.3 * (0.5 * proposals.isotropic() + 0.5 * proposals.isotropic())
                    + 0.7 * proposals.isotropic())
        assert coefficients(composed) == pytest.approx([0.15, 0.15, 0.7])

    def test_coefficient_of_a_sum_applies_to_each_term(self):
        composed = (0.3 * (proposals.isotropic() + proposals.isotropic())
                    + 0.7 * proposals.isotropic())
        assert coefficients(composed) == pytest.approx([0.3, 0.3, 0.7])


class TestCoefficientsSumToOne:

    def test_coefficients_that_do_not_sum_to_one_are_refused(self):
        sig = _scatter_signature()
        xs = siren.interactions.DummyCrossSection()
        for proposal in (0.3 * proposals.physical() + 0.3 * proposals.physical(),
                         proposals.physical() + proposals.physical(),
                         proposals.Mixture([(0.5, proposals.physical())])):
            with pytest.raises(ValueError, match="must sum to 1"):
                proposal._compile(sig, model=xs)

    def test_coefficients_that_sum_to_one_compile(self):
        sig = _scatter_signature()
        xs = siren.interactions.DummyCrossSection()
        mixture = 0.3 * proposals.physical() + 0.7 * proposals.physical()
        assert list(mixture._compile(sig, model=xs).weights) == pytest.approx([0.3, 0.7])

    def test_repr_shows_the_coefficients(self):
        assert repr(proposals.isotropic()) == "isotropic"
        assert repr(0.5 * proposals.isotropic()) == "0.5 * isotropic"
        assert repr(0.3 * proposals.isotropic() + 0.7 * proposals.physical()) == (
            "0.3 * isotropic + 0.7 * physical")
