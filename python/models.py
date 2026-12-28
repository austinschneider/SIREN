"""Base classes for interaction models written in Python.

A subclass of DecayModel or CrossSectionModel declares its particles and its
phase-space measure, and supplies three functions: the total width or cross
section, the differential one, and a sampler that follows the differential
one. The base class derives the signature methods, FinalStateProbability
(differential over total) and the topology from these.

The measure names the coordinates of the differential width or cross section.
It does not fix the distribution, so each model supplies its own
``sample(record, random)``.

A fixed fact about a model is a class attribute. Some values can depend on the
parameters of a model: threshold, partial_width and parent_width. Each of
these is a plain attribute or a method without arguments.
"""

import numpy as np

from . import interactions as _interactions
from . import dataclasses as _dataclasses
from . import injection as _injection
from . import particles as _particles
from ._validation import model_secondary_masses
from .errors import ConfigurationError

InteractionSignature = _dataclasses.InteractionSignature
InteractionRecord = _dataclasses.InteractionRecord
ParticleType = _dataclasses.ParticleType
PhaseSpaceTopology = _dataclasses.PhaseSpaceTopology
PhaseSpaceMeasure = _dataclasses.PhaseSpaceMeasure
PhaseSpaceMeasureType = _dataclasses.PhaseSpaceMeasureType

# Re-exported so that authors write measures as siren.Measure.SolidAngleRest().
Measure = PhaseSpaceMeasure


def _same_value(first, second):
    """Return True if two attribute values are equal; arrays are compared by element."""
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        return np.array_equal(first, second)
    try:
        return bool(first == second)
    except ValueError:
        # A list of arrays, for example, has no single truth value.
        return False


def _declared(value):
    """Return the value of a plain attribute or of a method without arguments."""
    return value() if callable(value) else value


class _PythonModel:
    """What DecayModel and CrossSectionModel share.

    It answers the questions of the C++ library about the final state from the
    attributes primary, target, secondaries and measure.
    """

    primary = None
    target = None
    secondaries = ()
    measure = None

    def equal(self, other):
        """Return True if `other` has the same class and equal instance attributes."""
        mine, theirs = vars(self), vars(other)
        return (type(self) is type(other) and mine.keys() == theirs.keys()
                and all(_same_value(mine[name], theirs[name]) for name in mine))

    def SecondaryMasses(self, secondary_types):
        """Return the daughter masses [GeV] from siren.particles; override for model parameters."""
        return [_particles.mass(ptype) for ptype in secondary_types]

    def _signature(self):
        signature = InteractionSignature()
        signature.primary_type = _particles.resolve(self.primary)
        signature.target_type = _particles.resolve(self.target)
        signature.secondary_types = [_particles.resolve(t) for t in self.secondaries]
        return signature

    def GetPossibleSignatures(self):
        return [self._signature()]

    def Measure(self):
        return PhaseSpaceMeasure.Unspecified() if self.measure is None else self.measure

    # A subclass may override GetPossibleSignatures to offer more targets.
    # Each of its signatures keeps the declared measure; no other has one.
    def TopologyForSignature(self, signature):
        if signature not in self.GetPossibleSignatures():
            return PhaseSpaceTopology.Unspecified
        return self._topology(len(signature.secondary_types))

    def MeasureForSignature(self, signature):
        if signature not in self.GetPossibleSignatures():
            return PhaseSpaceMeasure.Unspecified()
        return self.Measure()

    def DensityVariables(self):
        # The measure names the coordinates; SIREN reads no names from here.
        return []

    def SampleFinalState(self, record, random):
        self.sample(record, random)

    def sample(self, record, random):
        """Draw final-state kinematics with this model's physical density."""
        raise ConfigurationError(
            "%s must implement sample(record, random); a measure does not "
            "determine the sampling density" % type(self).__name__)


class DecayModel(_PythonModel, _interactions.Decay):
    """A decay written in Python.

    Class attributes:
        primary: the decaying particle (name, ParticleType or PDG code).
        secondaries: the final-state particles, in the order of the signature.
        measure: the coordinates of differential_width, for example
            Measure.SolidAngleRest().
        width_unit: "GeV", the unit of partial_width and parent_width.
        differential_width_unit: the unit of differential_width, GeV per unit
            of the measure: "GeV sr^-1" for Measure.SolidAngleRest().
            SIREN refuses another unit for either. A model that states none
            gives an UnstatedUnitWarning.

    Attributes, or methods without arguments:
        partial_width: width of this final state [GeV].
        parent_width: the inclusive width of the parent [GeV], including
            decays that no model describes. Zero if the model does not
            declare it (see docs/decay_accounting.md).

    Methods to supply:
        differential_width(record): the width per unit of the measure, for
            the kinematics in an InteractionRecord.
        sample(record, random): draw a final state with that density and
            write it to the CrossSectionDistributionRecord. An isotropic
            two-body decay can call self.sample_isotropic(record, random).

    One DecayModel is one decay channel, and partial_width is its width. Give
    one DecayModel per channel.

    Two instances are equal if they have the same class and the same
    instance attributes. Override ``equal`` to compare otherwise.
    """

    target = ParticleType.Decay  # the target type that marks a decay
    parent_width = 0.0  # GeV

    @staticmethod
    def _topology(daughters):
        return {2: PhaseSpaceTopology.Decay2Body,
                3: PhaseSpaceTopology.Decay3Body}.get(daughters, PhaseSpaceTopology.DecayNBody)

    def GetPossibleSignaturesFromParent(self, primary_type):
        return [self._signature()] if _particles.resolve(self.primary) == primary_type else []

    def _partial_width_value(self):
        return float(_declared(self.partial_width))

    def ParentDecayWidth(self, parent):
        if _particles.resolve(self.primary) != parent:
            return 0.0
        return float(_declared(self.parent_width))

    # SIREN asks for the widths with a record or with a particle type.
    def TotalDecayWidth(self, record_or_type):
        if isinstance(record_or_type, InteractionRecord):
            matches = record_or_type.signature == self._signature()
        else:
            matches = record_or_type == _particles.resolve(self.primary)
        return self._partial_width_value() if matches else 0.0

    def TotalDecayWidthAllFinalStates(self, record_or_type):
        if isinstance(record_or_type, InteractionRecord):
            record_or_type = record_or_type.signature.primary_type
        return self.TotalDecayWidth(record_or_type)

    def DifferentialDecayWidth(self, record):
        return float(self.differential_width(record))

    def FinalStateProbability(self, record):
        total = self._partial_width_value()
        if total <= 0.0:
            return 0.0
        return float(self.differential_width(record)) / total

    def sample_isotropic(self, record, random):
        """Sample a two-body decay uniformly in rest-frame solid angle."""
        if (len(self.secondaries) != 2
                or self.Measure().type != PhaseSpaceMeasureType.SolidAngleRest):
            raise ConfigurationError(
                "sample_isotropic requires a two-body SolidAngleRest decay")
        # A model called without a final-state proposal receives a record
        # whose lists of daughter masses and momenta are still empty.
        ir = record.record
        n = len(ir.signature.secondary_types)
        if len(ir.secondary_masses) != n:
            ir.secondary_masses = model_secondary_masses(self, ir.signature.secondary_types)
        if len(ir.secondary_momenta) != n:
            ir.secondary_momenta = [[0.0, 0.0, 0.0, 0.0]] * n
        _injection.Isotropic2BodyProposal().Sample(random, None, ir)
        for secondary, momentum, mass in zip(
                record.get_secondary_particle_records(), ir.secondary_momenta,
                ir.secondary_masses):
            secondary.four_momentum = momentum
            secondary.mass = mass

    # A subclass supplies these, and sample().
    def partial_width(self):
        """Return the width of this final state [GeV]; an attribute or a method."""
        raise NotImplementedError(
            "%s must give partial_width, as an attribute or a method"
            % type(self).__name__)

    def differential_width(self, record):
        """Return the width per unit of the measure at the kinematics of the record."""
        raise NotImplementedError(
            "%s must implement differential_width(record)"
            % type(self).__name__)


class CrossSectionModel(_PythonModel, _interactions.CrossSection):
    """A scattering process written in Python.

    Class attributes:
        primary, target: the incoming particle and the target.
        secondaries: the final-state particles, in the order of the signature.
        measure: the coordinates of differential_cross_section.
        cross_section_unit: "cm^2", the unit of total_cross_section.
        differential_cross_section_unit: the unit of
            differential_cross_section, cm^2 per unit of the measure:
            "cm^2 sr^-1" for Measure.SolidAngleRest(), "cm^2 GeV^-2" for
            Measure.Q2(). SIREN refuses another unit for either. A model that
            states none gives an UnstatedUnitWarning.

    Attributes, or methods without arguments:
        threshold: the interaction threshold [GeV], zero if not set.

    Methods to supply:
        total_cross_section(record): cross section [cm^2] for the initial
            state in an InteractionRecord.
        differential_cross_section(record): the cross section per unit of
            the measure.
        sample(record, random): draw a final state with that density and
            write it to the CrossSectionDistributionRecord.

    Two instances are equal if they have the same class and the same
    instance attributes. Override ``equal`` to compare otherwise.
    """

    threshold = 0.0  # GeV

    @staticmethod
    def _topology(daughters):
        return {2: PhaseSpaceTopology.Scatter2to2,
                3: PhaseSpaceTopology.Scatter2to3}.get(daughters, PhaseSpaceTopology.Unspecified)

    def GetPossiblePrimaries(self):
        return [_particles.resolve(self.primary)]

    def GetPossibleTargets(self):
        return [_particles.resolve(self.target)]

    def GetPossibleTargetsFromPrimary(self, primary_type):
        return self.GetPossibleTargets() if primary_type in self.GetPossiblePrimaries() else []

    def GetPossibleSignaturesFromParents(self, primary_type, target_type):
        signature = self._signature()
        matches = (signature.primary_type, signature.target_type) == (primary_type, target_type)
        return [signature] if matches else []

    def InteractionThreshold(self, record):
        return float(_declared(self.threshold))

    def TotalCrossSection(self, record):
        return float(self.total_cross_section(record))

    def DifferentialCrossSection(self, record):
        return float(self.differential_cross_section(record))

    def FinalStateProbability(self, record):
        total = float(self.total_cross_section(record))
        if total <= 0.0:
            return 0.0
        return float(self.differential_cross_section(record)) / total

    # A subclass supplies these, and sample().
    def total_cross_section(self, record):
        """Return the cross section [cm^2] for the initial state of the record."""
        raise NotImplementedError(
            "%s must implement total_cross_section(record)" % type(self).__name__)

    def differential_cross_section(self, record):
        """Return the cross section per unit of the measure at the kinematics of the record."""
        raise NotImplementedError(
            "%s must implement differential_cross_section(record)" % type(self).__name__)
