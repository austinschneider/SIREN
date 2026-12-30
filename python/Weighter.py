from . import utilities as _utilities
from . import dataclasses as _dataclasses
from . import interactions as _interactions
from . import injection as _injection
from . import particles as _particles
from . import errors as _errors
from . import report as _report
from .Injector import Injector as _PyInjector, _copy_state, _models
from .errors import ConfigurationError
from ._validation import (
    audit_overrides, python_subclass_offenders, validate_reweighting_compatibility,
    validate_creation_position)

import math
import pickle
import warnings
from numbers import Real
from types import MappingProxyType
from typing import Callable, List, Tuple, Union

import numpy as np

_Injector = _injection._Injector
_Weighter = _injection._Weighter

CrossSection = _interactions.CrossSection
Decay = _interactions.Decay
InteractionTree = _dataclasses.InteractionTree
EventFactor = Callable[[InteractionTree], float]


def _checked_weight(value, label):
    """Return a weight or a factor as a float, checked to be finite and not negative."""
    try:
        weight = float(value) if isinstance(value, Real) and value >= 0 else math.nan
    except OverflowError:
        weight = math.inf
    if not math.isfinite(weight):
        raise _utilities.WeightCalculationError(
            "{} must be a finite number that is not negative, got {!r}".format(label, value))
    return weight


def _same_models(first, second):
    """Return True if two lists hold equal interaction models, in any order."""
    unmatched = list(second)
    for model in first:
        for position, other in enumerate(unmatched):
            if model == other:
                del unmatched[position]
                break
        else:
            return False
    return not unmatched


def _by_particle_type(mapping, name):
    """Return {ParticleType: value} for a dictionary keyed by particle names, types or PDG codes."""
    resolved = {}
    for particle, value in mapping.items():
        particle_type = _particles.resolve(particle)
        if particle_type in resolved:
            raise ConfigurationError(
                "{} names {} more than once".format(name, particle_type.name))
        resolved[particle_type] = value
    return resolved


class Weighter:
    """Calculates the weight of an event.

    The weight is the physical probability density of the event, divided by the
    generation density of the injectors summed over their attempts. The
    injectors state the generation side. The physical side, which is the flux
    and the interaction models of nature, is stated at this object.

    ``weighter(tree)`` includes the optional ``event_factor``, and
    ``explain(tree)`` gives that weight with all of its factors.
    ``interaction_probabilities`` and ``survival_probabilities`` give single
    factors for one injector. ``engine`` is the C++ weighter, which does not
    apply ``event_factor``.
    """

    # Defaults for a pickle that has no event_factor.
    __event_factor = None
    __event_factors = ()

    def __init__(self, injectors=None, *,
                 physical_distributions=None, physical_interactions=None,
                 event_factor=None, detector=None,
                 detector_model=None, primary_type=None, primary_interactions=None,
                 primary_physical_distributions=None, secondary_interactions=None,
                 secondary_physical_distributions=None):
        """Give the injectors and the physical side of the weight.

            weighter = Weighter(
                injector,
                physical_distributions=[spectrum, direction, normalization])
            weighter = Weighter(
                [low_energy, high_energy], physical_distributions=flux)

        The injectors say how the events were generated. The physical side
        says what nature does. It is stated here and nowhere else, so the
        same events can be weighted again with another physical side.

        Args:
            injectors: The injector that generated the events, or a list of
                injectors.
            physical_distributions: The distributions of the primary particle
                in nature, for example the spectrum, the angular distribution
                and the normalization of a flux. Default: none. The weight
                then contains no flux.
            physical_interactions: ``{particle: models}`` for each particle
                type whose physical models differ from the models that
                generated it. The entry applies to the primary and to a
                secondary of that type. Default: the models of the injectors.
            event_factor: A function, or a list of functions, ``f(tree)``.
                Each multiplies the weight of the whole tree, for example by
                a ratio of two physical densities that are correlated between
                vertices. It must return a finite number that is not negative
                and must not change the tree.
            detector: The detector model for the weight. Default: the
                detector of the injectors.

        The primary type, the detector and the models that are not given are
        read from the injectors. If two injectors state different primary
        types, the weighter raises ConfigurationError. It does the same for
        different detectors, unless ``detector`` says which to use, and for
        different models of one particle type, unless ``physical_interactions``
        does. The models of a type can differ between two injectors, or
        between the primary and a secondary of one injector.

        The configuration is fixed here; only ``event_factor`` can be set
        later. The older keywords give a DeprecationWarning:
        ``detector_model`` is ``detector``, ``primary_physical_distributions``
        is ``physical_distributions``, and ``primary_interactions`` and
        ``secondary_interactions`` are the entries of
        ``physical_interactions`` for the primary type and for each secondary
        type. ``primary_type`` must be the primary type of the injectors.
        ``secondary_physical_distributions`` has no newer name.
        """
        if not isinstance(injectors, (list, tuple)):
            injectors = [injectors]
        injectors = list(injectors)
        if not injectors or not all(
                isinstance(injector, (_Injector, _PyInjector)) for injector in injectors):
            raise TypeError("Weighter needs an Injector or a list of Injectors: "
                            "Weighter(injector, physical_distributions=[...]). "
                            "All arguments are given here, not set as attributes later; "
                            "see docs/injector_keyword_form.md in the SIREN repository.")
        engines = [injector.engine if isinstance(injector, _PyInjector) else injector
                   for injector in injectors]

        # 1. The older keywords that have a newer name.
        older = [name for name, value in (
            ("detector_model", detector_model),
            ("primary_type", primary_type),
            ("primary_interactions", primary_interactions),
            ("primary_physical_distributions", primary_physical_distributions),
            ("secondary_interactions", secondary_interactions),
            ("secondary_physical_distributions", secondary_physical_distributions),
        ) if value is not None]
        if older:
            warnings.warn(
                "{} of Weighter are older keywords; give detector=, "
                "physical_distributions= and physical_interactions=".format(", ".join(older)),
                DeprecationWarning, stacklevel=2)
        if detector_model is not None:
            if detector is not None:
                raise TypeError("Give detector= or detector_model=, not both")
            detector = detector_model
        if primary_physical_distributions is not None:
            if physical_distributions is not None:
                raise TypeError(
                    "Give physical_distributions= or primary_physical_distributions=, not both")
            physical_distributions = primary_physical_distributions
        if physical_interactions is not None and (
                primary_interactions is not None or secondary_interactions is not None):
            raise TypeError(
                "Give physical_interactions= or primary_interactions=/"
                "secondary_interactions=, not both")

        # 2. What the injectors state: the primary type, the models of each
        # particle type, and the detector. The first vertex of a particle type
        # gives its models. `differing` collects the types for which another
        # vertex, of the same injector or of a later one, has other models.
        injected_type = engines[0].GetPrimaryProcess().primary_type
        models = {}
        secondary_types = []
        differing = set()
        for engine in engines:
            primary = engine.GetPrimaryProcess()
            if primary.primary_type != injected_type:
                raise ConfigurationError(
                    "The injectors state different primary types. One weighter "
                    "has one primary type.")
            secondaries = engine.GetSecondaryProcessMap()
            secondary_types.extend(
                ptype for ptype in secondaries if ptype not in secondary_types)
            for particle_type, process in [(injected_type, primary), *secondaries.items()]:
                known = models.setdefault(particle_type, _models(process))
                if not _same_models(_models(process), known):
                    differing.add(particle_type)
            if detector is None:
                reference, other = engines[0].GetDetectorModel(), engine.GetDetectorModel()
                if other is not reference and not other == reference:
                    raise ConfigurationError(
                        "The injectors have different detector models. Give detector= "
                        "to say which detector the weight uses.")
        if detector is None:
            detector = engines[0].GetDetectorModel()

        # 3. The older keywords for the models, as entries of physical_interactions.
        if primary_type is not None and _particles.resolve(primary_type) != injected_type:
            raise ConfigurationError(
                "primary_type is {}, but the injectors generate {}".format(
                    _particles.resolve(primary_type).name, injected_type.name))
        if primary_interactions is not None or secondary_interactions is not None:
            physical_interactions = _by_particle_type(
                secondary_interactions or {}, "secondary_interactions")
            if primary_interactions is not None:
                stated = physical_interactions.setdefault(injected_type, primary_interactions)
                if not _same_models(list(stated), list(primary_interactions)):
                    raise ConfigurationError(
                        "primary_interactions and secondary_interactions give different "
                        "models for {}. One list of models describes a particle "
                        "type.".format(injected_type.name))

        # 4. An entry of physical_interactions replaces the models of the
        # particle type it names, for the primary and for a secondary of that type.
        for named_type, stated in _by_particle_type(
                physical_interactions or {}, "physical_interactions").items():
            stated = list(stated) if isinstance(stated, (list, tuple)) else [stated]
            if not stated or not all(isinstance(model, (CrossSection, Decay)) for model in stated):
                raise TypeError(
                    "physical_interactions[{!r}] must be a Decay, a CrossSection or a "
                    "list of them that is not empty".format(named_type.name))
            audit_overrides(stated)
            if named_type not in models:
                raise ConfigurationError(
                    "physical_interactions names {!r}, which is not a particle type of "
                    "the injectors".format(named_type.name))
            models[named_type] = stated
            differing.discard(named_type)
        if differing:
            raise ConfigurationError(
                "The vertices of the injectors state different interaction models for {}. "
                "The weight has one list of models for a particle type: give "
                "physical_interactions={{particle: models}} to say which.".format(
                    ", ".join(sorted(ptype.name for ptype in differing))))

        self.__injectors = injectors
        self.__detector_model = detector
        self.__primary_type = injected_type
        # One list of models for each particle type, whether it is the primary
        # or a secondary. The C++ weighter takes a process for each of the two.
        self.__physical_interactions = models
        self.__secondary_types = secondary_types
        self.__primary_physical_distributions = list(physical_distributions or [])
        self.__secondary_physical_distributions = _by_particle_type(
            secondary_physical_distributions or {}, "secondary_physical_distributions")
        self.event_factor = event_factor
        self.__weighter = self._build()

    def __setattr__(self, name, value):
        # A name that the class does not have would be stored and never read.
        # A subclass may have attributes of its own.
        if (type(self) is Weighter and not name.startswith("_")
                and not hasattr(Weighter, name)):
            raise AttributeError(
                "Weighter has no attribute {!r}. Its configuration is given to the "
                "constructor; only event_factor can be set later.".format(name))
        super().__setattr__(name, value)

    @property
    def event_factor(self) -> Union[None, EventFactor, Tuple[EventFactor, ...]]:
        """The function that multiplies the weight of a tree, a tuple of them, or None.

        It can be set to a function, a list of functions or None. The list is
        read when it is set; a later change to it does not change the weighter.

        siren.save and pickle keep a function or a callable object of an
        importable module; a lambda function cannot be kept. A shallow copy shares
        the functions, and a deep copy copies them.
        """
        return self.__event_factor

    @event_factor.setter
    def event_factor(self, factor):
        if factor is None:
            factors = ()
        elif isinstance(factor, (list, tuple)):
            factors = factor = tuple(factor)
        else:
            factors = (factor,)
        if not all(callable(f) for f in factors):
            raise TypeError("event_factor must be a function, a list of functions, or None")
        self.__event_factor = factor    # as given; a list is kept as a tuple
        self.__event_factors = factors  # always a tuple

    # The configuration, as given or as read from the injectors. These return
    # tuples and a read-only dictionary; the older names further down return
    # new lists and dictionaries. Neither changes the weighter.
    @property
    def injectors(self):
        """The injectors, as a tuple. A pickle of an earlier version has none."""
        return tuple(self.__injectors or ())

    @property
    def detector(self):
        """The detector model of the weight."""
        return self.__detector_model

    @property
    def physical_distributions(self):
        """The distributions of the primary in nature: the flux. A tuple."""
        return tuple(self.__primary_physical_distributions)

    @property
    def physical_interactions(self):
        """The models of nature, as a read-only ``{particle type: models}``.

        It has an entry for each particle type of the injectors, also for the
        types that were not given to the constructor. The models of a type are
        a tuple.
        """
        return MappingProxyType({particle_type: tuple(models) for particle_type, models
                                 in self.__physical_interactions.items()})

    # The same configuration under the older names, as new lists and dictionaries.
    @property
    def detector_model(self):
        """The older name of detector."""
        return self.__detector_model

    @property
    def primary_type(self):
        """The particle type of the primary."""
        return self.__primary_type

    @property
    def primary_interactions(self):
        """The entry of physical_interactions for the primary type, as a new list."""
        return list(self.__physical_interactions[self.__primary_type])

    @property
    def primary_physical_distributions(self):
        """The older name of physical_distributions, as a new list."""
        return list(self.__primary_physical_distributions)

    @property
    def secondary_interactions(self):
        """The entries of physical_interactions for the secondary types, as a new dictionary."""
        return {particle_type: list(self.__physical_interactions[particle_type])
                for particle_type in self.__secondary_types}

    @property
    def secondary_physical_distributions(self):
        """Physical distributions of each secondary type, as a new dictionary; normally empty."""
        return {ptype: list(distributions) for ptype, distributions
                in self.__secondary_physical_distributions.items()}

    def __call__(self, interaction_tree: InteractionTree) -> float:
        """Calculate the weight of an event, including ``event_factor`` if there is one.

        Args:
            interaction_tree: The InteractionTree to weight.

        Returns:
            The weight, as a float.
        """
        weight = _checked_weight(self.engine.EventWeight(interaction_tree), "event weight")
        return self._times_event_factors(weight, interaction_tree)[0]

    def _times_event_factors(self, weight, interaction_tree):
        """Return the weight times each event factor, and the product of the factors."""
        product = 1.0
        for function in self.__event_factors:
            factor = _checked_weight(function(interaction_tree), "event factor")
            weight *= factor
            product *= factor
        # The product of finite numbers can still overflow.
        return _checked_weight(weight, "event weight times event factor"), product

    def event_weight(self, interaction_tree: InteractionTree) -> float:
        """Calculate the weight of an event; the same as ``weighter(tree)``."""
        return self(interaction_tree)

    def weight_all(self, events) -> "np.ndarray":
        """Calculate the weight of each event with ``self(event)``.

        Args:
            events: A list of InteractionTree objects.

        Returns:
            A numpy.ndarray with one weight per event.

        Raises:
            WeightCalculationError: A weight is not usable. The error holds the event
                and its index, ``event_index``, which starts at zero.
        """
        weights = []
        for index, event in enumerate(events):
            try:
                # A subclass may return a value of its own, so it is checked here.
                weights.append(_checked_weight(self(event), "event weight"))
            except _utilities.WeightCalculationError as exc:
                error = _utilities.WeightCalculationError(
                    "Event {}: {}".format(index, exc))
                error.event_index = index
                error.event = event
                raise error from exc
        return np.array(weights, dtype=float)

    def explain(self, interaction_tree: InteractionTree) -> _report.WeightBreakdown:
        """Return the weight of an event with its factors.

        ``print(weighter.explain(tree))`` gives a table: for each injector and
        each vertex, the generation and the physical densities with their units.
        ``total`` is the weight that ``weighter(tree)`` returns, ``base_total``
        the weight before ``event_factor``, and ``vertices`` the factors of each
        vertex. Where ``weighter(tree)`` would raise WeightCalculationError,
        ``total`` is NaN, and the flags of a vertex or of the breakdown name
        the cause. An error that an event factor raises itself is not caught.
        """
        breakdown = _report.WeightBreakdown(
            self.engine.EventWeightWithBreakdown(interaction_tree))
        # An event factor is evaluated for a weight of zero, as in weighter(tree).
        if self.__event_factors and not math.isnan(breakdown.base_total):
            try:
                breakdown.total, breakdown.event_factor = self._times_event_factors(
                    breakdown.base_total, interaction_tree)
            except _utilities.WeightCalculationError as error:
                breakdown.total = math.nan
                breakdown.flags.append(str(error))
        return breakdown

    def interaction_probabilities(self, interaction_tree: InteractionTree, i_inj: int = 0) -> List[float]:
        """Return the probability to interact in the injection region, for each vertex.

        This is the probability that the particle interacts or decays between the
        injection bounds of one injector. It does not contain the survival from the
        creation point to the first bound, which ``survival_probabilities`` gives.

        Args:
            interaction_tree: The InteractionTree to evaluate.
            i_inj: The index of the injector in ``injectors``.

        Returns:
            A list with one probability per vertex, in the order of the tree.
        """
        return list(self.engine.GetInteractionProbabilities(interaction_tree, i_inj))

    def survival_probabilities(self, interaction_tree: InteractionTree, i_inj: int = 0) -> List[float]:
        """Return the probability to reach the injection region, for each vertex.

        This is the probability exp(-depth) that the particle neither interacts nor
        decays between its creation point and the first injection bound of one
        injector. The default weighting mode, ``PropagatedFromCreation()``, already
        includes this factor in the event weight. Do not multiply by it again.

        Args:
            interaction_tree: The InteractionTree to evaluate.
            i_inj: The index of the injector in ``injectors``.

        Returns:
            A list with one probability per vertex, in the order of the tree.

        Raises:
            RuntimeError: The depth is negative or NaN, which comes from a negative or
                NaN cross section or decay width.
        """
        return list(self.engine.GetSurvivalProbabilities(interaction_tree, i_inj))

    def __getstate__(self):
        # A pickle stores a function or a callable object of an importable
        # module. Check each factor here, so that the error names event_factor.
        for factor in self.__event_factors:
            try:
                pickle.dumps(factor)
            except Exception as error:
                raise _errors.NotSerializableError(
                    "event_factor {!r} cannot be pickled ({}: {}). Define it with def "
                    "in an importable module.".format(factor, type(error).__name__, error),
                    offenders=["event_factor"]) from error
        engine = self.engine
        self._guard_serializable()
        return ("siren.Weighter", 1, {
            "engine": engine.__getstate__(),
            # The attributes of a subclass. The C++ weighter holds the rest.
            "python": {key: value for key, value in self.__dict__.items()
                       if not key.startswith("_Weighter__")},
            "event_factor": self.__event_factor,
        })

    def __setstate__(self, state):
        # A pickle written by an earlier version is the attribute dictionary.
        if isinstance(state, dict):
            self.__dict__.update(state)
            return
        tag, version, state = state
        if tag != "siren.Weighter" or version != 1:
            raise ValueError("Unsupported Weighter pickle state")
        self.__weighter = _Weighter.__new__(_Weighter)
        self.__weighter.__setstate__(state["engine"])
        # The configuration, read back from the C++ weighter.
        self.__injectors = list(self.__weighter.GetInjectors())
        self.__detector_model = self.__weighter.GetDetectorModel()
        primary = self.__weighter.GetPrimaryPhysicalProcess()
        secondaries = self.__weighter.GetSecondaryPhysicalProcesses()
        self.__primary_type = primary.primary_type
        self.__physical_interactions = {
            process.primary_type: _models(process) for process in [*secondaries, primary]}
        self.__secondary_types = [process.primary_type for process in secondaries]
        self.__primary_physical_distributions = list(primary.distributions)
        self.__secondary_physical_distributions = {
            process.primary_type: list(process.distributions) for process in secondaries}
        self.__dict__.update(state["python"])
        self.event_factor = state.get("event_factor")

    # copy.copy shares the C++ weighter and skips the save check.
    # copy.deepcopy goes through the pickle and has its limits.
    def __copy__(self):
        return _copy_state(self)

    def _guard_serializable(self):
        """Raise NotSerializableError for what the pickle of a weighter cannot hold."""
        offenders = []
        for injector in self.__injectors:
            if isinstance(injector, _PyInjector):
                try:
                    injector._guard_serializable()
                except _errors.NotSerializableError as exc:
                    offenders.extend("injector: " + o for o in exc.offenders)
        offenders.extend(python_subclass_offenders(
            self.primary_interactions, self.primary_physical_distributions,
            self.secondary_interactions, self.secondary_physical_distributions))
        if offenders:
            raise _errors.NotSerializableError(
                "this weighter cannot be saved without silently changing "
                "physics on reload:\n  - " + "\n  - ".join(offenders),
                offenders=offenders)


    @property
    def weight_unit(self) -> _injection.WeightUnit:
        """The unit of the weights, as a ``siren.injection.WeightUnit``.

        ``unit`` is the unit in m, GeV and sr, as text: ``"1"`` is a number of
        events and ``"m^2"`` an area. A unit such as ``"s^-1"`` from a flux per
        second is kept. ``unstated`` names each value that states no unit, and
        ``notes`` the cases in which the unit does not hold for every event.
        ``str()`` gives one line: the unit, the units in which SIREN takes the
        interaction models, "cross sections in cm^2, decay widths in GeV", and
        the values without a unit. ``event_factor`` is not included.
        """
        return self.engine.GetWeightUnit()

    @property
    def engine(self) -> _Weighter:
        """The C++ weighter, which does not apply the Python ``event_factor``."""
        return self.__weighter

    def _build(self):
        """Check the configuration and return the C++ weighter. Called by the constructor."""
        engines = [injector.engine if isinstance(injector, _PyInjector) else injector
                   for injector in self.__injectors]

        # 1. The generation side of each injector must cover the physical side.
        for engine in engines:
            primary = engine.GetPrimaryProcess()
            validate_creation_position(primary, is_primary=True)
            for process in engine.GetSecondaryProcessMap().values():
                validate_creation_position(process, is_primary=False)
            validate_reweighting_compatibility(
                primary.distributions, self.__primary_physical_distributions,
                compute_position_probability=primary.weighting_mode.compute_position_probability)

        # 2. A secondary has no source of its own: its position and final state
        # are weighted from its parent and from the physical models.
        stated = sorted(ptype.name for ptype, distributions
                        in self.__secondary_physical_distributions.items() if distributions)
        if stated:
            warnings.warn(
                "secondary_physical_distributions is not empty for {}. The position "
                "and the final state of a secondary are already in the weight; each "
                "distribution in this list multiplies the weight of the vertex once "
                "more.".format(", ".join(stated)), RuntimeWarning, stacklevel=3)

        # 3. One C++ physical process per particle type, then the C++ weighter.
        def physical_process(particle_type, distributions):
            process = _injection.PhysicalProcess(
                particle_type, _interactions.InteractionCollection(
                    particle_type, self.__physical_interactions[particle_type]))
            process.distributions = distributions
            return process

        weighter = _Weighter(
            engines, self.__detector_model,
            physical_process(self.__primary_type, self.__primary_physical_distributions),
            [physical_process(particle_type,
                              self.__secondary_physical_distributions.get(particle_type, []))
             for particle_type in self.__secondary_types])

        # 4. Warn about values without a stated unit.
        unit = weighter.GetWeightUnit()
        if unit.unstated:
            warnings.warn(
                "No unit is stated for: {}. The unit of the weights without these "
                "is: {}. {}".format(", ".join(unit.unstated), unit.unit,
                                    _errors.UnstatedUnitWarning.explanation),
                _errors.UnstatedUnitWarning, stacklevel=3)
        for note in unit.notes:
            warnings.warn(
                "The unit of the weights is not the same for every event: {}.".format(note),
                _errors.UnstatedUnitWarning, stacklevel=3)
        return weighter
