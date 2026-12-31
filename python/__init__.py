from ._native import reject_standalone_runtime as _reject_standalone_runtime
_reject_standalone_runtime()
del _reject_standalone_runtime

from . import utilities
from . import math
from . import dataclasses
from . import geometry
from . import detector
from . import interactions
from . import distributions
from . import injection
# siren.hepmc3 (HepMC3 output) is imported lazily where used rather than here,
# so importing siren does not require HepMC3 to be present.

from . import _util
from . import resources
from . import visualization

# Intropspect package version
import sys
if sys.version_info >= (3, 8):
    from importlib import metadata
else:
    import importlib_metadata as metadata
__version__ = metadata.version(__package__)
del sys
del metadata

# set up some public-facing utilities functions
utilities.get_resource_package_dir = _util.resource_package_dir
utilities.get_detector_model_path = _util.get_detector_model_path
utilities.get_processes_model_path = _util.get_processes_model_path
utilities.get_flux_model_path = _util.get_flux_model_path
utilities.load_flux = _util.load_flux
utilities.load_detector = _util.load_detector
utilities.load_processes = _util.load_processes
utilities.get_fiducial_volume = _util.get_fiducial_volume
utilities.save_events = _util.SaveEvents
utilities.load_events = _util.LoadEvents
utilities.load_events_from_hepmc3 = _util.LoadEventsFromHepMC3
utilities.convert_siren_events_to_hepmc3 = _util.convert_siren_events_to_hepmc3
utilities.combine_and_export_hepmc3 = _util.combine_and_export_hepmc3

# Override the Injector with the python wrapper
injection._Injector = injection.Injector
# Rename the C++ class so pickle finds it under the name it is exported as.
injection._Injector.__name__ = injection._Injector.__qualname__ = "_Injector"
del injection.Injector
from . import Injector
injection.Injector = Injector.Injector
del Injector

# Override the Weighter with the python wrapper
injection._Weighter = injection.Weighter
# Rename the C++ class so pickle finds it under the name it is exported as.
injection._Weighter.__name__ = injection._Weighter.__qualname__ = "_Weighter"
del injection.Weighter
from . import Weighter
injection.Weighter = Weighter.Weighter
del Weighter

dataclasses.Particle.ParticleType = dataclasses.ParticleType


# The bindings define equality of models, which removes their hash. Equal
# models have the same class, so the class is a valid hash; it lets a model be
# the key of a dictionary, as in Vertex(final_state={model: proposal}).
def _hash_by_class(self):
    return hash(type(self))


for _model_class in vars(interactions).values():
    if isinstance(_model_class, type) and issubclass(_model_class, interactions.Interaction):
        _model_class.__hash__ = _hash_by_class
del _model_class

# SIREN's DarkNews processes follow the decay-rate conventions of DarkNews 1.1.0.
DARKNEWS_REQUIRED = "1.1.0"


def darknews_version():
    """The installed DarkNews version, or None if SIREN cannot use it: DarkNews is
    missing, older than DARKNEWS_REQUIRED, or lacks the interfaces SIREN uses.
    SIREN's DarkNews processes are then not available."""
    try:
        import DarkNews
    except ImportError:
        print("WARNING: DarkNews is not installed; SIREN's DarkNews processes are not available")
        return None
    try:
        too_old = _util.tokenize_version(DarkNews.__version__) < _util.tokenize_version(DARKNEWS_REQUIRED)
    except (KeyError, ValueError, TypeError):
        print("WARNING: cannot read the DarkNews version %r; SIREN's DarkNews processes are not available"
              % DarkNews.__version__)
        return None
    if too_old:
        print("WARNING: SIREN's DarkNews processes need DarkNews %s or newer; DarkNews %s is installed"
              % (DARKNEWS_REQUIRED, DarkNews.__version__))
        return None
    try:
        from DarkNews import phase_space  # noqa: F401
        from DarkNews.nuclear_tools import NuclearTarget  # noqa: F401
        from DarkNews.integrands import get_decay_momenta_from_vegas_samples  # noqa: F401
    except ImportError as exc:
        print("WARNING: DarkNews %s lacks an interface SIREN uses (%s); SIREN's DarkNews processes are "
              "not available" % (DarkNews.__version__, exc))
        return None
    return _util.normalize_version(DarkNews.__version__)
utilities.darknews_version = darknews_version


# Short names in siren.distributions for the distributions that a script
# constructs: the long name without "PositionDistribution" or "Distribution".
# The base classes, such as VertexPositionDistribution, have their long names
# only. tests/python/test_package_import.py checks that this list is complete.
distributions.ColumnDepth = distributions.ColumnDepthPositionDistribution
distributions.CylinderVolume = distributions.CylinderVolumePositionDistribution
distributions.DecayRange = distributions.DecayRangePositionDistribution
distributions.FixedTarget = distributions.FixedTargetPositionDistribution
distributions.FixedTargetArea = distributions.FixedTargetAreaDistribution
distributions.PiDARNuE = distributions.PiDARNuEDistribution
distributions.PointSource = distributions.PointSourcePositionDistribution
distributions.PrimaryBoundedVertex = distributions.PrimaryBoundedVertexDistribution
distributions.PrimaryExternal = distributions.PrimaryExternalDistribution
distributions.PrimaryNeutrinoHelicity = distributions.PrimaryNeutrinoHelicityDistribution
distributions.PrimaryPhysicalVertex = distributions.PrimaryPhysicalVertexDistribution
distributions.Range = distributions.RangePositionDistribution
distributions.SecondaryBoundedVertex = distributions.SecondaryBoundedVertexDistribution
distributions.SecondaryDecayRange = distributions.SecondaryDecayRangePositionDistribution
distributions.SecondaryPhysicalVertex = distributions.SecondaryPhysicalVertexDistribution
distributions.SphereVolume = distributions.SphereVolumePositionDistribution
distributions.Tabulated2DFlux = distributions.Tabulated2DFluxDistribution
distributions.TabulatedFlux = distributions.TabulatedFluxDistribution

# The names that a script needs at the top level. The families of classes
# stay in their modules: siren.distributions, siren.interactions,
# siren.dataclasses.PhaseSpaceTopology. The three weighting modes are an
# exception, since every Vertex that states its weighting uses one.
from . import errors, particles, proposals, expand, closure
from .vertex import Vertex
from .models import DecayModel, CrossSectionModel, Measure
from .saving import save, load
Injector = injection.Injector
Weighter = injection.Weighter
# The weighting modes of a Vertex: siren.Fixed() for siren.injection.
# VertexWeightingMode.Fixed(), and so on.
Fixed = injection.VertexWeightingMode.Fixed
Propagated = injection.VertexWeightingMode.Propagated
PropagatedFromCreation = injection.VertexWeightingMode.PropagatedFromCreation
load_flux = _util.load_flux
load_detector = _util.load_detector
load_processes = _util.load_processes
# Events as files. siren.save and siren.load are for injectors and weighters.
save_events = _util.SaveEvents
load_events = _util.LoadEvents
