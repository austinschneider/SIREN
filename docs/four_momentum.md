# Four-momentum values

C++ code that samples or evaluates a final state, such as a
[final-state proposal](final_state_proposals.md#writing-a-new-proposal), can
work with four-momenta through the class `siren::math::FourMomentum`, declared
in `SIREN/math/FourMomentum.h`. The components are (E, p_x, p_y, p_z) in GeV,
with the metric (+, -, -, -). This page describes the C++ class; the last
section gives its Python form.

## Two kinds of four-momentum

A four-momentum is built in one of two ways, and the choice decides what can
be done with it.

- `FourMomentum::FromMass(mass, three_momentum)` describes a particle of known
  mass. The energy follows from the mass and the momentum, so the particle is
  exactly on its mass shell. Such a four-momentum can be boosted, and it can
  define the frame of a boost.
- `FourMomentum::FromComponents({E, px, py, pz})` keeps four numbers as they
  are. Use it for a momentum transfer, which need not be timelike. A sum or a
  difference of two four-momenta is of this kind as well. It has no known mass
  and cannot be boosted.

The mass of the first kind is the one supplied. The mass of the second kind is
computed from E^2 - p^2, which loses precision for a fast, light particle. This
is the reason a boost requires the first kind.

## Reading and writing a record

`InteractionRecord` returns its momenta with `PrimaryFourMomentum()` and
`SecondaryFourMomentum(i)`, and stores one with
`SetSecondaryFourMomentum(i, momentum)`. The values it returns are of the
second kind, because they are the four components as stored. For a boost, use
`OnShellPrimaryFourMomentum()` and `OnShellSecondaryFourMomentum(i)`: they
return the first kind, the three-momentum of the record with the energy set
by the recorded mass.

The example places the first daughter of a two-body decay. `rest_momentum` is
the three-momentum of the daughter in the rest frame of the parent, a
`siren::math::Vector3D`.

```cpp
#include "SIREN/dataclasses/InteractionRecord.h"
#include "SIREN/math/FourMomentum.h"
using siren::math::FourMomentum;

// The parent on its mass shell.
FourMomentum parent = record.OnShellPrimaryFourMomentum();

// The daughter in the parent rest frame, then in the laboratory frame.
FourMomentum daughter = FourMomentum::FromMass(daughter_mass, rest_momentum);
record.SetSecondaryFourMomentum(0, daughter.BoostToLab(parent));
```

## Other operations

- `BoostToLab(frame)` takes a four-momentum given in the rest frame of `frame`
  to the frame in which `frame` is given. `BoostToRest(frame)` is the inverse.
- `Energy()`, `Momentum()` and `Components()` return the components.
- `Mass()` and `MassSquared()` return the invariant mass and its square.
  `Mass()` throws `std::domain_error` for a spacelike four-momentum.
- `FourMomentum::InvariantMass(a, b)` returns the invariant mass of a pair.

A boost throws `std::domain_error` if either four-momentum has no known mass,
or if the frame does not have a positive mass and energy. For a missing mass
the message says which of the two lacks it.

## In Python

The same class is `siren.math.FourMomentum`, with the methods `from_mass`,
`from_components`, `components`, `energy`, `three_momentum`, `mass`,
`mass_squared`, `has_known_mass`, `boost_to_lab`, `boost_to_rest` and
`invariant_mass(a, b)`. `three_momentum()` returns (p_x, p_y, p_z) as a
`siren.math.Vector3D`; in C++ it is `Momentum()`. `+` and `-` act on the
components.

A record returns its four-momenta with `get_primary_four_momentum()` and
`get_secondary_four_momentum(i)`, as stored. With `on_shell=True` the two
methods return the particle on its mass shell, for a boost. The record stores
a four-momentum with `set_primary_four_momentum(p)` and
`set_secondary_four_momentum(i, p)`, which do not change a mass stored in the
record.

The record that a model receives in `sample` has the same methods and the
same names for its values. Two points differ:

- The primary can only be read.
- The secondaries have no mass yet. `set_secondary_four_momentum(i, p)`
  therefore also stores the mass of `p`, if it is known and you have not
  stored a mass before.

The parent below is read on its mass shell, because a boost needs a known
mass.

```python
from siren.math import FourMomentum, Vector3D

parent = record.get_primary_four_momentum(on_shell=True)
daughter = FourMomentum.from_mass(0.0, Vector3D(0, 0, 0.5))
record.set_secondary_four_momentum(0, daughter.boost_to_lab(parent))
```

A boost raises `ValueError` if either four-momentum has no known mass. The
message says which of the two, and names `from_mass` and `on_shell=True`. An
index outside the list of secondaries raises `IndexError`.
