"""Gas-permeation materials, flux models, and boundaries of the `thermofluid` library.

This module supplies the *species-specific* half of wall permeation; the wall
itself (any `walls.TwoNodeWall` subclass -- `FlatWall` / `CylindricalWall` /
`SphericalWall` -- with `leaky=True`) and the flowing-pipe leak
(`flow.TwoPortSegment(leaky=True)` / `flow.StraightPipe(leaky=True)` /
`flow.PressureVessel(leaky=True)`) are permeation-agnostic plumbing that only
own ports, surface partial pressures, and leak mass-flows.  What actually makes
a leak a *hydrogen* (or helium, or nitrogen) leak lives here:

  * `Permeant` -- the permeating species: molar mass `M` and the surface-law
    exponent `solubility_exponent` (`n`).  Presets: `H2`, `HELIUM`, `NITROGEN`.
  * `TransportFit` -- the Arrhenius transport of one permeant through one wall
    material: permeability `Phi(T)`, diffusivity `D(T)`, solubility
    `S(T) = Phi/D`.  Presets: `H2_IN_AUSTENITIC`.
  * `PermeationFlux` (+ `SteadyRichardson`, `TransientDiffusion`) -- the
    geometry-agnostic pressure-gradient -> mass-flow correlation injected into
    any leaky wall (`leaky=True, permeation_flux=...`); it reads the wall's
    shape via `_perm_geom_conductance()` / `_perm_shell_volumes(n)`.
  * `FixedPartialPressure` -- a boundary that pins a permeation port's partial
    pressure (the permeation analogue of `walls.FixedTemperature`), e.g. for the
    outer (environment) surface of a wall.

Surface law (Sieverts vs Henry).  The dissolved-gas concentration just inside a
surface follows `C = S(T) * p ** (1/n)`:

  * `n = 2` -- **Sieverts' law**, for diatomic gases that dissociate into atoms
    in a dense metal lattice (H2, D2, N2, O2).  The square-root pressure
    dependence is the classic hydrogen-permeation behaviour.
  * `n = 1` -- **Henry's law**, for non-dissociating permeants (e.g. helium
    through a metal/glass, or any gas through a polymer/elastomer membrane).

The exponent is carried by the `Permeant`, so the same flux models cover every
species; only the permeant (and its `TransportFit`) changes.

Permeation physics (diffusion-limited / Richardson regime, any wall shape):

    N_dot = Phi(T) * K * (p_in**(1/n) - p_out**(1/n))      [mol/s]
    m_dot = M * N_dot                                       mass leak [kg/s]

where `K` is the shape's geometric permeation conductance [m], supplied by the
wall (`A/L` flat, `2*pi*L/ln(r_out/r_in)` cylindrical,
`4*pi*r_in*r_out/(r_out-r_in)` spherical).  `Phi`, `D`, `S = Phi/D` are
Arrhenius and come from a `TransportFit`.  `T_film = (T_a + T_b)/2` (the mean of
the two wall-surface temperatures) sets `Phi(T)`, `D(T)`.

Two flux models are provided:

  * `SteadyRichardson`   -- the algebraic flux above (needs only `Phi`); inner
    uptake == outer venting.
  * `TransientDiffusion` -- a finite-volume diffusion chain of `n_nodes`
    dissolved-concentration states with surface-law boundary concentrations;
    captures the wall charge-up / time-lag (needs `D`).  By construction (the
    shape's equal-conductance shell spacing, `n+1` series conductances that
    telescope to `1/(D*K)`) its steady limit reproduces `SteadyRichardson`
    exactly, for any `n_nodes` and any shape.

Single-species assumption.  Each permeation network models one permeant.  The
inner partial pressure is supplied by the leak port -- for a pure gas the leaky
flow component publishes its own pressure as the partial pressure, so when a
mixture model lands later only the port wiring (`p_partial = x_i * p`) changes,
not the physics here.

Sign convention -- Modelica "flow into me": a port's `m_dot_leak` is positive
when gas flows INTO that component through the port.  The wall's inner uptake
`m_dot_a_leak` is positive into the wall; at the outer surface gas LEAVES the
wall, so `m_dot_b_leak` is negative and the connected environment boundary
absorbs the positive vented flow.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Annotated

import sympy as sp

from ...model import DifferentialVariable, Model, Parameter, Variable
from ...paramspec import ParamSpec, merged_param_specs
from ..materials import R_GAS
from .ports import PermeationPort_pN


# ---------------------------------------------------------------------------
# Permeant species + (permeant, material) transport fits
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Permeant:
    """A permeating gas species.

    Attributes
    ----------
    name : str
        Human-readable label (e.g. ``"H2"``).
    M : float
        Molar mass [kg/mol], used to convert the molar permeation flux to a
        mass flow.
    solubility_exponent : float
        The exponent `n` in the surface law `C = S * p ** (1/n)`:
          * ``2.0`` -- Sieverts' law (diatomic gas dissociating in a metal;
            the classic square-root pressure dependence of H2 permeation),
          * ``1.0`` -- Henry's law (non-dissociating permeant: noble gases in
            metal/glass, or any gas through a polymer membrane).
    """

    name: Annotated[str, ParamSpec("Human-readable permeant label (e.g. "
                   "'H2').")]
    M: Annotated[float, ParamSpec("Molar mass (converts the molar flux to a "
                "mass flow).", unit="kg/mol")]
    solubility_exponent: Annotated[float, ParamSpec(
        "Surface-law exponent n in C = S*p**(1/n): 2 = Sieverts "
        "(dissociating diatomic gas), 1 = Henry (non-dissociating).",
        unit="1")] = 2.0

    def to_spec(self) -> dict:
        """Serializable value spec (see `hydrogen.serialization`)."""
        return {"__type__": "Permeant", "name": self.name, "M": self.M,
                "solubility_exponent": self.solubility_exponent}

    @classmethod
    def from_spec(cls, d: dict) -> "Permeant":
        return cls(name=d["name"], M=d["M"],
                   solubility_exponent=d.get("solubility_exponent", 2.0))


#: Molecular hydrogen -- dissociates in metals (Sieverts, n = 2).
H2 = Permeant(name="H2", M=2.01588e-3, solubility_exponent=2.0)

#: Helium -- monatomic, does not dissociate (Henry, n = 1).
HELIUM = Permeant(name="He", M=4.002602e-3, solubility_exponent=1.0)

#: Molecular nitrogen -- dissociates in metals (Sieverts, n = 2).
NITROGEN = Permeant(name="N2", M=28.0134e-3, solubility_exponent=2.0)

#: Named, ready-made permeants a UI can offer as a choice list (the catalog
#: surfaces these as ``presets``); a UI typically adds a "Custom" entry on top
#: so the user can instead fill `M` / `solubility_exponent` by hand.
Permeant.PRESETS = {
    "H2": H2,
    "He": HELIUM,
    "N2": NITROGEN,
}


@dataclass(frozen=True)
class TransportFit:
    """Arrhenius transport of one `Permeant` through one wall material.

    Permeation through a dense solid in the diffusion-limited (Richardson)
    regime is governed by two independent temperature-dependent properties
    (`Phi = D * S`, so the third is derived):

        Phi(T) = Phi0 * exp(-E_Phi / (R*T))   permeability [mol/(m*s*Pa^(1/n))]
        D(T)   = D0   * exp(-E_D   / (R*T))    diffusivity  [m^2/s]
        S(T)   = Phi(T) / D(T)                 solubility   [mol/(m^3*Pa^(1/n))]

    where `n = permeant.solubility_exponent`.  `Phi` sets the steady leak rate
    and `D` sets the transient diffusion time-lag.

    The `Phi` / `D` / `S` methods accept either a SymPy symbol (returning a
    symbolic expression for `declare_equations`) or a plain float (returning a
    float, for initial guesses and diagnostics).
    """

    permeant: Annotated[Permeant, ParamSpec("The diffusing species (sets the "
                       "molar mass + surface-law exponent).")]
    Phi0: Annotated[float, ParamSpec("Permeability Arrhenius pre-exponential "
                   "factor.", unit="mol/(m*s*Pa^(1/n))")]
    E_Phi: Annotated[float, ParamSpec("Permeability activation energy.",
                    unit="J/mol")]
    D0: Annotated[float, ParamSpec("Diffusivity Arrhenius pre-exponential "
                 "factor.", unit="m^2/s")]
    E_D: Annotated[float, ParamSpec("Diffusivity activation energy.",
                  unit="J/mol")]
    name: Annotated[str, ParamSpec("Optional human-readable label for the "
                   "fit.")] = ""

    @staticmethod
    def _exp(x):
        # math.exp is cheaper and returns a true float on the numeric path;
        # sp.exp keeps symbols symbolic.
        return math.exp(x) if isinstance(x, (int, float)) else sp.exp(x)

    def Phi(self, T):
        """Permeability Phi(T) [mol/(m*s*Pa^(1/n))]."""
        return self.Phi0 * self._exp(-self.E_Phi / (R_GAS * T))

    def D(self, T):
        """Diffusivity D(T) [m^2/s]."""
        return self.D0 * self._exp(-self.E_D / (R_GAS * T))

    def S(self, T):
        """Solubility S(T) = Phi/D [mol/(m^3*Pa^(1/n))]."""
        return self.Phi(T) / self.D(T)

    def to_spec(self) -> dict:
        """Serializable value spec (see `hydrogen.serialization`)."""
        return {"__type__": "TransportFit", "permeant": self.permeant.to_spec(),
                "Phi0": self.Phi0, "E_Phi": self.E_Phi,
                "D0": self.D0, "E_D": self.E_D, "name": self.name}

    @classmethod
    def from_spec(cls, d: dict) -> "TransportFit":
        return cls(permeant=Permeant.from_spec(d["permeant"]),
                   Phi0=d["Phi0"], E_Phi=d["E_Phi"], D0=d["D0"], E_D=d["E_D"],
                   name=d.get("name", ""))


# Sandia-averaged austenitic-SS hydrogen transport ("Technical Reference on
# Hydrogen Compatibility of Materials", San Marchi & Somerday, codes 2101/2103,
# Table 2.1; the averaged austenitic-SS fit, deuterium-corrected to hydrogen).
# Reported in MPa^-0.5; converted to SI Pa^-0.5 (pre-exponential / 1000 =
# (1e6)^0.5).  Permeability/solubility are ~independent of composition across
# stable austenitic steels, so 304 and 316 share this fit; D0 = Phi0/S0 and
# E_D = E_Phi - E_S.  Calibrated ~423-700 K / a few atm; extrapolation to room
# temperature / high pressure is conservative.  Literature scatter is large
# (factor ~5 at high T, up to ~50 near room T), driven by surface oxides and
# cold-work / strain-induced martensite.  Engineering values, not exact
# constants.
H2_IN_AUSTENITIC = TransportFit(
    permeant=H2,
    Phi0=1.2e-7, E_Phi=59.8e3,
    D0=6.7e-7, E_D=53.9e3,
    name="H2 in austenitic SS",
)


# Material-specific AISI 304 / 316 fits calibrated to a colleague's reference
# values AT 150 C (423.15 K):
#     AISI 304:  D = 1.33486e-13 m^2/s,  Phi = 2.26839e-12 mol/(m*s*MPa^0.5)
#     AISI 316:  D = 1.37277e-13 m^2/s,  Phi = 2.19456e-12 mol/(m*s*MPa^0.5)
# Only the pre-exponentials are re-solved to hit those two points; the
# activation energies are kept from `H2_IN_AUSTENITIC` (E_Phi=59.8, E_D=53.9
# kJ/mol), so the temperature *slopes* still follow the Sandia averaged fit and
# the magnitudes match the reference at 150 C.  Phi0 is in SI Pa^-0.5
# (reference MPa^-0.5 / 1000 = (1e6)^0.5).  NOTE: because the source D and Phi
# are independent literature correlations, the implied S = Phi/D (~16-17
# mol/m^3/MPa^0.5) does NOT equal the reference's separately-quoted solubility
# (~37.9) -- the reference triple is not self-consistent (Phi != D*S), so a
# single Arrhenius pair can reproduce at most two of the three.  These fits
# reproduce D and Phi (which set the diffusion time-lag and the steady leak).
H2_IN_AISI_304 = TransportFit(
    permeant=H2,
    Phi0=5.462953e-08, E_Phi=59.8e3,
    D0=6.009657e-07, E_D=53.9e3,
    name="H2 in AISI 304",
)

H2_IN_AISI_316 = TransportFit(
    permeant=H2,
    Phi0=5.285149e-08, E_Phi=59.8e3,
    D0=6.180331e-07, E_D=53.9e3,
    name="H2 in AISI 316",
)

#: Named (permeant, material) transport fits a UI can offer as a choice list.
#: A fit fully defines the transport, *including* its permeant, so selecting a
#: preset fills every field (the alternative is a fully "Custom" fit).
TransportFit.PRESETS = {
    "H2 in austenitic SS": H2_IN_AUSTENITIC,
    "H2 in AISI 304": H2_IN_AISI_304,
    "H2 in AISI 316": H2_IN_AISI_316,
}


# ---------------------------------------------------------------------------
# Permeation flux models (injected into a leaky CylindricalWall)
# ---------------------------------------------------------------------------


class PermeationFlux:
    """Base class for the geometry-agnostic pressure-gradient -> mass-flow
    correlation injected into any leaky wall (`leaky=True, permeation_flux=...`).

    A flux model carries the `TransportFit` (and thus the permeant + all the
    transport physics); the wall stays permeation-agnostic and only provides the
    surface temperatures `T_a`/`T_b`, surface partial pressures
    `p_partial_a`/`p_partial_b`, the two leak mass-flows `m_dot_a_leak`
    (inner) / `m_dot_b_leak` (outer), and -- via `_perm_geom_conductance()` /
    `_perm_shell_volumes(n)` -- the shape-dependent geometry terms (so the same
    flux model drives a flat, cylindrical or spherical wall).  Subclasses
    implement the two hooks below.

    `T_film = (T_a + T_b)/2` is the temperature used for the Arrhenius
    `Phi(T)`, `D(T)`, `S = Phi/D`.  The surface concentration uses the
    permeant's law `C = S * p ** (1/n)` (Sieverts for `n=2`, Henry for `n=1`).
    """

    #: Hashable identity of the emitted equation structure; keyed into the
    #: wall's `_cache_key_flags` so distinct flux models never share a cache
    #: entry.  Subclasses set this (it always includes the surface-law exponent,
    #: since `p**0.5` vs `p**1` are structurally different residuals).
    cache_key: tuple = ()

    #: Whether this flux models a single *lumped* leak PATH (a calibrated
    #: orifice / crack) rather than a distributed material property.  A lumped
    #: flux must be the SOLE leaky layer in a wall stack -- stacking it with
    #: another leaky layer has no clear physical meaning (and, for a
    #: pressure-independent lumped flux, would be singular) -- so the assemblies
    #: enforce that.  The physics fluxes (Richardson / diffusion) ARE distributed
    #: material properties, so they leave this False and compose freely in series.
    lumped: bool = False

    def split_over(self, n: int) -> "PermeationFlux":
        """Return the flux to inject into ONE of `n` parallel leak sites (pipe
        segments / tank shells) when the *total* leak is distributed across them.

        Geometry-derived fluxes already scale per site through their own
        conductance `K` (a shorter segment / smaller shell leaks proportionally
        less), so summing the sites reproduces the whole component -- the default
        is a no-op.  A *lumped*, geometry-agnostic specified-rate flux has no such
        per-site scaling, so it overrides this to hand each site an equal share
        (see `SpecifiedFlux`)."""
        return self

    def declare(self, wall):
        """Register any extra components (Arrhenius `Parameter`s, transient
        state variables) the correlation needs, onto `wall`."""
        raise NotImplementedError

    def equations(self, wall):
        """Return the residual equations, binding `wall['m_dot_a_leak']` (inner,
        into the wall) and `wall['m_dot_b_leak']` (outer, into the wall) to the
        computed fluxes."""
        raise NotImplementedError

    # --- shared helpers ---------------------------------------------------

    @property
    def permeant(self) -> Permeant:
        return self.fit.permeant

    def _p_pow(self, p_symbol):
        """Surface concentration pressure factor `p ** (1/n)` for this permeant
        (`sqrt(p)` under Sieverts, linear `p` under Henry)."""
        return p_symbol ** (1.0 / self.permeant.solubility_exponent)

    def _phi0_unit(self) -> str:
        return f"mol/(m.s.Pa^{1.0 / self.permeant.solubility_exponent:g})"

    @staticmethod
    def _T_film(wall):
        return (wall['T_a'].symbol + wall['T_b'].symbol) / 2

    def _declare_phi(self, wall):
        wall.add_component('Phi0', Parameter(self.fit.Phi0, self._phi0_unit()))
        wall.add_component('E_Phi', Parameter(self.fit.E_Phi, "J/mol"))

    def _declare_diffusivity(self, wall):
        wall.add_component('D0', Parameter(self.fit.D0, "m^2/s"))
        wall.add_component('E_D', Parameter(self.fit.E_D, "J/mol"))

    @staticmethod
    def _phi(wall):
        return wall['Phi0'].symbol * sp.exp(-wall['E_Phi'].symbol / (R_GAS * PermeationFlux._T_film(wall)))

    @staticmethod
    def _diffusivity(wall):
        return wall['D0'].symbol * sp.exp(-wall['E_D'].symbol / (R_GAS * PermeationFlux._T_film(wall)))


class SteadyRichardson(PermeationFlux):
    """Algebraic, geometry-agnostic permeation flux (the diffusion-limited
    analogue of `Phi/t * (p_in**(1/n) - p_out**(1/n))`).  Inner uptake == outer
    venting:

        N_dot = Phi(T) * K * (p_partial_a**(1/n) - p_partial_b**(1/n))

    where `K = wall._perm_geom_conductance()` is the shape-dependent geometric
    permeation conductance [m] (e.g. `A/L` flat, `2*pi*L/ln(r_out/r_in)`
    cylindrical, `4*pi*r_in*r_out/(r_out-r_in)` spherical).
    """

    #: The default `PermeationFlux` a UI pre-fills when adding a permeable layer
    #: (an explicit opt-in so the default never depends on catalog ordering --
    #: see `serialization.registry._concrete_value_type`).
    _catalog_default = True

    def __init__(self, transport_fit: Annotated[TransportFit, ParamSpec(
            "Arrhenius transport (permeant + material).")]):
        self.fit = transport_fit
        self.cache_key = ("steady", self.permeant.solubility_exponent)

    def to_spec(self) -> dict:
        return {"__type__": "SteadyRichardson", "transport_fit": self.fit.to_spec()}

    @classmethod
    def from_spec(cls, d: dict) -> "SteadyRichardson":
        return cls(TransportFit.from_spec(d["transport_fit"]))

    def declare(self, wall):
        self._declare_phi(wall)

    def equations(self, wall):
        Phi = self._phi(wall)
        K = wall._perm_geom_conductance()
        c_a = self._p_pow(wall['p_partial_a'].symbol)
        c_b = self._p_pow(wall['p_partial_b'].symbol)
        N_dot = Phi * K * (c_a - c_b)
        M = self.permeant.M
        # Inner surface takes up `+M*N_dot`; the outer surface vents the same,
        # i.e. `-M*N_dot` flows INTO the wall there (it leaves).
        return [
            wall['m_dot_a_leak'].symbol - M * N_dot,
            wall['m_dot_b_leak'].symbol + M * N_dot,
        ]


class SpecifiedFlux(PermeationFlux):
    """A specified (lumped, single-path) leak, constant or Δp-proportional.

    Unlike `SteadyRichardson` / `TransientDiffusion`, this ignores the wall's
    transport physics and geometry: you give the leak as a pV-throughput (the
    vacuum-engineering `mbar*l/s` unit), converted to a mass flow via the
    ideal-gas law `pV = nRT`::

        m_dot_ref [kg/s] = leak_rate[mbar*l/s] * 0.1 * M / (R_GAS * T_ref)

    where `0.1` converts `mbar*l/s -> Pa*m^3/s`, `M` is the permeant molar mass,
    and `T_ref` is the temperature the throughput is quoted at (pV-throughput is
    only proportional to moles at a fixed temperature).

    The `scaling` flag chooses how the leak responds to the wall's actual
    partial-pressure difference `Δp = p_partial_a - p_partial_b`:

      * ``"constant"`` -- the leak is fixed at `m_dot_ref` regardless of Δp
        (only `T_ref` is used).
      * ``"linear"``   -- `leak_rate` is the leak quoted at a reference
        difference `dp_ref`, and the model rescales it linearly with the
        operating Δp (a leak conductance, the molecular-flow assumption)::

            m_dot = m_dot_ref * Δp / dp_ref

        so at `Δp == dp_ref` the leak equals exactly `leak_rate`.

    Inner uptake == outer venting either way, so mass is conserved exactly (the
    fluid side loses `m_dot`, the environment boundary gains it) -- the same
    balance shape as `SteadyRichardson`.

    `lumped` -- this represents a single lumped leak PATH (not a distributed
    material property), so it must be the SOLE leaky layer in a wall stack; the
    `Pipe` / `Tank` assemblies enforce this, keeping the "leak_rate is the leak
    across this one barrier" meaning unambiguous.

    Total-over-sites semantics.  `leak_rate` is the TOTAL leak of the whole
    component.  A multi-segment `Pipe` (or the barrel+cap of a `Tank`) builds
    one leaky wall per site and sums their vents, so the assembly hands each
    site an equal share via `split_over()`; the shares add back up to
    `leak_rate` (times the parallel `count`).
    """

    #: Represents a single lumped leak path (not a distributed material
    #: property), so it must be the sole leaky layer -- see the class docstring
    #: and the `Pipe` / `Tank` validation.
    lumped = True

    #: Allowed pressure-scaling modes (see the class docstring).
    _SCALING_MODES = ("constant", "linear")

    #: mbar*l/s -> Pa*m^3/s.
    _MBAR_L_S_TO_SI = 0.1

    def __init__(
        self,
        permeant: Annotated[Permeant, ParamSpec("Leaking species (sets the "
                           "molar mass M used to convert the throughput to a "
                           "mass flow).")],
        leak_rate: Annotated[float, ParamSpec("Total gas leak of the whole "
                            "component as a pV-throughput (split equally across "
                            "the segments / shells internally); for "
                            "scaling='linear' it is the leak quoted at "
                            "`dp_ref`.", unit="mbar*l/s")] = 0.0,
        scaling: Annotated[str, ParamSpec("How the leak responds to the wall's "
                          "partial-pressure difference Δp: 'linear' scales the "
                          "quoted rate by Δp / dp_ref (a leak conductance); "
                          "'constant' holds the quoted rate regardless of Δp.",
                          choices=("constant", "linear"),
                          structural=True)] = "linear",
        dp_ref: Annotated[float, ParamSpec("Reference partial-pressure "
                         "difference the quoted `leak_rate` is measured at "
                         "(only used when scaling='linear'); the leak scales "
                         "with the actual Δp / dp_ref.", unit="Pa",
                         relevant_when={"scaling": "linear"})] = 1.0e5,
        T_ref: Annotated[float, ParamSpec("Reference temperature the "
                        "pV-throughput is quoted at (standard conditions are "
                        "typically 273.15 K).", unit="K")] = 273.15,
    ):
        if scaling not in self._SCALING_MODES:
            raise ValueError(
                f"SpecifiedFlux scaling must be one of {self._SCALING_MODES}, "
                f"got {scaling!r}")
        self._permeant = permeant
        self.leak_rate = leak_rate
        self.scaling = scaling
        self.dp_ref = dp_ref
        self.T_ref = T_ref
        # `scaling` changes the residual structure (constant vs linear-in-Δp),
        # so it -- with the baked-in M and T_ref -- keys the equation-template
        # cache; `leak_rate` and `dp_ref` are live Parameters (symbols), so
        # walls differing only in those share a cached template.
        self.cache_key = ("specified", self.scaling, self.permeant.M, self.T_ref)

    @property
    def permeant(self) -> Permeant:
        return self._permeant

    def split_over(self, n: int) -> "SpecifiedFlux":
        if n <= 1:
            return self
        return SpecifiedFlux(self._permeant, self.leak_rate / n,
                             self.scaling, self.dp_ref, self.T_ref)

    def _m_dot(self, wall):
        """Symbolic leak mass-flow [kg/s] for this (already per-site) rate."""
        m_dot = (wall['leak_rate'].symbol * self._MBAR_L_S_TO_SI
                 * self.permeant.M / (R_GAS * self.T_ref))
        if self.scaling == "linear":
            # Rescale from the reference Δp to the wall's actual Δp.
            dp = wall['p_partial_a'].symbol - wall['p_partial_b'].symbol
            m_dot = m_dot * dp / wall['dp_ref'].symbol
        # Scale with the wall's parallel multiplicity when it carries one
        # (cylindrical / spherical walls do; a bare FlatWall does not), so N
        # identical parallel components leak N times the total -- matching how
        # the physics fluxes scale through the wall's `count` in `K`.
        if 'count' in wall.components:
            m_dot = m_dot * wall['count'].symbol
        return m_dot

    def declare(self, wall):
        wall.add_component('leak_rate', Parameter(self.leak_rate, "mbar*l/s"))
        if self.scaling == "linear":
            wall.add_component('dp_ref', Parameter(self.dp_ref, "Pa"))

    def equations(self, wall):
        m_dot = self._m_dot(wall)
        # Inner surface takes up `+m_dot`; the outer surface vents the same, so
        # `-m_dot` flows INTO the wall there (mirrors `SteadyRichardson`).
        return [
            wall['m_dot_a_leak'].symbol - m_dot,
            wall['m_dot_b_leak'].symbol + m_dot,
        ]

    def to_spec(self) -> dict:
        return {"__type__": "SpecifiedFlux", "permeant": self.permeant.to_spec(),
                "leak_rate": self.leak_rate, "scaling": self.scaling,
                "dp_ref": self.dp_ref, "T_ref": self.T_ref}

    @classmethod
    def from_spec(cls, d: dict) -> "SpecifiedFlux":
        return cls(Permeant.from_spec(d["permeant"]), d["leak_rate"],
                   d.get("scaling", "linear"), d.get("dp_ref", 1.0e5),
                   d.get("T_ref", 273.15))


class TransientDiffusion(PermeationFlux):
    """Finite-volume, geometry-agnostic diffusion chain of `n_nodes`
    dissolved-gas states.

    Nodes 1..n sit on the shape's equal-conductance spacing (equal-`x` flat,
    equal-`ln r` cylindrical, equal-`1/r` spherical), so the `n+1`
    inter-node/boundary conductances are all equal -- a uniform
    `g = (n+1) * D(T) * K`, with `K = wall._perm_geom_conductance()` -- and
    their series resistance telescopes to `1/(D*K)`.  The steady limit thus
    recovers the exact `SteadyRichardson` flux for any `n_nodes` and any shape.
    The per-node control volumes come from `wall._perm_shell_volumes(n)`.
    Captures the wall charge-up / time lag.
    """

    def __init__(
        self,
        transport_fit: Annotated[TransportFit, ParamSpec("Arrhenius transport "
                       "(permeant + material).")],
        n_nodes: Annotated[int, ParamSpec("Number of radial finite-volume "
                          "diffusion nodes.", unit="1")] = 5,
        C_init: Annotated[float, ParamSpec("Initial dissolved-gas "
                         "concentration in the wall.", unit="mol/m^3")] = 0.0,
    ):
        if int(n_nodes) < 1:
            raise ValueError(f"n_nodes must be >= 1, got {n_nodes!r}")
        self.fit = transport_fit
        self.n_nodes = int(n_nodes)
        self.C_init = C_init
        self.cache_key = ("transient", self.n_nodes, self.permeant.solubility_exponent)

    def to_spec(self) -> dict:
        return {"__type__": "TransientDiffusion", "transport_fit": self.fit.to_spec(),
                "n_nodes": self.n_nodes, "C_init": self.C_init}

    @classmethod
    def from_spec(cls, d: dict) -> "TransientDiffusion":
        return cls(TransportFit.from_spec(d["transport_fit"]),
                   n_nodes=d.get("n_nodes", 5), C_init=d.get("C_init", 0.0))

    def declare(self, wall):
        self._declare_phi(wall)
        self._declare_diffusivity(wall)
        for j in range(1, self.n_nodes + 1):
            wall.add_component(f'C_{j}', DifferentialVariable(self.C_init, "mol/m^3"))

    def equations(self, wall):
        Phi = self._phi(wall)
        D = self._diffusivity(wall)
        S = Phi / D  # solubility constant

        K = wall._perm_geom_conductance()
        c_a = self._p_pow(wall['p_partial_a'].symbol)
        c_b = self._p_pow(wall['p_partial_b'].symbol)

        n = self.n_nodes
        # Equal-conductance node spacing => uniform series conductance; for any
        # shape the n+1 conductances telescope to the steady resistance 1/(D*K).
        g = (n + 1) * D * K                             # uniform conductance [m^3/s]
        V = wall._perm_shell_volumes(n)                 # per-node control volumes [m^3]
        C_in_surf = S * c_a                             # surface-law boundary (inner)
        C_out_surf = S * c_b                            # surface-law boundary (outer)

        C = {j: wall[f'C_{j}'].symbol for j in range(1, n + 1)}
        der = {j: wall[f'der_C_{j}'].symbol for j in range(1, n + 1)}

        def C_at(j):
            if j == 0:
                return C_in_surf
            if j == n + 1:
                return C_out_surf
            return C[j]

        eqs = []
        for j in range(1, n + 1):
            flux_in = g * (C_at(j - 1) - C[j])
            flux_out = g * (C[j] - C_at(j + 1))
            eqs.append(V[j - 1] * der[j] - (flux_in - flux_out))

        # Inner uptake = inner-surface molar flux INTO the wall (`+`); outer
        # venting = outer-surface flux leaving the wall, so `-M*N_out` flows
        # INTO the wall there.
        M = self.permeant.M
        N_in = g * (C_in_surf - C[1])
        N_out = g * (C[n] - C_out_surf)
        eqs.append(wall['m_dot_a_leak'].symbol - M * N_in)
        eqs.append(wall['m_dot_b_leak'].symbol + M * N_out)
        return eqs


# ---------------------------------------------------------------------------
# Partial-pressure boundary
# ---------------------------------------------------------------------------


class FixedPartialPressure(Model):
    """Imposes a fixed partial pressure at its `leak` port; supplies whatever
    leak flow is needed.  The permeation analogue of `walls.FixedTemperature`.

    Pins its own `p_partial` to `p_set` and leaves `m_dot_leak` free, so the
    connected wall surface drives (or absorbs) exactly the permeation flow.
    Use it on a wall's outer surface for venting to a fixed external partial
    pressure (e.g. ~0 Pa to air).

    Port (`leak`):
        p_partial, m_dot_leak   - `p_partial` is pinned to `p_set`; `m_dot_leak`
                                  is set by the connected network.
    """

    UI_ICON = "fixed_partial_pressure.svg"

    def __init__(self, p_partial: Annotated[float, ParamSpec("Partial "
                "pressure of the permeant held at the leak port (e.g. ~0 Pa "
                "to vent to air).", unit="Pa")] = 101325.0):
        self.p_set = p_partial
        super().__init__()

    def declare_components(self):
        # Constructor arg is `p_partial`; the pinned setpoint Parameter pulls
        # its unit/description from that spec.
        self.add_component('p_set', Parameter(self.p_set,
                                              **merged_param_specs(type(self))['p_partial'].param_kwargs()))
        self.add_component('p_partial', Variable(self.p_set, "Pa"))
        self.add_component('m_dot_leak', Variable(0.0, "kg/s"))
        self.add_port('leak', PermeationPort_pN(
            self,
            channels={'p_partial': self['p_partial'], 'm_dot_leak': self['m_dot_leak']},
            flow_orientation='in',
        ))

    def declare_equations(self):
        return [self['p_partial'].symbol - self['p_set'].symbol]


_FLUX_SPECS = {
    "SteadyRichardson": SteadyRichardson,
    "TransientDiffusion": TransientDiffusion,
    "SpecifiedFlux": SpecifiedFlux,
}


def permeation_flux_from_spec(d: dict) -> PermeationFlux:
    """Rebuild a `PermeationFlux` from its value spec (see `to_spec`)."""
    t = d.get("__type__")
    cls = _FLUX_SPECS.get(t)
    if cls is None:
        raise ValueError(
            f"unknown permeation flux spec type {t!r}; "
            f"known: {sorted(_FLUX_SPECS)}"
        )
    return cls.from_spec(d)


__all__ = [
    "PermeationPort_pN",
    "Permeant",
    "H2",
    "HELIUM",
    "NITROGEN",
    "TransportFit",
    "H2_IN_AUSTENITIC",
    "H2_IN_AISI_304",
    "H2_IN_AISI_316",
    "PermeationFlux",
    "SteadyRichardson",
    "TransientDiffusion",
    "SpecifiedFlux",
    "permeation_flux_from_spec",
    "FixedPartialPressure",
]
