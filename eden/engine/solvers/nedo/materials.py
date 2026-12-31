"""Materials of the bodies the NeDO solver simulates, as ``scene.add_entity`` takes them.

Each is a Genesis material (``genesis.engine.materials.base.Material``) whose fields carry Newton's parameter names
(``ModelBuilder.add_cloth_*`` and ``add_soft_*``). Genesis' own FEM and PBD cloth materials belong to other solvers and
carry other parameters. The names differ from every upstream material's, since Genesis' scene serializer resolves a
material by its bare class name across every subclass of ``Material``.

The defaults are the materials of the pull request's example scenes, which NeDO deformable trained with: the cloth of
``PR/examples/nedo_scene.py:26-30`` and ``example_nedo_cloth_hang.py``, the first block of ``example_nedo_tet_drop.py``.
"""

import math
from typing import TYPE_CHECKING, ClassVar, Self

import genesis as gs
from genesis.constants import STRUCTURE
from genesis.engine.materials.base import Material
from genesis.typing import NonNegativeFloat, PositiveFloat

if TYPE_CHECKING:
    from eden.engine.solvers.nedo.entity import NedoEntity  # noqa: F401


class NedoMaterial(Material["NedoEntity"]):
    """
    Base of the materials of the NeDO solver.

    Parameters
    ----------
    particle_radius : float, optional
        Radius of every particle in m, the contact radius against the rigid colliders. Defaults to 0.004.

    Note
    ----
    This class should *not* be instantiated directly.
    """

    # Drawn as a mesh the simulated particles move, whose connectivity never changes (see `Material.structure`)
    structure: ClassVar[STRUCTURE] = STRUCTURE.DEFORMABLE

    particle_radius: PositiveFloat = 0.004


class NedoCloth(NedoMaterial):
    """
    Cloth simulated by the NeDO solver: a triangle mesh with membrane and bending energies.

    Parameters
    ----------
    density : float, optional
        Area density in kg/m^2. A mesh lumps ``density * area / 3`` on each vertex of a triangle, as Newton's
        ``add_cloth_mesh`` does. Defaults to 0.2.
    tri_ke : float, optional
        Membrane stiffness (Lame mu of the stable Neo-Hookean membrane) in N/m. Defaults to 10.
    tri_ka : float, optional
        Membrane area stiffness (Lame lambda) in N/m. Defaults to 20.
    tri_kd : float, optional
        Membrane damping. Defaults to 0.
    edge_ke : float, optional
        Bending stiffness of the dihedral angle. Defaults to 1e-3.
    edge_kd : float, optional
        Bending damping. Defaults to 0.
    particle_radius : float, optional
        See ``NedoMaterial``. Defaults to 0.004.
    """

    density: PositiveFloat = 0.2
    tri_ke: NonNegativeFloat = 10.0
    tri_ka: NonNegativeFloat = 20.0
    tri_kd: NonNegativeFloat = 0.0
    edge_ke: NonNegativeFloat = 1.0e-3
    edge_kd: NonNegativeFloat = 0.0


class NedoElastic(NedoMaterial):
    """
    Tetrahedral solid simulated by the NeDO solver, with the stable Neo-Hookean energy of Newton's ``SolverVBD``.

    Parameters
    ----------
    density : float, optional
        Density in kg/m^3. A mesh lumps ``density * volume / 4`` on each vertex of a tetrahedron, as Newton's
        ``add_soft_mesh`` does. Defaults to 600.
    k_mu : float, optional
        First Lame parameter (shear modulus) in Pa. Defaults to the value of E = 3e4 Pa and nu = 0.3.
    k_lambda : float, optional
        Second Lame parameter in Pa. Defaults to the value of E = 3e4 Pa and nu = 0.3.
    k_damp : float, optional
        Damping. Defaults to 0.
    particle_radius : float, optional
        See ``NedoMaterial``. Defaults to 0.004.
    """

    density: PositiveFloat = 600.0
    k_mu: PositiveFloat = 3.0e4 / (2.0 * (1.0 + 0.3))
    k_lambda: NonNegativeFloat = 3.0e4 * 0.3 / ((1.0 + 0.3) * (1.0 - 2.0 * 0.3))
    k_damp: NonNegativeFloat = 0.0

    @classmethod
    def from_young(cls, E: float, nu: float, **kwargs) -> Self:
        """The material of Young's modulus ``E`` in Pa and Poisson ratio ``nu``, converted to Lame parameters as
        ``example_nedo_tet_drop.py`` does.

        Parameters
        ----------
        E : float
            Young's modulus in Pa, finite and positive.
        nu : float
            Poisson ratio in [0, 0.5).
        **kwargs
            The other fields of the material.
        """
        if not (math.isfinite(E) and E > 0.0 and math.isfinite(nu) and 0.0 <= nu < 0.5):
            gs.raise_exception(
                f"NedoElastic.from_young takes finite E > 0 and 0 <= nu < 0.5, got E={E!r} and nu={nu!r}."
            )
        return cls(k_mu=E / (2.0 * (1.0 + nu)), k_lambda=E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), **kwargs)


#: The materials of the NeDO solver, which the error messages list.
NEDO_MATERIALS = (NedoCloth, NedoElastic)


class NedoRigid(gs.materials.Rigid):
    """
    A rigid body NeDO moves itself, with its joints (spec section 12): Genesis' rigid material, whose ``rho`` and
    ``friction`` give the mass and the contact friction of the body (Newton's ``density`` and ``mu``), with Newton's
    contact and joint-limit parameters.

    A NeDO body is a ``NedoRigidSpec`` entity, which ``scene.add_entity(morph, material=NedoRigid())`` makes. The
    other fields of ``gs.materials.Rigid`` (coupling, SDF, gravity compensation, ...) belong to Genesis' RigidSolver and
    are ignored.

    Parameters
    ----------
    rho : float, optional
        Density in kg/m^3 of the geoms that set no mass of their own. Defaults to 1000, Newton's default shape density.
    friction : float | None, optional
        Contact friction coefficient ``mu`` of every collision geom; None keeps each geom's (an MJCF geom's
        ``friction``, else Genesis' default 1.0). Defaults to None.
    contact_ke : float, optional
        Contact stiffness of the body's shapes in N/m (Newton's ``ShapeConfig.ke``). Defaults to 3e4.
    contact_kd : float, optional
        Contact damping of the body's shapes (``ShapeConfig.kd``). Defaults to 0.
    contact_margin : float, optional
        Contact margin of the body's shapes in m (``ShapeConfig.margin``). Defaults to 0.0025.
    contact_gap : float, optional
        Contact gap of the body's shapes in m (``ShapeConfig.gap``): two shapes closer than the sum of their gaps hold
        contact records. Defaults to 0.1, Newton's ``ModelBuilder.rigid_gap``.
    joint_limit_ke : float, optional
        Stiffness of the joint limits of the body, every DOF but a free joint's (``ModelBuilder.default_joint_limit_ke``).
        Defaults to 1e4.
    joint_limit_kd : float, optional
        Damping of the joint limits (``default_joint_limit_kd``). Defaults to 10.
    """

    rho: PositiveFloat = 1000.0
    contact_ke: NonNegativeFloat = 3.0e4
    contact_kd: NonNegativeFloat = 0.0
    contact_margin: NonNegativeFloat = 0.0025
    contact_gap: NonNegativeFloat = 0.1
    joint_limit_ke: NonNegativeFloat = 1.0e4
    joint_limit_kd: NonNegativeFloat = 10.0
