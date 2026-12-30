"""NeDO, the Neural Dynamics Optimizer solver, hosted by Eden on stock Genesis.

The optional standalone inference runner is documented in docs/guides/nedo.md.

A Quadrants port of ``SolverNeDO`` from newton-physics/newton-neural pull request 8 (head ``64911417``, Apache-2.0).
The learned optimizers couple cloth and tetrahedral solids to NeDO rigid bodies in both directions. Particles
can also collide one way with Genesis' rigid bodies.

**Provenance.** The core Quadrants solver is written anew against newton-neural PR 8 and Newton 1.8.0. The optional
CUDA garment acceleration under :mod:`eden.engine.solvers.nedo.garment` adapts operators from ``zhojyu/nedo`` at
``7fdfb8c`` (Apache-2.0, see the repository root ``LICENSE``). The hosting follows the MochiSolver's
(:mod:`eden.engine.solvers.mochi.hosting`), with one difference: the NeDO solver shares the scene with Genesis'
RigidSolver and sits ahead of it in the simulator's solvers (see :mod:`.hosting`).

- :mod:`.options`: ``NedoOptions`` and the per-collider contact parameters ``NedoColliderContact``;
- :mod:`.materials`, :mod:`.specs`: the ``NedoCloth``, ``NedoElastic`` and ``NedoRigid`` materials, their specs, and
  the grid morphs ``NedoClothGrid`` and ``NedoSoftGrid``;
- :mod:`.entity`: the cloth and solid entities, which turn a morph into the input of :mod:`.model`, and the rigid
  entity (NeDO bodies), whose description :mod:`.rigid.model` turns into Newton's body and joint arrays;
- :mod:`.data`: the solver's arrays, environment last, each with its ``DataKind``;
- :mod:`.solver`: the Genesis solver, its substep hooks, state and render context;
- :mod:`.hosting`: installing the solver on one scene.
"""

import importlib
from typing import Any

# Re-exported lazily (PEP 562), so that importing the options or the materials loads no kernel.
_LAZY_NAMES = {
    "NedoCloth": "eden.engine.solvers.nedo.materials",
    "NedoClothEntity": "eden.engine.solvers.nedo.entity",
    "NedoClothGrid": "eden.engine.solvers.nedo.specs",
    "NedoMesh": "eden.engine.solvers.nedo.specs",
    "ClothMesh": "eden.engine.solvers.nedo.model",
    "SolidMesh": "eden.engine.solvers.nedo.model",
    "NedoClothSpec": "eden.engine.solvers.nedo.specs",
    "NedoColliderContact": "eden.engine.solvers.nedo.options",
    "NedoElastic": "eden.engine.solvers.nedo.materials",
    "NedoEntity": "eden.engine.solvers.nedo.entity",
    "NedoOptions": "eden.engine.solvers.nedo.options",
    "NedoRigid": "eden.engine.solvers.nedo.materials",
    "NedoRigidEntity": "eden.engine.solvers.nedo.entity",
    "NedoRigidSpec": "eden.engine.solvers.nedo.specs",
    "NedoSolidEntity": "eden.engine.solvers.nedo.entity",
    "NedoSoftGrid": "eden.engine.solvers.nedo.specs",
    "NedoSolidSpec": "eden.engine.solvers.nedo.specs",
    "NedoSolver": "eden.engine.solvers.nedo.solver",
    "NedoStepper": "eden.engine.solvers.nedo.solver",
    "add_nedo_entity": "eden.engine.solvers.nedo.hosting",
    "create_nedo_scene": "eden.engine.solvers.nedo.hosting",
    "find_nedo_solver": "eden.engine.solvers.nedo.hosting",
    "install_nedo_solver": "eden.engine.solvers.nedo.hosting",
}


def __getattr__(name: str) -> Any:
    module_path = _LAZY_NAMES.get(name)
    if module_path is None:
        # A submodule (`from eden.engine.solvers.nedo import materials`) is imported by the import system after this.
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_path), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_NAMES})


__all__ = sorted(_LAZY_NAMES)  # noqa: PLE0605
