"""Genesis solvers that upstream Genesis does not ship, hosted by Eden on stock Genesis.

Upstream builds its solvers from a fixed list, so a solver here is not installed by importing it: each one ships a
``hosting`` module built on :mod:`eden.engine.solvers.hosting` that adds it to one scene at a time.

- :mod:`eden.engine.solvers.mochi` — the MochiSolver: a fully implicit solver of rigid, articulated and deformable
  bodies (solids, shells, rods) with smooth penalty contact.
- :mod:`eden.engine.solvers.nedo` — the NeDO solver: cloth, tetrahedral solids and coupled rigid bodies stepped by a
  learned optimizer (newton-neural's ``SolverNeDO`` and standalone ``zhojyu/nedo``), colliding with Genesis'
  RigidSolver bodies.
"""
