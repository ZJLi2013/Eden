# Motion Planning

Motion planning for a rigid entity of a built env: `GenesisPlanner` wraps Genesis's batched, GPU-first rigid
motion planner, supporting both joint-space and Cartesian goals with continuous-time collision certification and
time-optimal retiming (zero external dependencies). A planner subclasses `MotionPlannerBase`, registers in
`MOTION_PLANNER_REGISTRY`, and is configured by `PlannerOptions`. The
[planning and sysid guide](../../guides/planning-and-sysid.md) shows it in use.

```python
from eden.extensions.motion_planning import GenesisPlanner, MOTION_PLANNER_REGISTRY, MotionPlannerBase
from eden.options.extensions.motion_planning import PlannerOptions
```

## Base class and registry

::: eden.extensions.motion_planning.base
    options:
      show_root_heading: false

## Options

::: eden.options.extensions.motion_planning
    options:
      show_root_heading: false

## Genesis planner

::: eden.extensions.motion_planning.genesis.planner
    options:
      show_root_heading: false

## See also

- [Planning and sysid guide](../../guides/planning-and-sysid.md)
- [Grasp sampling](grasp-sampling.md)
