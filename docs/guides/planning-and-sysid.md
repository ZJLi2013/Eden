# Planning and system identification

Three extensions sit beside the RL stack: motion planning that computes collision-free, time-parametrized joint paths
for an arm (`GenesisPlanner`), offline motion optimization that adapts a recorded clip to terrain (TCRS), and system
identification that fits a robot's joint dynamics in simulation to measurements from the real robot. This page
covers what each one does, how to call it, and its limits.

## Motion planning

`GenesisPlanner` (`eden.extensions.motion_planning.genesis`) wraps Genesis 1.7.0's batched, GPU-first rigid motion
planner (`RigidEntity.plan_path`). It subclasses [`MotionPlannerBase`](../api/extensions/motion-planning.md),
registers in `MOTION_PLANNER_REGISTRY`, is configured through `PlannerOptions`, and needs no extra dependencies.

```python
# excerpt from examples/recipes/planning/path_planning_genesis.py
import torch

from eden.extensions.motion_planning.genesis import GenesisPlanner
from eden.options.extensions.motion_planning import PlannerOptions

planner = GenesisPlanner(
    env,
    PlannerOptions(
        entity_name="robot",
        ee_link_name="hand",
        safety_margin=0.01,
    ),
)
target_pos = env.entities["plate"].get_pos().clone()
target_pos[:, 2] += 0.20
down_quat = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=env.device).repeat(env.num_envs, 1)

path = planner.plan_motion(goal_pos=target_pos, goal_quat=down_quat)
# path.qpos: (num_waypoints, num_envs, n_qs); path.is_valid: (num_envs,)
for t in range(path.qpos.shape[0]):
    env.step(path.qpos[t, :, :7])
```

- **Joint-space or Cartesian goals.** Pass either `qpos_goal` (`(n_qs,)` or `(B, n_qs)`) or `goal_pos` and/or
  `goal_quat` (world frame, wxyz) with `goal_link_name` (defaults to `PlannerOptions.ee_link_name`).
- **Batched and non-destructive.** Plans all environments in parallel (`envs_idx=None`, or a subset) on scratch
  buffers, leaving the live scene state untouched.
- **Continuous-time collision certification & retiming.** Returns a Genesis `PlannerPath` holding `qpos`, `dofs_vel`,
  `dofs_acc` of shape `(num_waypoints, B, n_qs)`, per-env step spacing `dt`, and boolean certification mask `is_valid`.
  When `num_waypoints=None` (default), waypoints are time-parametrized at the scene `dt` with zero boundary velocity;
  failed environments hold their start configuration with `is_valid[i] == False`.
- **Held / carried entities.** Entities squeezed between robot links are auto-detected and carried along when
  `attach_held_entities=True` (default). To attach a specific non-articulated scene entity explicitly, pass
  `with_entity_name="..."` (and `ee_link_name` if not set in `PlannerOptions`).
- **Recipe:** `examples/recipes/planning/path_planning_genesis.py`. You can also call `robot.plan_path(...)` directly
  on any Eden `RigidEntity`.

## Motion optimization (TCRS)

`eden.extensions.motion_optimization.tcrs` is Eden's port of the TCRS terrain-adaptive motion optimizer: it turns
a flat-ground biped clip into one that walks on a terrain height field (footstep planning with MPPI, support-aware
pelvis height, whole-body Jacobian IK on a MuJoCo model of the robot). It is env-free and offline. Use it directly
through `TCRSMotionAdapter`, or on a whole motion dataset through the `TCRSTerrainAdapt` dataset modifier.

[TCRS terrain adaptation](tcrs-terrain-adaptation.md) is the full guide; `examples/recipes/motion_optimization/tcrs/`
holds the runnable recipes (`adapt_clip.py`, `adapt_dataset.py`, `render_on_terrain.py`).

## System identification

[`eden.extensions.sysid`](../api/extensions/sysid.md) fits per-DOF dynamics parameters of an Eden robot — `damping`, `armature`, `stiffness`,
`frictionloss`, and the PD gains `kp` / `kd` — so that the simulated response to a recorded action trace matches
the measured one. The workflow:

```mermaid
flowchart LR
    A["excite the robot<br/>(DeploymentRecorder or SysIDRecorder)"] --> B["Trajectory (.npz)"]
    B --> C["fit a ParameterSet<br/>(SciPyLeastSquares or CMAES)"]
    C --> D["params_identified.yaml"]
    D --> E["verify on a held-out trajectory"]
```

`examples/projects/sysid/xhand1/` is the complete worked example for a real XHand1 (collect, identify, verify),
and its `README.md` is the step-by-step guide, including the troubleshooting list.

### 1. Record a trajectory

A `Trajectory` (`eden/extensions/sysid/trajectory.py`) holds `times` and `(n_steps, dim)` arrays: `action` (the
action the action manager received, which the replay re-injects), `dofs_pos`, `dofs_vel`, `dofs_torque`,
`base_quat`, `base_ang_vel`, `base_lin_acc`, plus `dof_names` and an `initial_state` (`qpos`, `dofs_vel`, and
optionally `pos`, `quat`). Fields the measurement lacks are `None` and skipped. `save(path)` / `load(path)` use NPZ.

From a real robot, drive a connected `eden deploy` backend with an excitation:

```python
from eden.extensions.sysid import ChirpExcitation, DeploymentRecorder

# deployer: a connected DeploymentBase at its start pose; safety_limits: (num_dofs,) offset clamp in rad
excitation = ChirpExcitation(
    num_dofs=deployer.num_dofs, dof_indices=range(deployer.num_dofs),
    f_start=0.2, f_end=3.0, duration=30.0, amplitude=0.2,
)
recorder = DeploymentRecorder(deployer, excitation, kp_scale=0.5, safety_limits=safety_limits)
trajectory = recorder.run()
trajectory.save("data/chirp.npz")
```

- `deployer` must be connected and already at its start pose (its INIT finished). The recorder writes the wire
  directly, outside the deployment's operator state machine.
- The excitation is an **offset** added to a centre pose — the robot's measured pose at the start, or
  `center_dofs_pos`. `safety_limits` clamps the offset per DOF (radians), and the recorder warns, per DOF, when the
  centre ± peak offset leaves the joint limits: a joint driven into its stop clips on the real robot, and the fit
  then explains the clipping with friction.
- Excitations: `ChirpExcitation` (a swept sine, `stagger_phase` to decorrelate DOFs), `PRBSExcitation` (a
  pseudo-random binary sequence; good for stiction and friction) and `PlaybackExcitation` (replay recorded offsets
  with a zero-order hold).

In simulation (for a sim-to-sim check, or to test the pipeline on known parameters), add `SysIDRecorder` to the
env's recorder options and load an episode back with `Trajectory.from_recorder_episode(path, dof_names=...,
demo="demo_0")`; it reads the `sysid/*` keys of the recorder's default NPZ file. `SysIDRecorder(entity_name="robot",
include_torque=True, include_base=True)` records the action, a timestamp, joint state, the control force and the
base orientation and angular velocity; set `include_base=False` for a fixed-base arm. See
[Datasets and recording](datasets-and-recording.md).

### 2. Build the sim twin

Fit on a **dedicated sysid env**: an `RLEnvBase` holding the robot, built (`env.build()`), with no task logic it
needs. The rollouts call the action manager and `scene.step()` directly (`replay_rollout`), so terminations,
rewards, resets, commands, events and recorders never fire: a trajectory longer than the episode is not cut by an
auto-reset, and a domain-randomization event cannot change the parameters being fitted. Each rollout starts by
writing `initial_state` into the entity.

- Match the cadence: `sim_dt * decimation` must equal the trajectory's `dt`, or the replay runs at another rate
  than the robot did. The XHand1 example warns above a 2 % mismatch.
- Use a torque-mode controller such as `ExplicitPDController` (as the XHand1 sim twin does), so the PD damping is
  computed explicitly and the fitted `kd` and `armature` mean what they say. Under `EnvOptions(integrator="euler")`
  a position-mode controller's `kd · substep_dt` is folded into the armature at build — see
  [Entities](entities.md).
- `num_envs`: `1` for the serial optimizers, the population size for batched CMA-ES, `n_params + 1` for
  `parallel_fd` least-squares.

### 3. Fit the parameters

```python
from eden.extensions.sysid import ParameterSet, SciPyLeastSquares, Trajectory, make_parameter_from_default
from eden.extensions.sysid.report import write_summary
from eden.options.extensions.sysid import SystemIdentificationOptions

# env: the built sim twin (step 2); dof_names: the joints to fit, in the trajectory's column order
trajectories = [Trajectory.load("data/chirp.npz"), Trajectory.load("data/prbs.npz")]
params = ParameterSet([
    make_parameter_from_default(env, prop, prop, dof_names, per_dof=True)   # name, property, DOFs
    for prop in ("damping", "armature", "kp", "kd")
])
sysid = SciPyLeastSquares(
    env=env,
    options=SystemIdentificationOptions(entity_name="robot", signals=("dofs_pos",), max_iters=200, diff_step=1e-2),
)
initial = params.copy()
identified, result = sysid.fit(params, trajectories)
write_summary("results/sysid", initial, identified, result)   # params_identified.yaml, params_initial.yaml, summary.txt
```

- **Parameters.** A `Parameter(name, property, dof_names, entity_name="robot", per_dof=False, nominal, min_value,
  max_value, frozen=False)` targets one property on a set of DOFs, one scalar shared by all of them or one value per
  DOF. `make_parameter_from_default(env, name, property, dof_names, min_scale=0.1, max_scale=10.0, ...)` takes the
  built entity's current value as the nominal and bounds it multiplicatively; when that value is zero (an asset with
  no `frictionloss`), the bounds collapse, so construct that `Parameter` explicitly. Frozen parameters are kept but
  not optimized. `ParameterSet.save_yaml` / `load_yaml` round-trip a set.
- **Residual.** `SystemIdentificationOptions`: `entity_name`, `signals` (any of `dofs_pos`, `dofs_vel`,
  `dofs_torque`, `base_quat`, `base_ang_vel`; default the first three), `signal_weights`, `normalize` (default
  `True`: each signal block is divided by its measured RMS so units mix fairly), `max_iters` (`200`), `verbose`.
  Fit only the signals the robot really measures: a velocity finite-differenced from positions, or a torque in
  firmware units, biases the fit. Several trajectories are fitted jointly, which improves conditioning (a chirp and
  a PRBS trace have complementary spectra).
- **Optimizers** (both work in a unit hypercube over the parameter bounds):
    - `SciPyLeastSquares` — trust-region reflective least squares with box bounds. `diff_step` (default `1e-2`,
      a fraction of each bound range) is the finite-difference step: too small and the Jacobian is numerical noise,
      so the optimizer stops at iteration 0. `parallel_fd=True` scores all Jacobian columns in one batched replay
      and needs `env.num_envs == n_params + 1` exactly (any other count raises).
    - `CMAES` — for noisy, contact-heavy or saddle-shaped residuals. Needs the `cma` package (`pip install cma`;
      no Eden extra declares it). `sigma0` (default `0.25`), `population_size` (default CMA's own), and
      `batched=True` to score the whole population in one replay on an env with `num_envs == population_size`.
      When warm-starting from a previous fit, lower `sigma0` (the XHand1 example uses `0.05`) or the first
      population scatters away from it.
- `fit()` returns the identified `ParameterSet` and a `FitResult` (`cost`, `nfev`, `x`, `jacobian`, `message`,
  `history`, `extras`). `sysid.evaluate(params, trajectories)` returns the residual of one parameter set without
  optimizing.

### 4. Apply and verify

`apply_parameters(env, params)` writes a parameter set into every env (through `set_dofs_damping`,
`set_dofs_armature`, `set_dofs_stiffness`, `set_dofs_frictionloss`, `set_dofs_kp`, `set_dofs_kd`);
`apply_candidates(env, params, candidates)` writes one candidate per env. To verify, replay a held-out trajectory
with `single_candidate_rollout(env, params, trajectory, entity_name)` under the nominal and the identified set and
compare the error. `eden.extensions.sysid.report.signal_plots(...)` overlays measured and predicted signals.
Carry the identified values into a task through its robot's `default_dofs_*` fields.

### Adding an optimizer

Subclass `SystemIdentificationBase`, implement `fit(params, trajectories) -> (ParameterSet, FitResult)` with the
rollout helpers (`single_candidate_rollout`, `batched_candidate_rollout`) and `multi_trajectory_residual`, declare
backend options as class attributes (they arrive as `SystemIdentificationOptions` extras), and register it with
`@SYSID_REGISTRY.register()`.

## See also

- [Grasp sampling](grasp-sampling.md) — grasp poses to plan towards.
- [TCRS terrain adaptation](tcrs-terrain-adaptation.md) — the motion-optimization guide.
- [Deployment](deployment.md) — the backends `DeploymentRecorder` drives.
- [Entities](entities.md) — armature, damping and the two DOF index spaces.
- [Datasets and recording](datasets-and-recording.md) — `SysIDRecorder` and recorder files.
