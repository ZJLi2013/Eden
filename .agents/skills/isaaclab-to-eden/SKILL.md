---
name: isaaclab-to-eden
description: Ports Isaac Lab manipulation benchmark tasks (RoboLab first) to Eden (Genesis) task configs. Covers the task-file layout, rebuilding a USD scene from Eden's object library, the DROID robot, translating success predicates into Eden termination terms that evaluate on any given state, and the checks to run before handing over.
---

You are porting an Isaac Lab task into Eden. The goal is an Eden task whose success
term says *yes* exactly when the source task's success term says *yes*, on the same
world state. Physics parity is out of scope; predicate parity is the deliverable.

If a target path is provided, it is the source task file to port.

---

## 1. What an Isaac Lab benchmark task is made of

RoboLab tasks (`robolab/tasks/benchmark/*.py`) are a `@dataclass` `Task` with:

| Source field | Meaning | Eden destination |
|---|---|---|
| `scene = import_scene("<name>.usda", contact_object_list)` | USD stage with the objects and their initial poses | `scene_options` (one entity per object, §3) |
| `contact_object_list` | Bodies that get contact sensors (gripper ↔ object, object ↔ object) | Nothing to declare: Genesis reports contacts for every colliding geom pair |
| `terminations.success = DoneTerm(func=<predicate>, params=...)` | The success criterion | `termination_options.success` (§5) |
| `terminations.time_out` | Episode timeout | `termination_options.timeout` with `terminations.time_out` |
| `episode_length_s` | Episode length | `EnvOptions(episode_length_s=...)` |
| `instruction = {"default": ..., "vague": ..., "specific": ...}` | Language variants | `language_instructions: list[str]`, `default` first |
| `subtasks` | Progress scoring only | Not ported; success does not depend on it |

The robot is not in the task file: RoboLab registers every task against a robot
(`robolab/robots/droid.py` for DROID). The robot also declares `contact_gripper`,
the single gripper body that predicates mean by `"gripper"`.

---

## 2. File layout and registration

```
eden/tasks/robolab/
    __init__.py          # docstring only; tests/tasks/test_init.py forbids imports here
    base.py              # shared base config + DROID scene (create once, reuse)
    terms.py             # shared predicate terms (create once, extend)
    object_map.json      # RoboLab object name -> Eden ROBOLAB_REGISTRY name, per task
    <task_snake>/config.py   # one directory per task, no __init__.py (see eden/tasks/robosuite/)
```

`TASK_REGISTRY` discovers tasks by scanning `config.py` modules, and
`tests/tasks/test_init.py` rejects a task config anywhere else. List each task
name in the RoboLab row of `docs/tasks/index.md`; a test requires every task to
appear there.

- Class name `Robolab<TaskName>Config` registers as `robolab_<task_snake>`
  (`TASK_REGISTRY` snake-cases the class name and drops `Config`). Drop a trailing
  `Task` from the RoboLab name: `AppleAndYogurtInBowlTask` →
  `RobolabAppleAndYogurtInBowlConfig` → `robolab_apple_and_yogurt_in_bowl`.
- Register with `@TASK_REGISTRY.register(tags=("manipulation", "benchmarks"))`.
- If `base.py` / `terms.py` already exist, reuse and extend them; do not fork a
  second copy for your task.

---

## 3. Scene: rebuild the `.usda` from Eden's object library

### 3.1 Entity names are the source prim names

Name every scene entity exactly as the source prim (`apple_01`, `wooden_bowl`,
`table`, ...). Tools that compare Eden against recorded Isaac episodes look objects
up by these names. Include every object of the stage, not only the ones the
predicate mentions: distractors matter for contact and for clutter.

### 3.2 Finding each object's asset

Top-level prims under `/world` carry the asset as a payload:

```usda
def "apple_01" (
    prepend payload = @../objects/objaverse/apple_01.usd@
)
{
    quatf xformOp:orient = (0.99, 0.02, 0.01, 0.12)
    float3 xformOp:scale = (0.01, 0.01, 0.01)
    double3 xformOp:translate = (0.542, -0.246, 0.0195)
}
```

- The payload path `objects/<collection>/<name>.usd` maps to the Eden registry name
  `<collection>/<name>` (`ROBOLAB_REGISTRY.get("objaverse/apple_01")`). Nested
  paths such as `vomp/spoon_big/spoon_big.usd` map to the registry name that
  `eden/options/objects/robolab/` actually registers; grep for it, never guess.
- Fixtures (tables, bins, stands) live under `fixtures/` (`fixtures/grey_bin`,
  `fixtures/table_maple`, ...). A fixture that the task moves (a bin you take things
  out of) needs `is_fixed_base=False` only if the source makes it a rigid body.
- Record every mapping in `object_map.json` under the task's Eden name.

### 3.3 Poses and scale

- Eden's RoboLab URDFs are the asset USD at its own authored scale, in the asset's
  root-prim frame (Z-up, metres). Their size matches `dims` in RoboLab's
  `assets/objects/object_catalog.json`. Use `xformOp:translate` as
  `default_root_pos` and `xformOp:orient` (wxyz, same convention as Eden) as
  `default_root_quat`.
- **Scale.** A scene's `xformOp:scale` on an object prim *replaces* the scale
  authored on the asset's root prim (USD composition: the stronger layer's opinion
  wins); it does not multiply it. The Eden URDF already contains the asset's root
  scale, so:

  `Eden scale = scene xformOp:scale / asset root-prim xformOp:scale`

  Centimetre assets author `0.01` on their root prim and scenes restate it, so a
  scene scale of `0.01` usually means native size; a scene scale of `0.5` on an
  asset whose root scale is `1` means half size. Read the asset's root scale
  instead of guessing (asset files are binary USD; `pip install usd-core`):

  ```python
  from pxr import Usd, UsdGeom
  prim = Usd.Stage.Open("assets/objects/hot3d/wooden_bowl.usd").GetDefaultPrim()
  print([(op.GetOpName(), op.Get()) for op in UsdGeom.Xformable(prim).GetOrderedXformOps()])
  ```

  Pass a ratio other than 1 as the entity's `scale=`.
- **Rotation on the asset root.** The same replacement applies to `xformOp:orient`:
  if the asset's root prim authors a rotation, the URDF already contains it, so
  `default_root_quat = scene orient ⊗ inverse(asset root orient)` (same snippet
  as above shows it).
- Whether an object is fixed follows the source: a prim with `RigidBodyAPI` (and not
  kinematic) is free (`is_fixed_base=False`), including tables.
- **Origins can differ.** Most Eden URDFs share the asset root's origin, but not all:
  `fixtures/table_oak`'s URDF origin is the table's bottom centre, 0.35 m below its
  root prim (with `table_01` at its authored `(-0.35, 0, 0.35)`). For every fixture,
  compare the Eden mesh bounds in its own frame with the source asset's composed
  bounds (`pxr` `BBoxCache`) and shift the root by the difference. Fixtures have no
  `dims` in the catalog, so this comparison is also their size check.
- Read poses from the task's `.usda`, not from any recorded episode.
- Nested prims (`table/table_01`) compose transforms parent-first; the entity pose
  is the composed world pose.

### 3.4 Robot

RoboLab's DROID is a Franka Panda with a Robotiq 2F-85 at the world origin. Use
Eden's composite `Droid` (or the Polaris variant if you need its friction tweaks)
with its base at the origin. The composite expands into two entities: `robot`
(arm, `joint1..joint7`) and `gripper` (Robotiq). Keep those names.

**Gripper mount.** Eden's `Droid` welds the Robotiq base on the Franka flange
(`attachment`, = `panda_link8`) with no spacer. The source robot USD may not:
RoboLab's `franka_robotiq_2f_85_flattened.usd` puts `Robotiq_2F_85/base_link`
18.2 mm along `panda_link8` z, so the shared base config sets
`Droid(attach_offset=(0, 0, 0.0182))`. For another robot USD, read `base_link` in
the flange frame with `pxr` (`XformCache`, `base * flange⁻¹`) and set that
translation. Do not copy the USD's mount rotation: the two Robotiq assets use
different base axes, and Eden's asset already carries the right finger orientation.
At grasp scale a missing centimetre is the difference between contact and none.

Joint correspondence (for anything that maps Isaac joint vectors onto Eden):

| RoboLab | Eden |
|---|---|
| `panda_joint1..7` | `robot`: `joint1..7` |
| `finger_joint` (actuated, 0 open → 0.8 closed, rad) | `gripper`: `left_driver_joint` / `right_driver_joint` |
| `right_outer_knuckle_joint`, `*_inner_finger_joint`, `*_inner_knuckle_joint` | passive; follow the driver |

Eden's DROID gripper collides only through its two fingertip pads (`left_pad`,
`right_pad`). RoboLab's `contact_gripper` is the `left_inner_finger` link, whose
contact surface is that finger's pad; §5.3 covers the translation.

---

## 4. Config skeleton

```python
@TASK_REGISTRY.register(tags=("manipulation", "benchmarks"))
class RobolabAppleAndYogurtInBowlConfig(RobolabBaseConfig):   # base.py: an EdenRLConfig
    env_options: EnvOptions = Field(default_factory=lambda: robolab_env_options(episode_length_s=120))
    scene_options: RobolabSceneOptions = RobolabSceneOptions(
        table=RoboLabFixtureTableMaple(default_root_pos=(...)),
        apple_01=ROBOLAB_REGISTRY.get("objaverse/apple_01")(default_root_pos=(...), default_root_quat=(...)),
        ...
    )
    language_instructions: list[str] = ["Put the apple and yogurt in the bowl", ...]
    termination_options: TerminationManagerOptions = TerminationManagerOptions(
        timeout=DoneTerm.configure(func=terminations.time_out, time_out=True),
        success=terms.ObjectInContainer.configure(objects=["apple_01", "yogurt_cup"], container="wooden_bowl", ...),
    )
```

The base config needs an action manager that drives the DROID (copy the Polaris
`DifferentialIKController` + `BinaryJointController` pair), and the RL surface that
`EdenRLConfig` requires (look at `eden/tasks/manipulation/reach_droid/config.py` for
the minimum). Keep `num_envs` small by default; these are evaluation tasks.

---

## 5. Success predicates → Eden termination terms

### 5.1 The rule that makes a port checkable

The success term must be a pure function of the **current** world state: entity
poses, joint positions and the contacts at the current poses. No latches, no
counters, no "first time this happened" buffers, no velocity filters unless the
source predicate itself uses velocity. A checker will write a recorded state into
the scene, run collision detection, and call your term.

### 5.2 Geometry

Port the source predicate's geometry literally. Read the function body, not only
its name or docstring: in RoboLab, docstrings and helper names lag behind the code
(for example a docstring may describe a vertex-fraction test while the body tests
a single centroid). Things to pin down for each predicate:

- **Which point of the object** is tested (origin, AABB centre, convex-hull vertex
  centroid, all hull vertices) and in which frame it is computed.
- **Which region of the reference object**: local AABB, convex hull, hull with the
  top faces removed (open-top container), footprint only.
- **Frame of the test**: world axis-aligned vs reference-local. A test done in the
  container's local frame fails for a tipped container; a world-AABB test does not.
- **Tolerances and their sign**: which side gets the slack, and whether a
  `tolerance` argument is actually used by the body.
- **Logical combination** over object lists (`all`, `any`, `K` of N) and how a
  single string vs a list is treated.
- **Ordering**: predicates over several objects may sort them (for example by
  height) before pairing; reproduce the same pairing rule.

Compute geometry from the Eden entity's own collision or visual mesh in its local
frame, cached once in `build()`, then transformed by the current pose each
`compute()`. Eden mesh data for a rigid entity is reachable from its Genesis
entity's geoms (`entity._entity.geoms`, each with `init_verts` / `get_verts()`);
hull it with `trimesh` if the source uses a hull.

### 5.3 Contact

Isaac Lab measures contact as a force above a threshold on a contact sensor. In
Eden, read contact **as geometry**: a valid contact pair between the two entities at
the current poses.

```python
contacts = entity_a.get_contacts(with_entity=entity_b, is_padded=True)
touching = contacts["valid_mask"].any(dim=-1)       # (num_envs,)
```

Do **not** threshold `force_a` / `force_b`. After a collision detection without a
physics step (what a state checker does) Genesis returns `None` for forces, and on
a real step the forces of a resting contact are solver-dependent anyway.

The two readings part on transient frames, in both directions. PhysX reports force
inside its contact offset for shapes still approaching, so a block a few millimetres
above the one below already counts as stacked; a pad that just opened and still
touches carries no force, so the object already counts as released. A geometric pair
says the opposite on those frames. Keep the predicate geometric anyway; when a port
is checked against recorded source episodes, expect disagreements there and judge
them against a transliteration of the source predicate, not by tuning the port.

`"gripper"` in a predicate means the robot's `contact_gripper` body. Map the source
link to the Eden link that carries the same contact surface, and keep its scope: if
the source names one finger, check that finger's pad only, even if the other finger
looks like the natural choice. Parity with the source is the goal, not a better
predicate.

`require_gripper_detached=True` means *no* gripper contact with that object.

### 5.4 Where to put the term

Class terms in `terms.py`, registered with `@TERMINATION_TERM_REGISTRY.register()`,
following the `writing-eden-terms` skill: resolve names and cache meshes in
`build()`, resolve entity handles in `compute()`, return a `(num_envs,)` bool tensor.

---

## 6. Checks before handing over

- [ ] `eden smoke --task robolab_<task_snake>` passes.
- [ ] The config is `eden/tasks/robolab/<task_snake>/config.py` and the task is
      listed in `docs/tasks/index.md`.
- [ ] Every fixture's Eden bounds, placed at your root pose, match the source stage's
      composed bounds (table top under the objects, legs on the ground plane).
- [ ] Every prim under the stage's world root appears as an entity with the same name.
- [ ] `object_map.json` has an entry for every object of the task.
- [ ] Every entity's size (catalog `dims` × your `scale`) matches the source scene's
      effective size for that object.
- [ ] The success term key is `success`, evaluates on any state, and uses no forces.
- [ ] At the initial state of the `.usda`, `success` is False (unless the source
      task is trivially solved at reset, which would be a source bug to report).
- [ ] Each geometric choice in the term cites the source function body it ports
      (one comment line per choice is enough).
