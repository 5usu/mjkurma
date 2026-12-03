# mjkurma

A small four-legged robot ("Kurma") modelled in [MuJoCo](https://mujoco.org/), plus a
script that tries to train it with PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).

![The Kurma robot from robot1.xml, rendered offscreen with MuJoCo in its default pose: a red box body with four three-segment legs lying flat. Grey spheres at the body's bottom corners are the foot-contact sensor sites.](assets/kurma.png)

*`robot1.xml` in its default pose, rendered offscreen with MuJoCo. The grey spheres are the `*_foot` sensor sites.*

> **Status:** early prototype (January 2025). As committed, the training setup
> **cannot learn to walk**: the motors receive zero torque and every episode ends
> after one step. See [Known issues](#known-issues) before running anything.

## Repository contents

| File | What it is |
| --- | --- |
| `robot1.xml` | MJCF model of the robot: body, four 3-link legs, 12 motors, sensors, ground plane |
| `train.py` | Gym environment (`QuadrupedEnv`), PPO training, and a viewer demo of the trained policy |
| `MUJOCO_LOG.TXT` | MuJoCo warning log from the original training runs (345 "simulation is unstable" warnings). It is listed in `.gitignore`, but it was committed anyway |

## The robot (`robot1.xml`)

**Body (`base`)**
- A box measuring 15 × 15 × 5 cm (half-sizes `0.075 0.075 0.025`).
- It has a free joint, so it moves in all 6 degrees of freedom.
- It starts at `z = 0.025`, which means it is resting flat on the ground.
- Gravity is `-9.81` m/s². Masses come from MuJoCo's default density, giving a total mass of about 1.36 kg.

**Legs**
- One leg at each top corner of the body, named `fr`, `fl`, `bl` and `br`. "Front" is +x and "right" is −y.
- Each leg is a chain of three capsules (radius 1 cm), named `*_arm1`, `*_arm2` and `*_arm3` in the XML:

| Link | Length |
| --- | --- |
| `arm1` | 3 cm |
| `arm2` | 5 cm |
| `arm3` | 7 cm |

- The front legs point toward +x and the back legs toward −x. All of them lie flat, at the height of the body's top face.

**Joints**
- 12 hinge joints, `{fr,fl,bl,br}_joint{1,2,3}`, one at the base of each link.
- **Every hinge rotates around the vertical axis (`axis="0 0 1"`).** The legs can only swing sideways in a horizontal plane; they cannot move up or down.
- No joint has limits, damping, stiffness or armature set.

**Actuators**
- 12 `motor` (torque) actuators, `{fr,fl,bl,br}_motor{1,2,3}`, one per joint.
- Gear is the default of 1. **No `ctrlrange` is set.**

**Sensors (11 values in `sensordata`, in this order)**

| Sensor | Values |
| --- | --- |
| `base_orientation`: body orientation quaternion (`framequat`) | 4 |
| `base_velocity`: body linear velocity (`framelinvel`) | 3 |
| `fr_contact`, `fl_contact`, `bl_contact`, `br_contact`: `touch` sensors | 1 each |

The four `*_foot` sites the touch sensors read from are at the **bottom corners of the body box**, not at the ends of the legs.

## Training (`train.py`)

### Environment: `QuadrupedEnv(gym.Env)`

It uses the old `gym` API: `reset()` returns `obs`, and `step()` returns `(obs, reward, done, info)`.

- **Model:** loads `robot1.xml` from the current working directory.
- **Action:** a `Box(-1, 1, shape=(12,))`. Each action is clipped to [-1, 1], then mapped linearly into each actuator's `ctrlrange` and written to `data.ctrl`.
- **Simulation step:** one `mj_step` per `env.step()`. There is no frame skip, and the timestep is MuJoCo's default of 0.002 s.
- **Observation (48 values):**

| Part | Size |
| --- | --- |
| `qpos` | 19: body position (3), body quaternion (4), 12 joint angles |
| `qvel` | 18: body velocity (6), 12 joint velocities |
| `sensordata` | 11 |

- **Reward per step:**

  | Term | Formula |
  | --- | --- |
  | upright | `2·qw² − 1` (`qw` is the w part of the body quaternion) |
  | height | `clip(2·(z − 0.05), 0, 1)` |
  | stability | `−0.1 · ‖body angular velocity‖` |
  | energy | `−0.01 · Σ ctrl²` |
  | contact | `0.1 · Σ` of the four touch sensors |

- **Episode ends when:**
  - the body height `z < 0.05`, or
  - `|qw| < 0.7`, or
  - the step counter reaches 1000. The counter goes up *after* the done check, so this cap is in effect 1001 steps.
- **Reset:** `mj_resetData`, which restores the default pose with no randomization.

### PPO settings

| Setting | Value |
| --- | --- |
| Policy | `MlpPolicy` (SB3 default network sizes) |
| `n_steps` | 2048 |
| `batch_size` | 64 |
| `gamma` | 0.99 |
| `gae_lambda` | 0.95 |
| `clip_range` | 0.2 |
| `ent_coef` | 0.01 |
| `learning_rate` | 3e-4 |
| `total_timesteps` | 1,000,000 |
| Envs | 1 (no vectorization) |

`EvalCallback` evaluates every 5000 steps and keeps the best model. It is given the **same env instance** that is used for training.

### What `train.py` writes

| Output | Contents |
| --- | --- |
| `./ppo_quadruped_tensorboard/first_run_*` | TensorBoard logs |
| `./best_model/best_model.zip` | Best model from evaluation |
| `./logs/evaluations.npz` | Evaluation results |
| `./quadruped_ppo.zip` | Final model |

After training, the script opens a passive MuJoCo viewer and runs the policy for 1000 steps.

## Setup

You need Python 3, a working OpenGL display for the viewer, and:

```bash
python -m venv .venv
source .venv/bin/activate
pip install mujoco "stable-baselines3<2" "gym<0.26" tensorboard
```

The `<2` and `<0.26` pins follow from the API the code uses: old-style `gym`, with a 4-tuple `step` and a `reset()` that takes no arguments. Stable-Baselines3 2.x expects the Gymnasium API instead. This combination has not been re-tested. `gym` 0.21, which SB3 1.x depends on, is known to fail to install with recent `pip`/`setuptools`, so you may need to downgrade those inside the venv.

## Running

Run from the repository root, because `robot1.xml` is loaded by relative path:

```bash
python train.py
```

To watch training curves:

```bash
tensorboard --logdir ppo_quadruped_tensorboard
```

To look at the model by itself, without training:

```bash
python -m mujoco.viewer --mjcf=robot1.xml
```

## Known issues

These come from reading the code and loading `robot1.xml` in MuJoCo 4.1.0. Nothing here has been fixed in the code yet.

1. **The motors never get any torque.**
   - No actuator sets a `ctrlrange`, so `actuator_ctrlrange` is `[0, 0]`.
   - `_apply_action` maps every action into that range, so `data.ctrl` is always 0. Whatever the policy outputs, the robot does not move.
2. **Every episode ends after one step.**
   - The body starts resting on the ground at `z ≈ 0.025`, but the episode ends when `z < 0.05`.
   - For the same reason, the height reward is always 0.
3. **The legs cannot hold the body up.**
   - All 12 hinges rotate around the vertical axis, and the legs are attached flat at the body's top face (about 4 cm above the ground).
   - The legs can only swing sideways and never reach the ground, so even with working torque the robot could not stand or step.
4. **The "foot" contact sensors are on the body, not the feet.**
   - They sit at the bottom corners of the box, so while the body lies on the ground they always read about 3.3 each.
   - The contact bonus is therefore a constant of about +1.34 per step.
5. **`mujoco.viewer` is never imported.**
   - `import mujoco` does not load the `mujoco.viewer` submodule, so the demo after training fails with `AttributeError`.
   - `render()` also calls `mujoco.viewer.MujocoViewer`, which does not exist in the official `mujoco` package. That class belongs to the separate `mujoco-python-viewer` package (`mujoco_viewer.MujocoViewer`).
6. **Evaluation shares the training env.** `EvalCallback` resets and steps the same `QuadrupedEnv` object that PPO is collecting rollouts from, which corrupts the training env's state partway through rollouts.
7. **The upright reward also penalizes turning.** It depends only on `qw`, which shrinks when the body turns around the vertical axis as well as when it tips over. Turning more than about 90° also triggers `|qw| < 0.7` and ends the episode.
8. **The simulation can go unstable.**
   - The joints have no damping or limits, and the leg links are very light.
   - With ±1 N·m random torques, MuJoCo reports bad accelerations. `MUJOCO_LOG.TXT` contains 345 such warnings from the original runs.
9. **Smaller issues:**
   - Observations are float64, but the observation space declares float32.
   - `make_vec_env` is imported but never used.
   - `quadruped_ppo.zip` is not in `.gitignore`.
   - An episode lasts at most about 2 s of simulated time.
