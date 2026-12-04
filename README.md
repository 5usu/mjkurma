# mjkurma

A small four-legged robot ("Kurma") modelled in [MuJoCo](https://mujoco.org/), trained to walk forward with PPO from
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/) on a [Gymnasium](https://gymnasium.farama.org/) environment.

![Kurma, a red box-bodied four-legged robot, walking forward across a checkered floor in MuJoCo using a bounding gait learned with PPO.](assets/kurma_walk.gif)

*The included policy (`models/kurma_ppo.zip`) running for 6 s: 5.1 m at about 0.84 m/s. Rendered offscreen with `python train.py --gif`.*

## Repository contents

| Path | What it is |
| --- | --- |
| `robot1.xml` | MJCF model: body, four 3-joint legs, 12 position actuators, sensors, floor, standing-pose keyframe |
| `train.py` | Gymnasium env (`QuadrupedEnv`), PPO training, viewer playback and GIF recording |
| `models/kurma_ppo.zip`, `models/vecnormalize.pkl` | Trained policy and the observation-normalization stats it needs |
| `assets/kurma_walk.gif` | The GIF above |
| `requirements.txt` | Python dependencies |
| `MUJOCO_LOG.TXT` | Instability warnings from the January 2025 version of the model. Kept for history; the current model does not produce them |

## The robot (`robot1.xml`)

**Body (`base`)**
- A 15 × 15 × 5 cm box with a free joint.
- Total mass is about 1.39 kg (MuJoCo's default density).
- An `imu` site at the centre carries the velocity and gyro sensors.

**Legs**
- One leg at each corner of the body: `fr`, `fl`, `bl` and `br`. "Front" is +x and "right" is −y.
- Each leg has three links and three hinges:

  | Joint | Movement | Axis | Range (rad) | Link it drives |
  | --- | --- | --- | --- | --- |
  | `*_joint1` | hip abduction (side to side) | x | −0.6 … 0.6 | `arm1`: 3 cm, points sideways out of the body |
  | `*_joint2` | hip pitch (forward/back) | y | −1.2 … 1.8 | `arm2`: 5 cm thigh, points down |
  | `*_joint3` | knee pitch | y | −2.4 … −0.2 | `arm3`: 7 cm shin, ends in a 1.2 cm foot sphere |

- Every joint has damping 0.02 and armature 0.002.
- Robot parts collide only with the floor, not with each other.

**Actuators**
- 12 `position` actuators (`*_motor1..3`), one per joint, with `kp = 3` and `kv = 0.05`.
- Torque is limited to ±1.5 N·m.
- `ctrl` is a target joint angle, clamped to the joint's range.

**Sensors (14 values)**

| Sensor | Values |
| --- | --- |
| `base_orientation`: body quaternion | 4 |
| `base_velocity`: body-frame linear velocity | 3 |
| `base_gyro`: body-frame angular velocity | 3 |
| `fr_contact`, `fl_contact`, `bl_contact`, `br_contact`: `touch` sensors on sites at the feet | 1 each |

**Standing pose (keyframe `home`)**
- Hips at 0.6 rad and knees at −1.2 rad.
- The body settles at about 10.7 cm and holds that height with zero action.

**Simulation settings:** 2 ms timestep with the `implicitfast` integrator.

## Training (`train.py`)

### Environment: `QuadrupedEnv`

- **Control:** 50 Hz. Each `step()` runs 10 physics steps.
- **Action:** 12 values in [-1, 1]. The joint target is `home_pose + 0.5 · action` radians, clipped to `ctrlrange`.
- **Observation (51 values):**

  | Part | Size |
  | --- | --- |
  | Body height | 1 |
  | Body quaternion | 4 |
  | Body-frame linear velocity | 3 |
  | Body-frame angular velocity | 3 |
  | Joint angles minus the standing pose | 12 |
  | 0.1 × joint velocities | 12 |
  | Foot contacts (0/1) | 4 |
  | Previous action | 12 |

- **Reward per step:**

  | Term | Formula |
  | --- | --- |
  | forward | `4.0 · vx` (vx is forward speed in m/s, from the x displacement over the step) |
  | alive | `+0.2` |
  | lateral | `−1.0 · abs(vy)` |
  | yaw | `−0.05 · abs(yaw rate)` |
  | tilt | `−0.5 · (1 − up_z)` (up_z is the vertical component of the body's up axis) |
  | smooth | `−0.02 · Σ(action − previous action)²` |
  | effort | `−0.005 · Σ action²` |

- **Termination:** body height below 6 cm, `up_z < 0.6`, or a non-finite state.
- **Truncation:** after 1000 steps (20 s).
- **Reset:** standing pose plus uniform noise of ±0.05 on joint angles and on all velocities.

### PPO

| Setting | Value |
| --- | --- |
| Envs | 8 (`DummyVecEnv`), wrapped in `VecNormalize` (observations and rewards) |
| Policy | `MlpPolicy`, network `[128, 128]`, `log_std_init = -1` |
| `n_steps` / `batch_size` / `n_epochs` | 1024 / 512 / 5 |
| `gamma` / `gae_lambda` / `clip_range` | 0.99 / 0.95 / 0.2 |
| `learning_rate` / `ent_coef` | 3e-4 / 0.0 |
| Default `total_timesteps` | 3,000,000 (`--timesteps` to change) |

**Evaluation**
- Every 25k steps, `EvalCallback` runs 3 deterministic episodes on a **separate** env that uses the training normalization stats without updating them.
- Each new best model is saved to `models/best/` along with its `vecnormalize.pkl`.

**Outputs**

| Output | Contents |
| --- | --- |
| `models/kurma_ppo.zip`, `models/vecnormalize.pkl` | Final policy and stats |
| `models/best/` | Best policy from evaluation |
| `logs/evaluations.npz` | Evaluation results |
| `ppo_quadruped_tensorboard/` | TensorBoard logs |

## Setup

Python 3.10 or newer. Tested with Python 3.12, MuJoCo 4.1.0, Gymnasium 1.4.0, Stable-Baselines3 2.9.2 and torch 2.15 (CPU) on Linux.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch   # optional: CPU-only torch, much smaller
pip install -r requirements.txt
```

A GPU is not needed: the networks are small and training is CPU-bound.

## Running

Run these from the repository root. Paths are resolved relative to `train.py`.

Train:

```bash
python train.py --timesteps 300000
```

Watch the included policy in the MuJoCo viewer (needs a display):

```bash
python train.py --play --steps 1000
```

Record a GIF offscreen (uses EGL, no display needed):

```bash
python train.py --gif assets/kurma_walk.gif --steps 300
```

Use a different checkpoint:

```bash
python train.py --play --model models/best/best_model.zip
```

Watch training curves:

```bash
tensorboard --logdir ppo_quadruped_tensorboard
```

Look at the model by itself:

```bash
python -m mujoco.viewer --mjcf=robot1.xml
```

## Results

The included policy came from a single run of 311k environment steps with seed 0, about 6 minutes of compute on a 6-core laptop CPU at roughly 880 steps/s.

**Evaluation reward over the run**

| Steps | Eval reward | What the robot does |
| --- | --- | --- |
| 50k–100k | about 200 | Stands still (collects only the alive bonus) |
| 150k | 417 | Starts moving forward |
| 200k | 1,984 | Walking |
| 300k | 3,431 | Walking faster |

**Deterministic rollouts of `models/kurma_ppo.zip` (3 seeds, 20 s each)**

| Measure | Result |
| --- | --- |
| Falls | None |
| Distance | 17.3–18.3 m forward, about 0.87–0.92 m/s |
| Sideways drift | About 3 m to the left, roughly a 10° heading drift |
| Body height | Averages 11.2 cm, lowest 9.6 cm |
| Tilt | Lowest `up_z` 0.94: the body stays close to level |
| Gait | Bounding at about 5.6 Hz. The rear feet are down about 40–44% of the time and the front feet about 23–32%. All four feet are off the ground for about 25% of the time |
| Foot slip | Feet in contact slide at about 0.15–0.19 m/s on average |

## Known limitations

- **One short training run.** These results come from one seed and 311k steps. There was no hyperparameter search and no comparison across seeds.
- **The gait is a fast bound, not a careful walk.** The reward only asks for forward speed, so the policy hops with a flight phase and some foot slip. For a calmer gait, add a target speed, foot-clearance or air-time terms, or a lower `action_scale`.
- **It drifts sideways.** The reward penalizes sideways speed and yaw rate only weakly, and there is no heading or position target.
- **Flat ground and ideal physics only.** There are no slopes, pushes, sensor noise, latency or actuator models, and no randomization of mass or friction. Do not expect the policy to transfer to hardware.
- **No steering.** There is no command input: the robot only learns to go forward.
- **The robot's physical parameters are guesses.** Masses come from default density, and the actuator gains and torque limits were picked to give a stable stance. None of them come from a real robot.
- **`--play` needs a display.** It uses the passive MuJoCo viewer. `--gif` needs EGL (`MUJOCO_GL=egl` is set automatically).

## History

The January 2025 version of this repo couldn't learn anything:
- The motors had no `ctrlrange`, so every command became zero torque.
- Each episode ended after one step, because the body started below the termination height.
- All the hinges turned around the vertical axis, so the legs couldn't reach the ground.
- The "foot" sensors sat on the body.
- `mujoco.viewer` was never imported.
- Evaluation shared the training env.
- It used the old `gym` API.

All of these were fixed in the December 2026 rewrite. The robot keeps its body size, leg names and link lengths (3/5/7 cm), but now has real hip and knee joints and position control.
