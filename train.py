"""Train the Kurma quadruped (robot1.xml) to walk forward with PPO.

    python train.py                       # train (default 3M steps), saves to ./models
    python train.py --timesteps 500000    # shorter run
    python train.py --play                # watch the trained policy in the MuJoCo viewer
    python train.py --gif assets/kurma_walk.gif   # record a GIF offscreen
"""
import argparse
import os
import sys
import time
from pathlib import Path

if "--gif" in sys.argv:  # MuJoCo picks its GL backend at import time: render headless via EGL
    os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

HERE = Path(__file__).resolve().parent
XML_PATH = HERE / "robot1.xml"
MODEL_DIR = HERE / "models"


class QuadrupedEnv(gym.Env):
    """Walk forward (+x) without falling over.

    Actions are 12 values in [-1, 1]: offsets from the standing pose, scaled by
    ``action_scale`` radians, sent as position targets to the joint actuators.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, frame_skip=10, max_episode_steps=1000,
                 action_scale=0.5, reset_noise=0.05):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.dt = self.model.opt.timestep * frame_skip  # 0.02 s -> 50 Hz control
        self.max_episode_steps = max_episode_steps
        self.action_scale = action_scale
        self.reset_noise = reset_noise

        key = self.model.key("home")
        self.home_qpos = key.qpos.copy()
        self.home_ctrl = key.ctrl.copy()
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0]
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1]

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.model.nu,), dtype=np.float32)
        obs_dim = 1 + 4 + 3 + 3 + 12 + 12 + 4 + 12
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        self._touch_adr = [self.model.sensor(f"{leg}_contact").adr[0] for leg in ("fr", "fl", "bl", "br")]
        self._vel_adr = self.model.sensor("base_velocity").adr[0]
        self._gyro_adr = self.model.sensor("base_gyro").adr[0]
        self._base_id = self.model.body("base").id
        self.prev_action = np.zeros(self.model.nu)
        self.steps = 0
        self._viewer = None
        self._renderer = None
        self._cam = None

    # ---------------------------------------------------------------- helpers
    def _upright(self):
        """z component of the body's up axis (1 = level, 0 = on its side)."""
        return self.data.xmat[self._base_id][8]

    def _get_obs(self):
        d = self.data
        touch = np.array([d.sensordata[a] for a in self._touch_adr])
        return np.concatenate([
            [d.qpos[2]],                               # body height
            d.qpos[3:7],                               # body orientation quaternion
            d.sensordata[self._vel_adr:self._vel_adr + 3],    # body-frame linear velocity
            d.sensordata[self._gyro_adr:self._gyro_adr + 3],  # body-frame angular velocity
            d.qpos[7:] - self.home_qpos[7:],           # joint angles relative to standing pose
            0.1 * d.qvel[6:],                          # joint velocities (scaled)
            (touch > 0.01).astype(np.float64),         # foot contacts
            self.prev_action,
        ]).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        n = self.reset_noise
        self.data.qpos[7:] += self.np_random.uniform(-n, n, size=self.model.nu)
        self.data.qvel[:] = self.np_random.uniform(-n, n, size=self.model.nv)
        mujoco.mj_forward(self.model, self.data)
        self.prev_action = np.zeros(self.model.nu)
        self.steps = 0
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        target = self.home_ctrl + self.action_scale * action
        self.data.ctrl[:] = np.clip(target, self.ctrl_low, self.ctrl_high)

        x_before = self.data.qpos[0]
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self.steps += 1

        vx = (self.data.qpos[0] - x_before) / self.dt
        vy = self.data.qvel[1]
        yaw_rate = self.data.qvel[5]
        up = self._upright()
        z = self.data.qpos[2]

        terms = {
            "forward": 4.0 * vx,
            "alive": 0.2,
            "lateral": -1.0 * abs(vy),
            "yaw": -0.05 * abs(yaw_rate),
            "tilt": -0.5 * (1.0 - up),
            "smooth": -0.02 * float(np.sum(np.square(action - self.prev_action))),
            "effort": -0.005 * float(np.sum(np.square(action))),
        }
        reward = float(sum(terms.values()))
        self.prev_action = action

        terminated = bool(z < 0.06 or up < 0.6 or not np.all(np.isfinite(self.data.qpos)))
        truncated = self.steps >= self.max_episode_steps
        info = {"x_velocity": vx, "x_position": self.data.qpos[0], **{f"r_{k}": v for k, v in terms.items()}}
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.cam.lookat[:] = self.data.qpos[:3]
            self._viewer.sync()
            return None
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, 360, 480)
                self._cam = mujoco.MjvCamera()
                self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.75, 120, -25
            self._cam.lookat[:] = [self.data.qpos[0], self.data.qpos[1], 0.06]
            self._renderer.update_scene(self.data, self._cam)
            return self._renderer.render()
        return None

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ---------------------------------------------------------------------- training
class SaveVecNormalize(BaseCallback):
    """Save the observation-normalization stats next to each new best model."""

    def __init__(self, venv, path):
        super().__init__()
        self.venv, self.path = venv, Path(path)

    def _on_step(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.venv.save(str(self.path))
        return True


def train(timesteps, n_envs, seed):
    MODEL_DIR.mkdir(exist_ok=True)
    venv = VecNormalize(make_vec_env(QuadrupedEnv, n_envs=n_envs, seed=seed),
                        norm_obs=True, norm_reward=True, clip_obs=10.0)
    # A separate env for evaluation; EvalCallback copies the normalization stats into it.
    eval_env = VecNormalize(make_vec_env(QuadrupedEnv, n_envs=1, seed=seed + 1000),
                            norm_obs=True, norm_reward=False, training=False)
    eval_callback = EvalCallback(
        eval_env,
        callback_on_new_best=SaveVecNormalize(venv, MODEL_DIR / "best" / "vecnormalize.pkl"),
        best_model_save_path=str(MODEL_DIR / "best"),
        log_path=str(HERE / "logs"),
        eval_freq=max(25_000 // n_envs, 1),
        n_eval_episodes=3,
        deterministic=True,
    )
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=1024,
        batch_size=512,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        learning_rate=3e-4,
        policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.0),
        tensorboard_log=str(HERE / "ppo_quadruped_tensorboard"),
        seed=seed,
        device="cpu",
        verbose=1,
    )
    print(f"Starting training for {timesteps:,} steps on {n_envs} envs...")
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=eval_callback, tb_log_name="kurma")
    print(f"Training complete in {(time.time() - t0) / 60:.1f} min")
    model.save(MODEL_DIR / "kurma_ppo")
    venv.save(str(MODEL_DIR / "vecnormalize.pkl"))


def load_policy(model_path):
    """Load a PPO model and the vecnormalize.pkl saved in the same folder."""
    model = PPO.load(model_path, device="cpu")
    stats = VecNormalize.load(str(Path(model_path).parent / "vecnormalize.pkl"), make_vec_env(QuadrupedEnv, n_envs=1))
    stats.training = False
    return model, stats


def run_policy(model, stats, env, steps, on_frame=None):
    obs, _ = env.reset(seed=0)
    x0, total_reward = env.data.qpos[0], 0.0
    for _ in range(steps):
        action, _ = model.predict(stats.normalize_obs(obs), deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if on_frame:
            on_frame()
        if terminated or truncated:
            break
    dist = env.data.qpos[0] - x0
    print(f"steps={env.steps} distance={dist:.3f} m avg_speed={dist / (env.steps * env.dt):.3f} m/s "
          f"reward={total_reward:.1f} fell={terminated}")
    return dist


def play(model_path, steps):
    model, stats = load_policy(model_path)
    env = QuadrupedEnv(render_mode="human")
    run_policy(model, stats, env, steps, on_frame=lambda: time.sleep(env.dt))
    env.close()


def record_gif(model_path, out, steps, every=2):
    import imageio.v2 as imageio
    model, stats = load_policy(model_path)
    env = QuadrupedEnv(render_mode="rgb_array")
    frames = []
    counter = {"i": 0}

    def grab():
        if counter["i"] % every == 0:
            frames.append(env.render())
        counter["i"] += 1

    run_policy(model, stats, env, steps, on_frame=grab)
    env.close()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, duration=1000 * env.dt * every, loop=0)
    print(f"wrote {out} ({len(frames)} frames)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--timesteps", type=int, default=3_000_000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--play", action="store_true", help="watch a trained policy in the viewer")
    p.add_argument("--gif", metavar="PATH", help="record a GIF of a trained policy (offscreen)")
    p.add_argument("--model", default=str(MODEL_DIR / "kurma_ppo.zip"))
    p.add_argument("--steps", type=int, default=500, help="control steps for --play / --gif")
    args = p.parse_args()

    if args.gif:
        record_gif(args.model, args.gif, args.steps)
    elif args.play:
        play(args.model, args.steps)
    else:
        train(args.timesteps, args.n_envs, args.seed)
