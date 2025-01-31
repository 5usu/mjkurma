import gym
from gym import spaces
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
import time  # Import time to control rendering speed

class QuadrupedEnv(gym.Env):
    metadata = {'render.modes': ['human']}
    
    def __init__(self):
        super(QuadrupedEnv, self).__init__()
        
        # Load model from XML
        self.model = mujoco.MjModel.from_xml_path('robot1.xml')
        self.data = mujoco.MjData(self.model)
        self.viewer = None

        # Action and observation space
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, 
            shape=(12,), dtype=np.float32  # 12 motors
        )
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(48,), dtype=np.float32
        )

        self._max_episode_steps = 1000
        self.current_step = 0

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.current_step = 0
        return self._get_obs()
    
    def step(self, action):
        self._apply_action(action)
        mujoco.mj_step(self.model, self.data)
        
        obs = self._get_obs()
        reward = self._get_reward()
        done = self._get_done()
        info = {}
        
        self.current_step += 1
        return obs, reward, done, info

    def _get_obs(self):
        return np.concatenate([
            self.data.qpos.flat,
            self.data.qvel.flat,
            self.data.sensordata.flat
        ])
    
    def _apply_action(self, action):
        ctrl_range = self.model.actuator_ctrlrange
        scaled_action = np.clip(action, -1, 1)
        scaled_action = (scaled_action + 1) * (ctrl_range[:, 1] - ctrl_range[:, 0]) / 2 + ctrl_range[:, 0]
        self.data.ctrl[:] = scaled_action

    def _get_reward(self):
        base_height = self.data.qpos[2]
        orientation = self.data.qpos[3:7]
        upright_reward = 2.0 * orientation[0]**2 - 1.0
        height_reward = np.clip(2.0 * (base_height - 0.05), 0, 1)
        ang_vel = self.data.qvel[3:6]
        stability_penalty = -0.1 * np.linalg.norm(ang_vel)
        energy_penalty = -0.01 * np.sum(np.square(self.data.ctrl))
        contact_bonus = 0.1 * np.sum(self.data.sensordata[-4:])
        return upright_reward + height_reward + stability_penalty + energy_penalty + contact_bonus

    def _get_done(self):
        base_height = self.data.qpos[2]
        orientation = self.data.qpos[3:7]
        return (
            base_height < 0.05 or 
            abs(orientation[0]) < 0.7 or
            self.current_step >= self._max_episode_steps
        )

    def render(self, mode='human'):
        if self.viewer is None:
            # Corrected the viewer initialization
            self.viewer = mujoco.viewer.MujocoViewer(self.model, self.data)
        self.viewer.render()

if __name__ == "__main__":
    env = QuadrupedEnv()
    
    eval_callback = EvalCallback(
        env,
        best_model_save_path='./best_model/',
        log_path='./logs/',
        eval_freq=5000,
        deterministic=True,
        render=False
    )

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./ppo_quadruped_tensorboard/",
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        learning_rate=3e-4
    )

    print("Starting training...")
    model.learn(
        total_timesteps=1_000_000,
        callback=eval_callback,
        tb_log_name="first_run"
    )
    
    model.save("quadruped_ppo")
    print("Training complete!")

    # Updated demo loop using launch_passive for rendering
    obs = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 5.0  # Adjust camera distance as needed
        for _ in range(1000):
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, done, info = env.step(action)
            viewer.sync()  # Update the viewer
            time.sleep(0.01)  # Control simulation speed
            if done:
                obs = env.reset()
