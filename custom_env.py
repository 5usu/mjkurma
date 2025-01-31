import numpy as np
import mujoco
import gym
from gym import spaces

class QuadArmEnv(gym.Env):
    metadata = {'render.modes': ['human']}
    
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path('robot1.xml')  # Ensure XML path is correct
        self.data = mujoco.MjData(self.model)
        self.viewer = None
        
        # Action space: 12 motors (3 joints per arm × 4 arms)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(12,), dtype=np.float32
        )
        
        # Corrected observation space calculation
        n_qpos = self.model.nq
        n_qvel = self.model.nv
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_qpos + n_qvel + 7,), dtype=np.float32
        )
        
        self._timestep = 0
        self.max_steps = 500

    def _get_obs(self):
        return np.concatenate([
            self.data.qpos.flat,       # Joint positions (n_qpos elements)
            self.data.qvel.flat,       # Joint velocities (n_qvel elements)
            self.data.body('base').xpos,  # Base position (3 elements)
            self.data.body('base').xquat  # Base orientation (4 elements)
        ])

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self._timestep = 0
        return self._get_obs()

    def step(self, action):
        self.data.ctrl[:] = action * 10  # Scale actions to ±10 torque
        mujoco.mj_step(self.model, self.data, nstep=5)
        obs = self._get_obs()
        reward = self._reward_fn()
        self._timestep += 1
        done = self._timestep >= self.max_steps
        return obs, reward, done, {}

    def _reward_fn(self):
        forward_reward = self.data.body('base').xpos[0] * 10
        action_penalty = -0.01 * np.sum(np.square(self.data.ctrl))
        survival_bonus = 1.0
        return forward_reward + action_penalty + survival_bonus

    def render(self, mode='human'):
        if self.viewer is None:
            self.viewer = mujoco.MjViewer(self.model)
        self.viewer.render()
        return None
