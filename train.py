from stable_baselines3 import PPO
from custom_env import QuadArmEnv

# Create environment
env = QuadArmEnv()

# Initialize PPO agent
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.0
)

# Train the agent
model.learn(total_timesteps=1_000_000)

# Save the trained model
model.save("quad_arm_ppo")

# Test the trained model
obs = env.reset()
for _ in range(1000):
    action, _states = model.predict(obs)
    obs, rewards, done, info = env.step(action)
    env.render()
    if done:
        obs = env.reset()
