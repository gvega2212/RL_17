import argparse

import gymnasium as gym
import gym_race
from stable_baselines3 import PPO


def train_ppo(env_id: str, total_timesteps: int, model_path: str):
    env = gym.make(env_id)
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    model.save(model_path)
    env.close()


def evaluate_ppo(env_id: str, model_path: str, n_episodes: int = 20, max_steps: int = 2000):
    import numpy as np

    env = gym.make(env_id)
    model = PPO.load(model_path, env=env)

    returns = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        for _ in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        returns.append(total_reward)

    env.close()
    print(f"PPO policy over {n_episodes} episodes")
    print("  mean reward:", float(np.mean(returns)))
    print("  std  reward:", float(np.std(returns)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PPO agent for Pyrace-v3 using Stable-Baselines3")
    parser.add_argument(
        "--mode",
        choices=["train", "eval"],
        default="train",
        help="Run training or evaluation.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=100_000,
        help="Number of timesteps for training.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models_SB3_PPO/ppo_pyrace_v3",
        help="Path to save/load PPO model.",
    )
    args = parser.parse_args()

    if args.mode == "train":
        train_ppo("Pyrace-v3", args.timesteps, args.model_path)
    else:
        evaluate_ppo("Pyrace-v3", args.model_path)

