import os
import math
import random
import argparse
from collections import deque

import numpy as np
import matplotlib

matplotlib.use("Agg")  # avoid GUI backend issues
import matplotlib.pyplot as plt

import gymnasium as gym
import gym_race

import torch
import torch.nn as nn
import torch.optim as optim

"""
Vanilla DQN for Pyrace Environment

This script implements a vanilla Deep Q-Network that adapts to different environment variants:
  - Pyrace-v1: Original environment with 5D discrete observations, 3 actions, sparse reward (Part 1)
  - Pyrace-v3: Improved environment with 8D continuous observations, 4 actions, shaped reward (Part 2)

Usage:
    Part 1 (original setup): python3 Pyrace_RL_DQN.py --env Pyrace-v1 --mode train --episodes 5000 --max-t 2000
    Part 2 (improved setup): python3 Pyrace_RL_DQN.py --env Pyrace-v3 --mode train --episodes 2000 --max-t 2000
    Evaluate: python3 Pyrace_RL_DQN.py --env Pyrace-v1 --mode eval --episodes 10 --model-path models_DQN_v01/dqn_3000.pth

The network architecture automatically adapts to the input and output dimensions of the chosen environment.
"""

VERSION_NAME = "DQN_v01"

REPORT_EPISODES = 500  # how often to save models / plots
DISPLAY_EPISODES = 100  # how often to render


def set_global_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DQNNet(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.vstack(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.vstack(next_states),
            np.array(dones, dtype=np.bool_),
        )

    def __len__(self):
        return len(self.memory)


class DQNAgent:
    def __init__(
        self,
        state_size,
        action_size,
        gamma=0.99,
        lr=1e-3,
        batch_size=64,
        memory_capacity=100_000,
        min_epsilon=0.01,
        max_epsilon=1.0,
        decay_factor=10_000.0,
        device=None,
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.batch_size = batch_size

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_net = DQNNet(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        self.memory = ReplayBuffer(memory_capacity)

        self.min_epsilon = min_epsilon
        self.max_epsilon = max_epsilon
        self.decay_factor = decay_factor

    def get_epsilon(self, t):
        # Similar functional form to original get_explore_rate
        return max(
            self.min_epsilon,
            min(self.max_epsilon, 1.0 - math.log10((t + 1) / self.decay_factor)),
        )

    def act(self, state, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.action_size)

        state_tensor = torch.from_numpy(state.astype(np.float32)).unsqueeze(0).to(
            self.device
        )
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(
            self.batch_size
        )

        states = torch.from_numpy(states.astype(np.float32)).to(self.device)
        next_states = torch.from_numpy(next_states.astype(np.float32)).to(self.device)
        actions = torch.from_numpy(actions.astype(np.int64)).unsqueeze(1).to(
            self.device
        )
        rewards = torch.from_numpy(rewards).to(self.device)
        dones = torch.from_numpy(dones.astype(np.float32)).to(self.device)

        # Current Q values for taken actions
        q_values = self.policy_net(states).gather(1, actions).squeeze(1)

        # Target Q values
        with torch.no_grad():
            next_q_values = self.policy_net(next_states).max(1)[0]
            targets = rewards + self.gamma * next_q_values * (1.0 - dones)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def save(self, path):
        torch.save(self.policy_net.state_dict(), path)

    def load(self, path):
        self.policy_net.load_state_dict(torch.load(path, map_location=self.device))
        self.policy_net.to(self.device)


def simulate_dqn(
    env,
    agent,
    num_episodes,
    max_t,
    render=False,
    report_episodes=REPORT_EPISODES,
    display_episodes=DISPLAY_EPISODES,
):
    total_rewards = []
    window = 100
    max_reward = -10_000.0

    if not os.path.exists(f"models_{VERSION_NAME}"):
        os.makedirs(f"models_{VERSION_NAME}")

    # Ensure environment is in the desired render mode
    env.set_view(render)

    for episode in range(num_episodes):
        obs, _ = env.reset()
        state = obs.astype(np.float32)
        total_reward = 0.0

        epsilon = agent.get_epsilon(episode)

        for t in range(max_t):
            action = agent.act(state, epsilon)
            next_obs, reward, done, _, info = env.step(action)
            next_state = next_obs.astype(np.float32)

            agent.remember(state, action, reward, next_state, done)
            agent.replay()

            total_reward += reward
            state = next_state

            if (episode % display_episodes == 0) or render:
                env.set_msgs(
                    [
                        "SIMULATE (DQN)",
                        f"Episode: {episode}",
                        f"Time steps: {t}",
                        f"check: {info['check']}",
                        f"dist: {info['dist']}",
                        f"crash: {info['crash']}",
                        f"Reward: {total_reward:.0f}",
                        f"Max Reward: {max_reward:.0f}",
                    ]
                )
                env.render()

            if done or t >= max_t - 1:
                if total_reward > max_reward:
                    max_reward = total_reward
                break

        total_rewards.append(total_reward)

        if (episode + 1) % report_episodes == 0:
            recent = total_rewards[-window:] if len(total_rewards) >= window else total_rewards
            avg_recent = sum(recent) / len(recent)
            print(
                f"Episode {episode+1}: "
                f"reward={total_reward:.1f}, "
                f"avg_reward_last_{len(recent)}={avg_recent:.1f}"
            )

            plt.figure()
            plt.plot(total_rewards)
            plt.ylabel("Episode reward")
            plt.xlabel("Episode")
            plt.title("DQN Training Rewards")
            plt.tight_layout()
            plot_path = f"models_{VERSION_NAME}/rewards_{episode+1}.png"
            plt.savefig(plot_path)
            plt.close()

            model_path = f"models_{VERSION_NAME}/dqn_{episode+1}.pth"
            agent.save(model_path)
            print(f"Episode {episode+1}: model saved to {model_path}, plot to {plot_path}")


def evaluate_dqn(env, agent, num_episodes, max_t):
    env.set_view(True)
    for episode in range(num_episodes):
        obs, _ = env.reset()
        state = obs.astype(np.float32)
        total_reward = 0.0

        # Near-greedy policy
        epsilon = 0.01

        for t in range(max_t):
            action = agent.act(state, epsilon)
            next_obs, reward, done, _, info = env.step(action)
            next_state = next_obs.astype(np.float32)

            total_reward += reward
            state = next_state

            env.set_msgs(
                [
                    "EVALUATE (DQN)",
                    f"Episode: {episode}",
                    f"Time steps: {t}",
                    f"check: {info['check']}",
                    f"dist: {info['dist']}",
                    f"crash: {info['crash']}",
                    f"Reward: {total_reward:.0f}",
                ]
            )
            env.render()

            if done or t >= max_t - 1:
                print(f"Evaluate Episode {episode}: reward={total_reward:.2f}")
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DQN agent for Pyrace environment")
    parser.add_argument(
        "--mode",
        choices=["train", "eval"],
        default="train",
        help="Run training or evaluation.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20_000,
        help="Number of episodes for training or evaluation.",
    )
    parser.add_argument(
        "--max-t",
        type=int,
        default=2_000,
        help="Maximum steps per episode.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="",
        help="Path to model weights for evaluation or warm-start training.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--env",
        choices=["Pyrace-v1", "Pyrace-v3"],
        default="Pyrace-v3",
        help="Environment variant: v1 for Part 1 (original, 5D discrete, 3 actions, sparse reward), v3 for Part 2 (improved, 8D continuous, 4 actions, shaped reward).",
    )
    args = parser.parse_args()

    set_global_seeds(args.seed)

    # Select environment based on --env argument
    # Pyrace-v1: Original setup (Part 1)
    # Pyrace-v3: Improved setup with richer observations, BRAKE action, shaped reward (Part 2)
    env = gym.make(args.env).unwrapped
    print(f"Training on environment: {args.env}")

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    # Approximate original decay factor using number of buckets product / 10
    # (11^5 / 10 ≈ 16105.1); we use a nearby value for epsilon schedule
    decay_factor = 16_000.0

    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        gamma=0.99,
        lr=1e-3,
        batch_size=64,
        memory_capacity=100_000,
        min_epsilon=0.001,
        max_epsilon=1.0,
        decay_factor=decay_factor,
    )

    # Optionally warm-start from an existing model
    if args.model_path and os.path.exists(args.model_path):
        print(f"Loading model from {args.model_path}")
        agent.load(args.model_path)

    if args.mode == "train":
        simulate_dqn(env, agent, num_episodes=args.episodes, max_t=args.max_t)
    else:
        if not args.model_path:
            raise SystemExit(
                "Evaluation mode requires --model-path pointing to trained weights."
            )
        evaluate_dqn(env, agent, num_episodes=args.episodes, max_t=args.max_t)

