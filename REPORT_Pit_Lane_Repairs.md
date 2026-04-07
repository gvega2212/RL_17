## Pit Lane Repairs – Final Report

### 1. Introduction and problem setup

This assignment extends the original Q-table based solution for the `Pyrace-v1` environment into a Deep Q-Network (DQN), and then explores a series of improvements to the state representation, action space, and reward function in a new environment variant `Pyrace-v3`. Finally, I integrate an advanced reinforcement learning algorithm (PPO from Stable-Baselines3) to compare against the custom DQN and a random baseline.

The core environment simulates a car driving around a 2D race track, with sparse rewards for crashing or completing a lap. The agent must learn to navigate the track safely and efficiently using only local radar-like observations of the surroundings.

### 2. Part 1 – Vanilla DQN on `Pyrace-v1`

#### 2.1 Architecture and training process

The original Q-table solution (`Pyrace_RL_QTable.py`) discretizes the 5 radar readings from `RaceEnv` into buckets and learns a state–action value table over this discrete space. To scale beyond the Q-table, I implemented a vanilla DQN in `Pyrace_RL_DQN.py` that supports both environments:

- **Environment Selection**: The DQN script accepts an `--env` argument to select between:
  - `Pyrace-v1` (Part 1): 5D discrete observations, 3 actions, original sparse reward
  - `Pyrace-v3` (Part 2): 8D continuous observations, 4 actions, shaped reward

- **Network**: a fully connected MLP with two hidden layers of 64 ReLU units each. The input and output layer dimensions adapt automatically based on the chosen environment.
  - For `Pyrace-v1`: 5 inputs → 3 Q-values
  - For `Pyrace-v3`: 8 inputs → 4 Q-values
- **Training**: experience replay with a replay buffer of 100,000 transitions, minibatch size 64, and a TD(0) target:
  \[
  y = r + \gamma \max_{a'} Q_\theta(s', a')
  \]
  where the future term is zeroed when the episode terminates.
- **Hyperparameters**: discount factor \(\gamma = 0.99\), Adam optimizer with learning rate \(1 \times 10^{-3}\), and an \(\epsilon\)-greedy exploration schedule mirroring the original `get_explore_rate` (logarithmic decay, clamped between a minimum and maximum).
- **Training Command (Part 1)**: 
  ```bash
  python3 Pyrace_RL_DQN.py --env Pyrace-v1 --mode train --episodes 5000 --max-t 2000
  ```
- **Loop**: the main training loop interacts with the chosen environment, stores transitions, and calls `DQNAgent.replay()` at each step once the buffer is warm. Episode rewards are plotted and model checkpoints saved regularly.

#### 2.2 Evaluation against random baseline

To verify that the DQN actually learns, I measured performance against a random policy on the same `Pyrace-v1` environment and reward:

- **Random policy**:
  - Mean reward ≈ −9855 over 100 episodes.
  - Small standard deviation, indicating consistently poor behavior: the car almost always crashes quickly and rarely makes meaningful progress.
- **DQN policy** (trained checkpoint `dqn_3000.pth`, trained with `--env Pyrace-v1`):
  - Mean reward ≈ +2907 over 100 episodes.
  - Large standard deviation, reflecting a mix of crashes and successful runs where the car completes a lap and receives large positive reward.

The positive mean return and occasional large successes show that the DQN has learned a significantly better policy than random under the original, sparse reward.

### 3. Part 2 – Improved states, actions, and rewards

#### 3.1 Current design analysis

I analysed the baseline design in three dimensions:

- **State (observation)**: 5 discrete radar distances, each derived from ray-casting in `Car.check_radar` and quantized in `PyRace2D.observe`. `RaceEnv.observation_space` already exposes a `Box(0–10)` over these 5 integers, making the additional `state_to_bucket` in the Q-table redundant.
- **Actions**: 3 discrete actions (accelerate, steer left, steer right), with deceleration handled implicitly via friction in `Car.update`. There is no explicit BRAKE action.
- **Reward**: extremely sparse, with 0 at most steps, a large negative terminal reward on crash (`−10000 + distance`), and a large positive reward on goal (`+10000`). This is aligned with the ultimate objective but provides little guidance during the episode.

This analysis highlighted that while the baseline design is simple and works for Q-tables, it limits the expressiveness and learning efficiency for deep methods.

#### 3.2 Improved observations (`Pyrace-v3`)

To provide richer and better-scaled input for function approximation, I introduced `RaceEnvV3` and registered `Pyrace-v3`. The new 8-dimensional normalized state includes:

- 5 normalized radar distances (0–1), using the same ray directions but without coarse integer binning.
- Normalized speed (0–1).
- Normalized checkpoint index (0–1).
- Normalized distance to the next checkpoint (0–1).

All features are derived from existing simulator state (`Car` and checkpoint geometry) and scaled to `[0, 1]`. This preserves the original perception idea but exposes more continuous information and track progress to the agent. The DQN automatically adapts to this new input size, as it reads `state_size` from `env.observation_space`.

#### 3.3 Improved actions (BRAKE)

I extended the action space from 3 to 4 actions by adding an explicit BRAKE (`action == 3`) in `PyRace2D.action`. This action reduces speed more strongly than friction alone, allowing the agent to slow down aggressively when required (e.g., entering sharp corners).

The improved environment `RaceEnvV3` exposes `spaces.Discrete(4)`, and the DQN adjusts its output layer size via `action_size = env.action_space.n`. The original `RaceEnv` and Q-table code remain unchanged and still use 3 actions.

#### 3.4 Improved reward (shaping)

I redesigned `PyRace2D.evaluate` to provide dense shaping while preserving clear terminal incentives:

- **Terminal**:
  - Crash: fixed penalty of −2000.
  - Goal: fixed reward of +5000.
- **Shaping**:
  - Progress toward the next checkpoint via the change in distance (`prev_distance − cur_distance`), rewarding moving closer and mildly penalizing moving away.
  - A discrete bonus when a checkpoint is passed (using `check_flag`).
  - A small per-step penalty to encourage efficient lap completion.

This reward gives the agent immediate feedback about whether its local behavior is improving or worsening its position relative to the track, leading to more informative gradients during learning.

#### 3.5 Experimental results (improvements)

On `Pyrace-v3` with the improved state, actions, and reward, I compared a random policy to the trained DQN:

- **Random policy**:
  - Mean reward ≈ −2002, standard deviation ≈ 5.5 over 100 episodes.
  - Consistently poor behavior: frequent crashes, little checkpoint progress.
- **DQN policy** (trained on `Pyrace-v3` with shaped reward):
  - Mean reward ≈ +630, standard deviation ≈ 2692 over 100 episodes.
  - Substantial improvement over random: the agent regularly accumulates positive shaped reward by moving towards and passing checkpoints, and sometimes reaches high-return episodes.

This demonstrates that the combination of richer observations, BRAKE action, and shaped reward enables the DQN to learn a policy that clearly outperforms random behavior in the improved environment.

### 4. Part 4 – Advanced algorithm (SB3 PPO)

To explore a more advanced RL algorithm using a standard framework, I integrated Proximal Policy Optimization (PPO) from Stable-Baselines3:

- **Environment**: `Pyrace-v3` (`RaceEnvV3`), with 8-dimensional normalized observations and 4 discrete actions.
- **Algorithm**: SB3 PPO with an MLP policy (`MlpPolicy`), default hyperparameters.
- **Training**: 20,000 timesteps, saving the model as `models_SB3_PPO/ppo_pyrace_v3`.

We then evaluated the trained PPO agent over 50 episodes:

- PPO policy:
  - Mean reward ≈ −825.
  - Near-zero standard deviation, indicating very stable behavior.

Compared to the random baseline (≈ −2002) under the same shaped reward, PPO learns a stable, moderately performing policy. Compared to the custom DQN (mean ≈ +630, high variance), PPO is more conservative but substantially more consistent. This provides a useful contrast between a hand-tuned value-based method and a general-purpose policy-gradient method from a standard library.

### 5. Comments on key design choices

- I chose a simple, fully connected DQN architecture to keep the focus on the RL design rather than network complexity.
- The improved state and reward functions are designed to reuse existing simulator structure (radars, checkpoints, distances) and to remain low-dimensional and interpretable.
- The BRAKE action and shaped reward were tuned to enhance learning without changing the fundamental nature of the task.
- PPO was selected from SB3 because it is well-suited for discrete-action problems and widely recognized as a robust baseline, making it a good comparison point for the custom DQN.

### 6. Requirement-to-evidence map (assignment rubric alignment)

This section maps each requirement from the assignment brief to the exact implementation files and evidence artifacts.

| Assignment requirement | Implemented in | Evidence artifacts |
|---|---|---|
| Part 1 (60%): convert Q-table to vanilla DQN with replay | `Pyrace_RL_DQN.py` (`DQNNet`, `ReplayBuffer`, `DQNAgent`, `simulate_dqn`) | `Part1_DQN_Documentation.md`, `METRICS_SUMMARY.md` (Part 1 table), saved checkpoints `models_DQN_v01/dqn_*.pth`, reward plots `models_DQN_v01/rewards_*.png` |
| Part 2: improved states/observations | `gym_race/envs/race_env.py` (`RaceEnvV3`, 8D normalized observation) | `Part2_Improved_Observations.md`, `Part2_Eval_Improvements.md`, `METRICS_SUMMARY.md` (Part 2 table) |
| Part 2: improved actions (BRAKE) | `gym_race/envs/pyrace_2d.py` (`action == 3` BRAKE), `race_env.py` (`spaces.Discrete(4)`) | `Part2_Improved_Actions.md`, `Part2_Eval_Improvements.md` |
| Part 2: engineered reward function | `gym_race/envs/pyrace_2d.py` (`evaluate` shaped reward) | `Part2_Improved_Reward.md`, `Part2_Eval_Improvements.md`, `METRICS_SUMMARY.md` |
| Bonus: advanced algorithm migration | `Pyrace_SB3_PPO.py` | `Part4_Advanced_Algorithm_SB3_PPO.md`, `METRICS_SUMMARY.md` (Bonus table), saved model `models_SB3_PPO/ppo_pyrace_v3` |
| Reproducibility and execution | `requirements.txt`, `RUN_INSTRUCTIONS.md` | Quick smoke commands + full run commands documented for marker use |

### 7. Quick marker verification path

For fast grading reproducibility:

1. Install dependencies from `requirements.txt`.
2. Run smoke commands in `RUN_INSTRUCTIONS.md` (environment sanity + short DQN/PPO train).
3. Reproduce main experiments using full training/eval commands.
4. Validate claimed values against `METRICS_SUMMARY.md`.

### 8. Limitations and future work

- DQN variance remains high in some runs; adding a target network or Double DQN could improve stability while still close to vanilla DQN.
- PPO results are stable but conservative at the current training budget; longer training and tuned hyperparameters could improve mean returns.
- The current state design is still low-dimensional and hand-engineered; richer geometric features (or image-based policies) could further improve track generalization.

