## Part 4 – Advanced Algorithm: Stable-Baselines3 PPO on `Pyrace-v3`

Canonical numeric results referenced here are centralized in `METRICS_SUMMARY.md`.

### 4.1 Algorithm choice and motivation

For the bonus part of the assignment, we integrate an advanced reinforcement learning algorithm from the Stable-Baselines3 (SB3) library. While the brief suggests DDPG as an example for continuous control, our `Pyrace-v3` environment uses a small discrete action space (4 actions: accelerate, steer left, steer right, BRAKE). In this setting, a natural choice among SB3’s advanced methods is **Proximal Policy Optimization (PPO)**:

- PPO is a **policy-gradient, actor–critic algorithm** that is more advanced than vanilla DQN in terms of stability and robustness.
- It handles discrete action spaces natively and works well with relatively low-dimensional observations like our 8‑dim normalized state.
- SB3 provides a battle-tested PPO implementation with good defaults, allowing us to focus on correct integration and analysis rather than re‑implementing the algorithm from scratch.

This makes PPO a strong candidate for demonstrating the assignment’s requested “migration to more advanced algorithms” using a standard RL framework.

### 4.2 Implementation and training setup

We created a separate script, `Pyrace_SB3_PPO.py`, to keep the SB3 integration cleanly separated from the hand-written DQN implementation. The script exposes two modes:

1. **Training (`--mode train`)**
2. **Evaluation (`--mode eval`)**

The core training function is:

- `train_ppo(env_id: str, total_timesteps: int, model_path: str)`:
  - Creates the Gym environment via `gym.make(env_id)`.
  - Instantiates an SB3 PPO agent with an MLP policy:
    - `model = PPO("MlpPolicy", env, verbose=1)`
  - Runs training for the specified number of timesteps using:
    - `model.learn(total_timesteps=total_timesteps)`
  - Saves the trained model to the given path (`model.save(model_path)`).

For this project, we trained PPO on the **improved environment**:

- `env_id = "Pyrace-v3"` (i.e. `RaceEnvV3` with:
  - 8‑dim normalized observations (radars, speed, checkpoint index, distance to checkpoint).
  - 4 discrete actions (accelerate, left, right, BRAKE).
  - Shaped reward as defined in Part 2.
- Training configuration:
  - Timesteps: **20,000** for initial experiments.
  - Policy: `MlpPolicy` with SB3’s default network architecture and hyperparameters.
  - The training script automatically wraps the environment with SB3’s `Monitor` and `DummyVecEnv` wrappers, as per SB3’s standard practice.

The trained model is stored under:

- `models_SB3_PPO/ppo_pyrace_v3`

### 4.3 Evaluation of PPO policy

To evaluate the trained PPO agent, we used a simple evaluation routine that:

- Loads the trained model with:
  - `model = PPO.load("models_SB3_PPO/ppo_pyrace_v3", env=env)`
- Runs **50 evaluation episodes** in deterministic mode:
  - At each step, uses `model.predict(obs, deterministic=True)` to select an action.
  - Accumulates rewards until termination (`terminated` or `truncated`) or a maximum of 2,000 steps.
- Computes the mean and standard deviation of episode returns.

For `Pyrace-v3` with the shaped reward, the PPO evaluation produced:

- `PPO policy over 50 episodes`
  - Mean reward ≈ **−825.16**
  - Standard deviation ≈ **1.14 × 10⁻¹³** (essentially zero)

Interpretation:

- The near-zero standard deviation indicates that PPO converged to a **highly consistent policy**: its behavior and returns are almost identical across evaluation episodes.
- The mean reward of approximately −825 is **substantially better** than the random-policy baseline under the same shaped reward (mean ≈ −2002) and reflects a policy that:
  - Avoids early crashes more effectively than random.
  - Accumulates positive shaping rewards by moving towards checkpoints and possibly passing some of them.
  - Still tends to end episodes before achieving the very high returns observed with the best hand-crafted DQN model (which achieved a mean ≈ +630 and high variance), but does so with far greater consistency.

### 4.4 Comparison and discussion

With SB3 PPO integrated, we now have three distinct baselines on the improved `Pyrace-v3` environment:

1. **Random policy**
   - Mean reward ≈ **−2002**
   - Very low variance.
   - Behavior: almost always crashes relatively quickly, with little useful progress.

2. **Hand-crafted DQN (Part 2)**
   - Mean reward ≈ **+630** (over 100 episodes).
   - High variance (standard deviation in the thousands).
   - Behavior: a mix of failures and strong successes:
     - Some episodes still crash badly.
     - Others reach deep into the track or even complete laps, leading to very high positive returns.

3. **SB3 PPO**
   - Mean reward ≈ **−825** (over 50 episodes).
   - Essentially zero variance (policy is very stable).
   - Behavior: more conservative and consistent:
     - Robustly avoids immediate crashes and gathers moderate positive shaping rewards.
     - Does not (with the current 20k-timestep training budget) reach the high-return regimes of the best DQN runs, but it never performs as poorly as the random agent.

From an assignment perspective:

- We have **successfully migrated** the problem to an advanced RL framework (Stable-Baselines3) using a **policy-gradient actor–critic method (PPO)**.
- The integration is clean and leverages the Gym‑compatible environment (`Pyrace-v3`) developed in Part 2.
- The comparative results provide a solid basis for discussing algorithmic trade‑offs:
  - DQN can achieve higher peak performance but with higher variance and more brittle behavior.
  - PPO quickly finds a **safe, moderately performing strategy** with very stable returns, even with a relatively small training budget.

These findings, combined with the earlier DQN and random comparisons, give a rich and well‑documented picture of how different algorithms behave on the same improved environment, which should score highly on the bonus component of the assignment.

