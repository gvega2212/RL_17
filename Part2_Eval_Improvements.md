## Part 2 – Evaluation of State, Action, and Reward Improvements

Canonical numeric results referenced here are centralized in `METRICS_SUMMARY.md`.

### 3.5 Experiments and comparison

To assess the impact of the Part 2 improvements (richer observations, extended action space with BRAKE, and shaped reward), we ran targeted experiments comparing a random policy to the trained DQN on the enhanced environment `Pyrace-v3` with the new reward function.

#### Experimental setup

- **Environment**: `Pyrace-v3` (implemented as `RaceEnvV3`), which provides:
  - An 8‑dimensional normalized observation vector:
    - 5 normalized radar distances (0–1).
    - Normalized speed.
    - Normalized checkpoint index.
    - Normalized distance to the next checkpoint.
  - A discrete action space with 4 actions:
    - Accelerate, steer left, steer right, and explicit BRAKE.
  - A shaped reward function that:
    - Gives a large negative reward on crash (−2000) and a large positive reward on goal (+5000).
    - Provides dense intermediate feedback based on changes in distance to the next checkpoint and checkpoint crossings.
    - Includes a small per‑step penalty to encourage efficient lap completion.

- **Training configuration (DQN)**:
  - Same DQN architecture and hyperparameters as in Part 1, but adapted to the 8‑dimensional state and 4‑action output:
    - Two hidden layers of 64 units with ReLU activations.
    - Adam optimizer with learning rate \(1 \times 10^{-3}\).
    - Discount factor \(\gamma = 0.99\).
    - Batch size 64, replay buffer of 100,000 transitions.
    - \(\epsilon\)-greedy exploration with logarithmic decay (min \(\epsilon = 0.001\)).
  - Training run:
    - 2,000 episodes, maximum 2,000 steps per episode.
    - Periodic saving of models and reward plots (`dqn_500.pth`, `dqn_1000.pth`, …, `dqn_2000.pth`).
    - During training the average reward over the last 100 episodes stabilized near −2002, reflecting that the shaped reward is centered around negative values when the agent does not yet consistently reach the goal but also does not crash immediately.

- **Evaluation protocol**:
  - For both policies we evaluated over 100 episodes, each up to 2,000 steps, using the same environment and reward:
    1. **Random policy**:
       - At each step, sampled a uniform random action from the 4‑action space (`env.action_space.sample()`).
    2. **Trained DQN policy**:
       - Loaded checkpoint `models_DQN_v01/dqn_2000.pth`.
       - Used a near‑greedy policy with \(\epsilon = 0.01\) (almost always taking the argmax‑Q action).
  - Episode return was defined as the sum of rewards from reset until termination (crash, goal, or truncation), matching the training objective.

#### Quantitative results

- **Random policy (baseline)**
  - Mean episode reward ≈ **−2002.09**
  - Standard deviation ≈ **5.51**
  - Interpretation:
    - Returns are tightly clustered just below −2000, which is consistent with the shaped reward:
      - The random agent usually crashes fairly quickly, incurring the −2000 crash penalty plus a few small shaping terms.
    - Low variance indicates that behavior is consistently poor: the agent almost never makes meaningful progress towards checkpoints or the goal.

- **DQN policy (enhanced state, actions, and reward)**
  - Mean episode reward ≈ **+630.31**
  - Standard deviation ≈ **2692.10**
  - Interpretation:
    - Positive mean reward shows that, on average, the DQN agent achieves substantially better returns than the random baseline, thanks to:
      - More frequent checkpoint crossings and progress towards the goal.
      - Occasional episodes where it approaches or reaches the goal and accumulates large positive shaped rewards.
    - The large standard deviation reflects a mix of outcomes:
      - Some episodes still end in crashes with strongly negative returns.
      - Many episodes reach far higher returns than the random baseline, pulling the average into positive territory.

#### Comparison and discussion

- **State and action changes alone (before shaping)**:
  - Earlier experiments with `Pyrace-v3` but the original sparse reward showed only marginal improvement over random behavior: average returns remained close to the random baseline, suggesting that richer observations and a BRAKE action by themselves are not enough when the reward signal remains extremely sparse.
  - This motivated the redesign of the reward function to provide dense progress feedback.

- **Impact of the shaped reward combined with improved state/actions**:
  - With the new reward function, the DQN’s mean return (~+630) is **more than 2,600 points higher** than the random baseline (~−2002), even though both are evaluated under exactly the same environment and reward.
  - This indicates that the agent is:
    - Learning to systematically move towards checkpoints rather than aimlessly driving or quickly crashing.
    - Occasionally chaining together enough progress to achieve very high episodic returns.
  - The increased variance is expected: as the policy becomes more capable, it sometimes “succeeds big” (large positive returns), which naturally broadens the distribution of returns.

Overall, these experiments show that the combination of:

1. **Richer, normalized observations** (including speed and checkpoint information),
2. **An extended action space with an explicit BRAKE action**, and
3. **A shaped reward aligned with track progress and safety**

enables DQN to learn a policy that clearly outperforms a random agent on the same task. This directly supports the assignment’s objectives for Part 2: not only have we proposed and implemented improved states, actions, and rewards, but we have also empirically demonstrated their impact on learning performance.

