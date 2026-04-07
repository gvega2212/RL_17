## Canonical Metrics Summary

This file is the single source of truth for quantitative results referenced across the report and part documents.

### Part 1 (`Pyrace-v1`, original setup)

**Training Conditions**:
- Environment: `Pyrace-v1` (5D discrete observations, 3 actions)
- Reward: Original sparse (terminal-only: -10000 on crash, +10000 on goal)
- Training command: `python3 Pyrace_RL_DQN.py --env Pyrace-v1 --mode train --episodes 5000 --max-t 2000`

| Policy | Episodes | Mean Return | Std Return | Checkpoint/Model |
|---|---:|---:|---:|---|
| Random baseline | 100 | -9854.90 | 104.60 | Random actions |
| DQN | 100 | 2907.45 | 8708.10 | `models_DQN_v01/dqn_3000.pth` |

Notes:
- Reward under original setup is sparse/terminal-heavy.
- Large DQN variance reflects a mix of crash episodes and high-return successful episodes.
- DQN trained with `--env Pyrace-v1` to ensure parity with Q-table baseline environment.

### Part 2 (`Pyrace-v3`, improved state/action/reward)

**Training Conditions**:
- Environment: `Pyrace-v3` (8D continuous normalized observations, 4 actions including BRAKE)
- Reward: Shaped with progress feedback (terminal: -2000 crash, +5000 goal, plus dense checkpoints/progress terms)
- Training command: `python3 Pyrace_RL_DQN.py --env Pyrace-v3 --mode train --episodes 2000 --max-t 2000`

| Policy | Episodes | Mean Return | Std Return | Checkpoint/Model |
|---|---:|---:|---:|---|
| Random baseline | 100 | -2002.09 | 5.51 | Random actions |
| DQN | 100 | 630.31 | 2692.10 | `models_DQN_v01/dqn_2000.pth` |

Notes:
- `Pyrace-v3` uses `RaceEnvV3` (8D normalized observations + BRAKE action + shaped reward).
- Positive DQN mean vs random baseline indicates meaningful learning under the improved setup.
- Shaped reward provides denser feedback during training, enabling the DQN to better distinguish progress.

### Bonus (SB3 PPO on `Pyrace-v3`)

**Training Conditions**:
- Environment: `Pyrace-v3` (same as Part 2)
- Reward: Shaped (same as Part 2)
- Training command: `python3 Pyrace_SB3_PPO.py --mode train --timesteps 20000 --model-path models_SB3_PPO/ppo_pyrace_v3`

| Policy | Episodes | Mean Return | Std Return | Checkpoint/Model |
|---|---:|---:|---:|---|
| PPO (SB3) | 50 | -825.16 | ~0.00 | `models_SB3_PPO/ppo_pyrace_v3` |

Notes:
- PPO is more stable/consistent than custom DQN in this run, but with lower peak returns.
- Trained on the same improved environment (`Pyrace-v3`) as Part 2 for direct comparison.

### Reproducibility anchors

- Main scripts:
  - `Pyrace_RL_DQN.py`
  - `Pyrace_SB3_PPO.py`
  - `Pyrace_RL_QTable.py`
- Run guide:
  - `RUN_INSTRUCTIONS.md`
- Dependencies:
  - `requirements.txt`
