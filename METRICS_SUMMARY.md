## Canonical Metrics Summary

This file is the single source of truth for quantitative results referenced across the report and part documents.

### Part 1 (`Pyrace-v1`, original setup)

| Policy | Episodes | Mean Return | Std Return | Checkpoint/Model |
|---|---:|---:|---:|---|
| Random baseline | 100 | -9854.90 | 104.60 | Random actions |
| DQN | 100 | 2907.45 | 8708.10 | `models_DQN_v01/dqn_3000.pth` |

Notes:
- Reward under original setup is sparse/terminal-heavy.
- Large DQN variance reflects a mix of crash episodes and high-return successful episodes.

### Part 2 (`Pyrace-v3`, improved state/action/reward)

| Policy | Episodes | Mean Return | Std Return | Checkpoint/Model |
|---|---:|---:|---:|---|
| Random baseline | 100 | -2002.09 | 5.51 | Random actions |
| DQN | 100 | 630.31 | 2692.10 | `models_DQN_v01/dqn_2000.pth` |

Notes:
- `Pyrace-v3` uses `RaceEnvV3` (8D normalized observations + BRAKE action + shaped reward).
- Positive DQN mean vs random baseline indicates meaningful learning under the improved setup.

### Bonus (SB3 PPO on `Pyrace-v3`)

| Policy | Episodes | Mean Return | Std Return | Checkpoint/Model |
|---|---:|---:|---:|---|
| PPO (SB3) | 50 | -825.16 | ~0.00 | `models_SB3_PPO/ppo_pyrace_v3` |

Notes:
- PPO is more stable/consistent than custom DQN in this run, but with lower peak returns.

### Reproducibility anchors

- Main scripts:
  - `Pyrace_RL_DQN.py`
  - `Pyrace_SB3_PPO.py`
  - `Pyrace_RL_QTable.py`
- Run guide:
  - `RUN_INSTRUCTIONS.md`
- Dependencies:
  - `requirements.txt`
