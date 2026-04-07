## How to Run the Pit Lane Repairs Project

All commands below are written from the assignment root:

```bash
cd "RLI_17_A0"
```

For headless execution and stable matplotlib/font caches, use:

```bash
export SDL_VIDEODRIVER=dummy
export MPLCONFIGDIR=.mplconfig
export XDG_CACHE_HOME=.cache
```

### 1. Install dependencies

```bash
python3 -m pip install --user -r requirements.txt
```

### 2. Quick smoke checks (recommended before long runs)

Environment registration and asset sanity:

```bash
python3 -c "import gymnasium as gym; import gym_race; e1=gym.make('Pyrace-v1'); e3=gym.make('Pyrace-v3'); print('OK:', e1.spec.id, e3.spec.id); e1.close(); e3.close()"
```

Short DQN smoke train:

```bash
python3 Pyrace_RL_DQN.py --mode train --episodes 2 --max-t 200
```

Short PPO smoke train:

```bash
python3 Pyrace_SB3_PPO.py --mode train --timesteps 200 --model-path models_SB3_PPO/ppo_pyrace_v3_smoke
```

### 3. Original Q-table baseline (Pyrace-v1)

```bash
python3 Pyrace_RL_QTable.py
```

Note: this script uses the original long training/play configuration and can run for a long time unless you adjust the bottom section of `Pyrace_RL_QTable.py`.

### 4. Vanilla DQN (Part 1, original setup with Pyrace-v1)

Train:

```bash
python3 Pyrace_RL_DQN.py --env Pyrace-v1 --mode train --episodes 5000 --max-t 2000
```

Evaluate (replace checkpoint path as needed):

```bash
python3 Pyrace_RL_DQN.py --env Pyrace-v1 --mode eval --episodes 10 --max-t 2000 --model-path models_DQN_v01/dqn_3000.pth
```

### 5. Improved DQN (Part 2, enhanced with Pyrace-v3: richer observations, BRAKE action, shaped reward)

```bash
python3 Pyrace_RL_DQN.py --env Pyrace-v3 --mode train --episodes 2000 --max-t 2000
```

Evaluate trained Part 2 model:

```bash
python3 Pyrace_RL_DQN.py --env Pyrace-v3 --mode eval --episodes 10 --max-t 2000 --model-path models_DQN_v01/dqn_2000.pth
```

### 6. Advanced algorithm – SB3 PPO (Bonus, Pyrace-v3)

Train:

```bash
python3 Pyrace_SB3_PPO.py --mode train --timesteps 20000 --model-path models_SB3_PPO/ppo_pyrace_v3
```

Evaluate:

```bash
python3 Pyrace_SB3_PPO.py --mode eval --model-path models_SB3_PPO/ppo_pyrace_v3
```

