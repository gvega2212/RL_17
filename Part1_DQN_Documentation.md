## Part 1 – DQN Implementation (Pit Lane Repairs)

Canonical numeric results referenced here are centralized in `METRICS_SUMMARY.md`.

### 1. DQN architecture and hyperparameters

For Part 1, I implemented a vanilla Deep Q‑Network (DQN) in PyTorch in `Pyrace_RL_DQN.py` that can be trained on either the original or improved environment setup.

**Part 1 Setup (Pyrace-v1)**: The DQN takes as input the 5‑dimensional radar observation returned by `RaceEnv` (discrete distances along 5 rays around the car), and outputs a 3‑dimensional vector of Q‑values, one per discrete action (accelerate, steer left, steer right). This is the "vanilla" setup matching the original Q‑table baseline environment.

To train Part 1 on the original environment:
```bash
python3 Pyrace_RL_DQN.py --env Pyrace-v1 --mode train --episodes 5000 --max-t 2000
```

The DQN uses a simple fully connected architecture with two hidden layers of 64 units each and ReLU activations. This is a standard multilayer perceptron configuration that is expressive enough for the small state space but still lightweight to train. The architecture automatically adapts its input and output layer sizes based on the chosen environment:
- **Pyrace-v1**: 5 inputs (radar distances), 3 outputs (actions)
- **Pyrace-v3**: 8 inputs (improved observations), 4 outputs (including BRAKE)

I train the network with the Adam optimizer (learning rate \\(1 \\times 10^{-3}\\)), a discount factor \\(\\gamma = 0.99\\), batch size 64, and a replay buffer of 100,000 transitions. Exploration is handled with an \\(\\epsilon\\)-greedy policy where \\(\\epsilon\\) decays logarithmically from 1.0 towards a minimum of 0.001, using essentially the same functional form as the original `get_explore_rate` schedule so that the exploration dynamics remain comparable to the Q‑table version.

### 2. Experience replay and training procedure

Instead of updating a Q‑table entry directly at each step, we store transitions in a replay buffer and train the network on random minibatches. Each transition consists of \((s, a, r, s', \text{done})\), where the state and next state are the raw 5‑dimensional observations cast to `float32`. Once the buffer contains enough samples to form a batch, I repeatedly sample minibatches and perform gradient updates.

For each minibatch, I compute the standard 1‑step DQN target
\[
y = r + \gamma \cdot \max_{a'} Q_\theta(s', a')
\]
where the future term is zeroed out when \(\text{done} = \text{True}\). I gather \(Q_\theta(s, a)\) for the chosen actions from the network output, compute a mean‑squared error (MSE) loss between these predictions and the targets, and update the network via backpropagation with Adam. The main training loop (`simulate_dqn`) iterates over episodes; at each step it selects an action with the current \(\epsilon\)-greedy policy, steps the environment, stores the transition, and calls `agent.replay()` to perform one gradient update.

I track total reward per episode and periodically save both reward‑curve plots (`rewards_<episode>.png`) and model checkpoints (`dqn_<episode>.pth`) for later analysis. These plots allow me to visualize the evolution of episode returns over time, and the saved models can be reused for evaluation or warm‑starting further training.

### 3. Evaluation and learning progress

To assess whether the DQN actually learns a better policy than random, I compared its performance against a purely random baseline on the `Pyrace-v1` environment (original setup). For the baseline, I ran 100 evaluation episodes where each action was sampled uniformly from `env.action_space` without any learning. This random policy achieved a mean episode return of approximately \(-9854.9\) with a small standard deviation (~104.6), indicating that it almost always crashes early and almost never reaches the goal.

I then evaluated a trained DQN checkpoint (`dqn_3000.pth`, trained on `Pyrace-v1` with the original sparse reward) for 100 episodes using a near‑greedy policy (\(\epsilon \approx 0.01\)). Under the same conditions, the DQN obtained a mean episode return of about **+2907.45** with a larger standard deviation (~8708.1). The positive mean return and occasional very high returns (from successfully completing laps with large positive reward) indicate that the DQN has learned a policy that is significantly better than random.

Although performance is still somewhat variable—some episodes crash early while others succeed—the learned agent clearly outperforms the random baseline on average. This confirms that the vanilla DQN training setup is effective in this environment and satisfies the assignment's requirement to demonstrate that the agent improves beyond random behavior.

**Note on Results**: The checkpoint used for Part 1 evaluation was trained using:
```bash
python3 Pyrace_RL_DQN.py --env Pyrace-v1 --mode train --episodes 5000 --max-t 2000
```
This ensures the Part 1 DQN was trained on the true original environment (Pyrace-v1) with the sparse reward, making it directly comparable to the random baseline.

