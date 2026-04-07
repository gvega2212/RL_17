## Part 2 – Improved Action Design

### 3.3 Design: adding an explicit BRAKE action

The original action space exposed by `RaceEnv` and used in both the Q‑table and initial DQN implementation consists of three discrete actions:

1. **Accelerate** (`action == 0`): increase speed by a fixed amount.
2. **Steer left** (`action == 1`): rotate the car’s heading by +5 degrees.
3. **Steer right** (`action == 2`): rotate the car’s heading by −5 degrees.

Deceleration is handled entirely by a fixed friction term in `Car.update`, which subtracts 0.5 from the speed at each time step before clipping to the range [1, 10]. As a result, the agent cannot actively brake; it can only reduce speed indirectly by stopping acceleration and waiting for friction to slow it down. This limits driving strategies, especially in situations where a sharp reduction in speed is needed (e.g., approaching tight corners or recovering from an unstable trajectory).

To address this limitation, and following the assignment’s suggestion, we extend the action space with a fourth action:

4. **Brake** (`action == 3`): apply a stronger deceleration than friction alone.

The design goals for this new action are:

- Provide the agent with **direct control over deceleration**, making it possible to slow down more aggressively when necessary.
- Keep the action space small and interpretable (still just four discrete actions).
- Preserve backwards compatibility with the original `Pyrace-v1` environment and Q‑table implementation.

### 3.3 Implementation: environment and simulator changes

The braking behavior is implemented at the simulator level (`PyRace2D` / `Car`) and surfaced only where needed in the RL environment:

1. **Simulator logic (`PyRace2D.action`)**
   - The `PyRace2D.action` method was extended to recognize `action == 3` as an explicit BRAKE command:
     - Actions 0–2 remain unchanged:
       - `0`: increase `self.car.speed` by 2.
       - `1`: rotate `self.car.angle` by +5 degrees (steer left).
       - `2`: rotate `self.car.angle` by −5 degrees (steer right).
     - New action:
       - `3`: decrease `self.car.speed` by an additional 4 units before the usual friction and clipping in `Car.update`.
   - After applying the action, the usual update sequence (`car.update`, collision check, checkpoint check, radar recomputation) remains the same. Because `Car.update` still enforces the speed bounds [1, 10], braking cannot push the speed below the minimum; it simply allows the agent to reach lower speeds more quickly than friction alone.

2. **Environment exposure for Part 2 (`RaceEnvV3` / `Pyrace-v3`)**
   - In `RaceEnvV3.__init__`, the action space is now defined as:
     - `self.action_space = spaces.Discrete(4)`
   - This explicitly announces to the agent that there are four discrete actions (indices 0–3), matching the extended behavior in `PyRace2D.action`.
   - The original `RaceEnv` used by `Pyrace-v1` still defines:
     - `self.action_space = spaces.Discrete(3)`
   - This means:
     - The Q‑table implementation that relies on `Pyrace-v1` continues to operate with the original three actions and is unaffected by the new BRAKE option.
     - The Part 2 DQN experiments that use `Pyrace-v3` and `RaceEnvV3` can take advantage of the enhanced four‑action space.

3. **DQN integration**
   - The DQN script (`Pyrace_RL_DQN.py`) already constructs the agent using:
     - `action_size = env.action_space.n`
   - When using `Pyrace-v3`, `action_size` becomes 4, so the output layer of the network is automatically resized to produce four Q‑values, one for each action (accelerate, steer left, steer right, brake).
   - The exploration and learning logic in `DQNAgent.act` and `DQNAgent.replay` generalize naturally to this new action count; no additional changes are required beyond the environment’s action space update.

### 3.3 Rationale and expected impact

Adding a BRAKE action enriches the agent’s control capabilities without exploding the size of the discrete action space. In particular:

- It enables strategies like **“accelerate on straights, brake into corners”**, which are not expressible when deceleration is only handled via passive friction.
- It allows the agent to recover more effectively from suboptimal states (e.g., entering a bend too fast), potentially reducing crash rates and improving lap consistency.
- Because the rest of the simulator and reward structure remain unchanged, any observed performance difference between the 3‑action and 4‑action setups can be attributed primarily to the richer action set, which is valuable for analysis and discussion in the report.

Overall, this change directly addresses the assignment’s suggestion to consider a BRAKE action and does so in a way that is consistent, minimal, and easy to reason about within the existing codebase.

