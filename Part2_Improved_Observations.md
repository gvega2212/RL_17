## Part 2 – Improved Observation Design

### 3.2 Design: richer, normalized state representation

The original environment exposes a very compact 5‑dimensional state: discretized radar distances in front of the car, each quantized into buckets of 20 pixels and bounded between 0 and 10. This is simple and works for tabular Q‑learning, but it discards useful geometric and dynamical information that could help a function approximator like DQN learn more robust policies.

For Part 2, we introduce a richer and fully normalized state representation by defining a new Gym environment variant `Pyrace-v3` (implemented as `RaceEnvV3`). The key goals for the new observation design are:

- Preserve the intuition and simplicity of the original radar‑based perception.
- Reduce information loss from coarse discretization by working with continuous, normalized distances.
- Expose additional dynamical and progress‑related features that are already present in the simulator but were previously hidden from the agent.

The new observation vector has 8 features, each scaled to the range \([0, 1]\):

1. **Radar distances (5 features)**  
   Five normalized distances corresponding to the same ray directions as the original design (−90°, −45°, 0°, +45°, +90° relative to the car heading). Each radar returns a distance up to a maximum of 200 pixels; we divide by 200 and clip to \([0, 1]\). This preserves the essential geometry of the track boundaries around the car but without the coarse integer buckets, allowing the DQN to learn more precise decision boundaries.

2. **Normalized speed (1 feature)**  
   The car’s instantaneous speed, divided by its maximum allowed speed (10 units in the current implementation) and clipped to \([0, 1]\). This gives the agent direct access to its own velocity, which is important for deciding, for example, whether a given corner can be taken safely without additional braking or steering.

3. **Normalized checkpoint index (1 feature)**  
   The index of the current checkpoint (a proxy for progress along the track), divided by the maximum checkpoint index. This feature acts as a coarse “progress bar” around the circuit and can help the policy distinguish between early and late parts of the lap, which may have different typical geometries or risk profiles.

4. **Normalized distance to next checkpoint (1 feature)**  
   The Euclidean distance from the car’s center to the next checkpoint, divided by a heuristic maximum distance (1500 pixels) and clipped to \([0, 1]\). This gives the agent an explicit sense of how close it is to achieving the next intermediate milestone on the track.

Collectively, these features keep the observation space low‑dimensional and easy to learn from, while providing a much richer and more informative description of the underlying state than the original 5‑bucket vector.

### 3.2 Implementation: `RaceEnvV3` and `Pyrace-v3`

To avoid breaking existing code (in particular the Q‑table implementation that uses `Pyrace-v1`), we introduce a new environment class `RaceEnvV3` in `gym_race/envs/race_env.py` and register it under the Gym ID `Pyrace-v3` in `gym_race/__init__.py`.

Key points of the implementation:

- **Environment registration**
  - `gym_race/__init__.py` now registers:
    - `Pyrace-v1` → `RaceEnv` (original discrete 5‑dim observation).
    - `Pyrace-v3` → `RaceEnvV3` (enhanced 8‑dim continuous observation).

- **Observation space**
  - `RaceEnvV3.__init__` defines:
    - `self.observation_space = spaces.Box(low=np.zeros(8, dtype=np.float32), high=np.ones(8, dtype=np.float32), dtype=np.float32)`
  - This clearly documents that each feature lies between 0 and 1, which is friendly both for DQN training and for potential use with other RL libraries.

- **Feature construction**
  - `RaceEnvV3` holds a `PyRace2D` instance, just like `RaceEnv`, and uses a private helper `_get_obs()` to build the 8‑dimensional observation:
    - Reads radar distances from `self.pyrace.car.radars`, normalizes by the maximum radar length (200 pixels), and fills the first 5 entries.
    - Reads the car’s speed (`self.pyrace.car.speed`) and divides by 10 to produce the speed feature.
    - Uses the global `check_point` sequence (imported from `pyrace_2d`) and the car’s `current_check` to form the normalized checkpoint index.
    - Uses the car’s `cur_distance` attribute (updated by `check_checkpoint`) and divides by a heuristic maximum distance (1500) to form the normalized distance‑to‑checkpoint feature.
  - If any of these values are outside expected ranges (for example, before any radar has been cast), the code falls back gracefully by leaving the corresponding entries at 0; this guarantees that `reset` and the first `step` always produce a valid observation.

- **Reset and step behavior**
  - `RaceEnvV3.reset`:
    - Recreates the underlying `PyRace2D` instance (similar to `RaceEnv`), then calls `_get_obs()` once to produce the initial state.
  - `RaceEnvV3.step`:
    - Applies the chosen action to `PyRace2D`, computes the reward and termination signal using the existing `evaluate` and `is_done` methods, then calls `_get_obs()` again to produce the next state.
    - Returns `(obs, reward, done, False, info)` where `info` contains the same diagnostic fields as before (`dist`, `check`, `crash`), ensuring compatibility with the logging and rendering code in `Pyrace_RL_DQN.py`.

### 3.2 Integration with DQN

The DQN script `Pyrace_RL_DQN.py` has been updated so that, for Part 2 experiments, it uses the new environment:

- Environment creation now reads:
  - `env = gym.make("Pyrace-v3").unwrapped`
- The rest of the DQN code is unchanged, but because `state_size` is computed dynamically from `env.observation_space.shape[0]`, the network automatically adapts to the new 8‑dimensional state. This means:
  - The first linear layer of `DQNNet` is instantiated with `in_features = 8`.
  - The training loop continues to work as before, now learning a Q‑function over the richer state representation.

By separating `Pyrace-v1` and `Pyrace-v3`, we maintain backwards compatibility and can explicitly compare learning behavior between the original and improved observation designs. At the same time, the new features are carefully engineered and normalized to be both informative and easy for a neural network to use, which is exactly what the assignment requests for the Part 2 “improved states” component.

