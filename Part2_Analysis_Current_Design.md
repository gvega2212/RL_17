## Part 2 – Current Design Analysis (States, Actions, Reward)

### 3.1 Observation (state) design

The current observation that the agent receives from `RaceEnv` is a 5‑dimensional radar vector derived from the underlying `PyRace2D` and `Car` classes.

- **How radars are computed in `Car.check_radar` and `PyRace2D.observe`**
  - The `Car` maintains a center point and a list of radar readings (`self.radars`). Each radar is a ray cast from the car’s center into the track image (`race_track_ie.png`), stopping when it hits a white pixel (treated as “off‑track”) or reaches a maximum length.
  - In `PyRace2D.action`, after updating position and collision, the environment recomputes radars:
    - It clears `self.car.radars` and then calls `self.car.check_radar(d)` for degrees `d` in the range `-90, -45, 0, 45, 90` (5 rays spanning left‑front to right‑front).
  - `Car.check_radar`:
    - Increases the ray length one pixel at a time until it hits white (track boundary) or reaches a cap (`len < 200`).
    - Computes the Euclidean distance from the car center to the hit point.
    - Stores radar readings as pairs `(hit_position, distance)` in `self.radars`.
  - `PyRace2D.observe` then converts these continuous distances into a discrete vector:
    - Initializes `ret = [0, 0, 0, 0, 0]`.
    - Iterates over `self.car.radars` and sets `ret[i] = int(r[1] / 20)` for each radar.
    - This effectively **quantizes each distance into buckets of 20 pixels**, producing integers roughly in the range 0–10 for typical map distances.

- **`RaceEnv.observation_space` and redundancy of `state_to_bucket`**
  - `RaceEnv` defines:
    - `self.observation_space = spaces.Box(np.array([0, 0, 0, 0, 0]), np.array([10, 10, 10, 10, 10]), dtype=int)`
    - This explicitly models the 5‑dimensional radar vector as a **Box** with low = 0 and high = 10 for each dimension, matching the quantization used in `PyRace2D.observe`.
  - In the Q‑table implementation, `state_to_bucket` performs another discretization step based on `STATE_BOUNDS` and `NUM_BUCKETS`, turning the already discrete radar values into a tuple of 5 bucket indices in the range 0–10.
  - Because `RaceEnv` already exposes discretized radar values, the `state_to_bucket` transformation is **structurally redundant**: it maps `{0,…,10}` to `{0,…,10}` again using a linear mapping. For the DQN implementation, we bypass `state_to_bucket` entirely and work directly with the raw Box observations, which is both simpler and more faithful to the environment’s observation model.

- **Implications of the current observation design**
  - **Pros**
    - Very compact: only 5 features, easy for both tabular and neural methods to handle.
    - Focused on what matters most in this domain: distances to track boundaries along forward‑facing directions.
    - Symmetric coverage around the car (from −90° to +90°) gives some notion of left/right free space.
  - **Cons / limitations**
    - Coarse discretization (`/20`) throws away fine‑grained geometric information. Two quite different configurations can map to the same bucket, which can limit the agent’s ability to plan precise maneuvers.
    - Observations are purely **local distances**; there is no explicit encoding of:
      - Car speed.
      - Heading relative to the track or next checkpoint.
      - Progress along the track or remaining distance to goal.
    - The 5 fixed ray directions may be insufficient to distinguish some complex local geometries (e.g. sharp chicanes), especially when combined with coarse binning.
  - **Summary**
    - The current state representation is simple and works reasonably well as a starting point (and is ideal for the original Q‑table approach), but it is **information‑limited**. This motivates Part 2’s suggestion to consider more continuous or richer state representations (e.g. using continuous radar distances or adding speed/progress features) to potentially improve learning and final performance.

### 3.2 Action design

The environment exposes a discrete action space with 3 actions, encoded as integers 0, 1, and 2:

- `self.action_space = spaces.Discrete(3)` in `RaceEnv`.
- `PyRace2D.action(self, action)` interprets actions as:
  - **Action 0**: `self.car.speed += 2` (accelerate/maintain speed).
  - **Action 1**: `self.car.angle += 5` (steer left).
  - **Action 2**: `self.car.angle -= 5` (steer right).

The actual dynamics are governed jointly by `PyRace2D.action` and `Car.update`:

- In `Car.update`:
  - Every time step, the car’s speed is decreased by a fixed friction term `self.speed -= 0.5`.
  - Speed is then clipped to the range **[1, 10]**:
    - If `self.speed > 10`, it is set to 10.
    - If `self.speed < 1`, it is set to 1.
  - The car’s position is updated based on its speed and heading, with additional boundary checks to keep it within the screen.
  - Distance traveled (`self.distance`) and time spent (`self.time_spent`) are accumulated, and collision and checkpoint status are updated.

From the agent’s perspective:

- There is **no explicit “BRAKE” action**; deceleration is entirely handled by the friction term in `Car.update`. The only way to modify speed is indirectly through the accelerate action and then letting friction slow the car back down.
- Steering is coarse and symmetric: each steering action rotates the car by ±5° per time step, which is a relatively small but fixed increment.

**Implications of the current action design**

- **Pros**
  - The action space is extremely simple and small (3 actions), which is ideal for tabular Q‑learning and makes DQN training stable and fast.
  - The separation between speed control (action 0 + friction) and steering (actions 1 and 2) matches intuitive driving behavior.
- **Cons / limitations**
  - Lack of a dedicated **BRAKE** action, as highlighted in the assignment brief, means the agent cannot actively slow down more aggressively in dangerous situations (e.g. tight turns, upcoming obstacles). This limits the richness of driving strategies.
  - Fixed discrete steering increments may be too coarse for very precise control, leading to oscillatory paths or difficulty handling sharp corners at higher speeds.
  - Because friction always pushes speed back toward the lower bound, the car spends a lot of time at relatively modest speeds unless the agent continually applies the accelerate action, which may not be optimal for lap time.

Overall, the current action design is minimal and functional, but there is room to improve control expressiveness (e.g. by adding a BRAKE action or refining steering/speed granularity), which is exactly what Part 2 invites us to explore.

### 3.3 Reward design

The reward signal is defined in `PyRace2D.evaluate` and is intentionally very sparse:

- At each time step:
  - By default, `reward = 0`.
  - If the car crashes (`not self.car.is_alive`), the episode ends and the reward is:
    - `reward = -10000 + self.car.distance`
    - This is a large negative penalty offset by the distance traveled, so crashing later is slightly “less bad” than crashing immediately.
  - If the car reaches the goal (`self.car.goal`), the episode ends and the reward is:
    - `reward = 10000`
    - This is a large positive reward for completing a lap.
  - A previously implemented checkpoint‑based dense reward (commented out) suggests an alternative shaping idea, but it is currently disabled.

The `RaceEnv.step` method simply returns this reward value; there are **no intermediate positive rewards** for staying on track, making progress, or driving smoothly. In addition, `PyRace2D.is_done` terminates the episode when the car either crashes or reaches the goal, resetting some internal state.

**Implications of the current reward design**

- **Pros**
  - Very clear objective: “do not crash” (avoid -10000) and “finish the lap” (+10000).
  - Aligns directly with the high‑level performance measure (lap completion vs crash), so there is no ambiguity in what constitutes success.
- **Cons / limitations**
  - The reward is **extremely sparse and high variance**:
    - For most time steps, the agent sees reward 0; only at the terminal step does it receive a large positive or negative signal.
    - This makes credit assignment difficult: it is hard for the agent to know which specific actions earlier in the episode contributed to success or failure.
  - Because the crash penalty is so large and the goal reward is rare early in training, the signal is dominated by negative returns, which can slow down learning.
  - The reward does not explicitly encourage:
    - Gradual progress along the track (e.g. more checkpoints).
    - Smooth driving (avoiding oscillations or unnecessary steering).
    - Efficient lap times (driving fast but safely).

In summary, the current reward function is simple and aligned with the ultimate task objective, but it is not very informative on a step‑by‑step basis. This is a key motivation for Part 2’s suggestion to design a more informative reward that still reflects the true goal (fast, safe lap completion) while providing denser feedback to the learning algorithm.

