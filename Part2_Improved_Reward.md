## Part 2 – Improved Reward Function

### 3.4 Design goals

The original reward function in `PyRace2D.evaluate` was intentionally simple and very sparse:

- At each non-terminal step: reward = 0.
- On crash: `reward = -10000 + self.car.distance` (large negative terminal penalty).
- On goal: `reward = 10000` (large positive terminal reward).

This design cleanly encodes the high-level objective (avoid crashing, complete the lap) but provides almost no feedback during the episode. From a learning perspective:

- The agent receives essentially no signal until the final step.
- Returns are dominated by large terminal values, which makes credit assignment difficult and training unstable, especially for function approximators like DQN.
- It does not explicitly encourage incremental progress along the track or penalize inefficient, oscillatory behavior.

For Part 2, the goal is to engineer a reward function that:

- **Keeps the terminal incentives clear** (crash vs. lap completion).
- **Provides dense, informative feedback** at every step about progress along the track.
- **Encourages efficient driving**, i.e., progressing towards checkpoints and completing the lap in fewer steps.

### 3.4 Implementation: shaped reward in `PyRace2D.evaluate`

We redesign `PyRace2D.evaluate` to combine strong terminal signals with intermediate shaping based on the car’s distance to the next checkpoint and its checkpoint progression:

1. **Terminal rewards and penalties**
   - Crashes are still penalized heavily:
     - If `self.car.is_alive` is `False`, return a fixed penalty:
       - `reward = -2000.0`
     - This remains a large negative outcome, clearly signaling that collisions are unacceptable.
   - Completing a lap is still highly rewarded:
     - If `self.car.goal` is `True`, return a large positive reward:
       - `reward = 5000.0`
     - This maintains a strong incentive to reach the finish line.

2. **Progress towards the next checkpoint**
   - The car already tracks its distance to the next checkpoint via `self.car.prev_distance` and `self.car.cur_distance`, updated in `Car.check_checkpoint`.
   - We define:
     - `delta_to_checkpoint = self.car.prev_distance - self.car.cur_distance`
   - Intuition:
     - If `delta_to_checkpoint > 0`, the car has moved **closer** to the next checkpoint since the last step.
     - If `delta_to_checkpoint < 0`, it has moved **farther away**.
   - Reward shaping:
     - When moving closer:
       - `reward += 0.1 * delta_to_checkpoint`
       - This produces a positive reward proportional to progress towards the checkpoint.
     - When moving away:
       - `reward += 0.01 * delta_to_checkpoint`
       - This is a small negative term, discouraging backwards motion or circling away from the track.

3. **Checkpoint bonus**
   - The car already maintains a `check_flag` to indicate when a checkpoint has been reached, along with `time_spent` since the previous checkpoint.
   - When `self.car.check_flag` is `True`, we:
     - Add a discrete bonus:
       - `reward += 200.0`
     - Reset:
       - `self.car.check_flag = False`
       - `self.car.time_spent = 0`
   - This makes checkpoint crossings visible to the agent in the reward signal, encouraging it to progress steadily around the track rather than simply avoiding crashes in place.

4. **Per-step time penalty**
   - To encourage efficient completion and avoid the agent “idling” in relatively safe regions:
     - We subtract a small constant per step:
       - `reward -= 0.1`
   - This introduces a mild preference for shorter episodes (either by reaching the goal quickly or, at worst, crashing “sooner” rather than wasting steps without progress), while the progress and checkpoint terms still push the agent towards safe completion rather than deliberate crashing.

### 3.4 Summary and expected behavior

The revised reward function keeps the original structure’s spirit—large positive reward for completing the lap and strong negative penalty for crashing—while adding dense shaping terms that inform the agent about incremental progress:

- **Progress term**: rewards the agent for decreasing its distance to the next checkpoint and gently penalizes movement away from it.
- **Checkpoint bonus**: gives a clear signal when each intermediate goal is reached, breaking the long lap into a sequence of smaller subgoals.
- **Time penalty**: biases the agent towards completing the lap efficiently rather than simply surviving without making meaningful progress.

For DQN, this shaped reward should:

- Provide more informative gradients earlier in training.
- Help the network distinguish between “good” and “bad” local behaviors (e.g., moving towards vs. away from checkpoints).
- Potentially improve both stability and speed of learning compared to the extremely sparse original reward, aligning well with the assignment’s request for a more informative and goal-aligned reward function.

