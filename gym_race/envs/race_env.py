import gymnasium as gym
from gymnasium import spaces
import numpy as np
from gym_race.envs.pyrace_2d import PyRace2D, check_point


class RaceEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode="human"):
        print("init")
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            np.array([0, 0, 0, 0, 0]), np.array([10, 10, 10, 10, 10]), dtype=int
        )
        self.is_view = True
        self.pyrace = PyRace2D(self.is_view)
        self.memory = []
        self.render_mode = render_mode

    def reset(self, seed=None, options=None):
        del seed, options
        del self.pyrace
        self.is_view = True
        self.msgs = []
        self.pyrace = PyRace2D(self.is_view, mode=self.render_mode)
        obs = self.pyrace.observe()
        return np.array(obs), {}

    def step(self, action):
        self.pyrace.action(action)
        reward = self.pyrace.evaluate()
        done = self.pyrace.is_done()
        obs = self.pyrace.observe()
        return (
            np.array(obs),
            reward,
            done,
            False,
            {
                "dist": self.pyrace.car.distance,
                "check": self.pyrace.car.current_check,
                "crash": not self.pyrace.car.is_alive,
            },
        )

    def render(self):
        if self.is_view:
            self.pyrace.view_(self.msgs)

    def set_view(self, flag):
        self.is_view = flag

    def set_msgs(self, msgs):
        self.msgs = msgs

    def save_memory(self, file):
        np.save(file, np.array(self.memory, dtype=object))
        print(file + " saved")

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))


class RaceEnvV3(gym.Env):
    """
    Enhanced observation environment for Part 2:
    - 5 normalized radar distances (0..1)
    - normalized speed (0..1)
    - normalized checkpoint index (0..1)
    - normalized distance to next checkpoint (0..1)
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode="human"):
        print("init RaceEnvV3")
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=np.zeros(8, dtype=np.float32),
            high=np.ones(8, dtype=np.float32),
            dtype=np.float32,
        )
        self.is_view = True
        self.pyrace = PyRace2D(self.is_view)
        self.memory = []
        self.render_mode = render_mode

    def _get_obs(self):
        car = self.pyrace.car
        obs = np.zeros(8, dtype=np.float32)

        # 0–4: normalized radar distances
        max_radar_len = 200.0
        for i, r in enumerate(car.radars):
            if i >= 5:
                break
            dist = float(r[1])
            obs[i] = np.clip(dist / max_radar_len, 0.0, 1.0)

        # 5: normalized speed
        obs[5] = np.clip(car.speed / 10.0, 0.0, 1.0)

        # 6: normalized checkpoint index
        num_checks = len(check_point)
        if num_checks > 1:
            obs[6] = np.clip(car.current_check / float(num_checks - 1), 0.0, 1.0)
        else:
            obs[6] = 0.0

        # 7: normalized distance to next checkpoint
        max_cp_dist = 1500.0
        dist_cp = float(getattr(car, "cur_distance", 0.0))
        obs[7] = np.clip(dist_cp / max_cp_dist, 0.0, 1.0)

        return obs

    def reset(self, seed=None, options=None):
        del seed, options
        del self.pyrace
        self.is_view = True
        self.msgs = []
        self.pyrace = PyRace2D(self.is_view, mode=self.render_mode)

        # After reset radars may be empty; we still produce a valid observation.
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        self.pyrace.action(action)
        reward = self.pyrace.evaluate()
        done = self.pyrace.is_done()
        obs = self._get_obs()
        return (
            obs,
            reward,
            done,
            False,
            {
                "dist": self.pyrace.car.distance,
                "check": self.pyrace.car.current_check,
                "crash": not self.pyrace.car.is_alive,
            },
        )

    def render(self):
        if self.is_view:
            self.pyrace.view_(self.msgs)

    def set_view(self, flag):
        self.is_view = flag

    def set_msgs(self, msgs):
        self.msgs = msgs

    def save_memory(self, file):
        np.save(file, np.array(self.memory, dtype=object))
        print(file + " saved")

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
